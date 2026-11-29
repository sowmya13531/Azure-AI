"""
agents.investigation_agent
==========================
AGENT 2 of 3. The reasoning core: work out the root cause from evidence.

    ticket + triage + KB evidence
        ->  InvestigationResult (finding, root cause, confidence, gaps)

THE TOOL IT USES
    tools/knowledge_search.py    Azure AI Search over the indexed knowledge base

    Azure AI Search is the only evidence source in this workflow. The
    diagnostics parameter below is retained so the agent stays usable if a
    second evidence source is reintroduced, but the ticket orchestrator never
    populates it.

HOW IT USES THEM - a real design decision, worth reading
--------------------------------------------------------
The tools are NOT called from inside reason(). They are called by the Durable
orchestrator, as separate activities, on this agent's behalf - driven by the
plan the triage agent produced.

Two reasons:

  1. DURABILITY. Each tool call becomes its own checkpointed, individually
     retryable step. If Azure AI Search is briefly unavailable, only that
     activity retries - no model call is repeated.
     An agent calling tools internally would redo everything on failure, at
     the cost of a fresh LLM call each time.

  2. DETERMINISM. Evidence gathered as activities is recorded once and replayed
     identically forever. Evidence gathered inside a model-driven loop would
     differ on every replay, which breaks orchestration replay entirely.

So this module exposes two things:

    build_search_query()  what to ask the KB   (deterministic, no model call)
    reason()              the LLM step         (called BY an activity)

The agent still uses the tools; the orchestrator holds the leash, which is what
makes each tool call durable and retryable.

NEVER FABRICATE EVIDENCE
------------------------
Three states are kept strictly distinct and passed through to the prompt:
    tool not run       -> we chose not to look
    tool errored       -> we could not look; evidence is UNAVAILABLE
    tool returned []   -> we looked and found nothing relevant
An agent told "no results" would conclude the KB has no guidance. An agent told
"the lookup failed" must instead report that evidence is missing.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional, Tuple

from prompts import investigation as investigation_prompts
from schemas import InvestigationResult, safe_validate
from services.azure_openai import chat_json

log = logging.getLogger("agents.investigation")


def build_search_query(ticket: Dict[str, Any], triage_result: Dict[str, Any]) -> str:
    """
    Turn the ticket and its triage into the text we embed for KB search.

    Deterministic string building - NO model call, so it costs nothing.

    Adding the triage summary, subcategory and affected service to the raw
    ticket text measurably improves retrieval: the user writes "it won't work",
    triage writes "Corporate VPN, Connection Failure", and the combined text
    sits closer to the documentation in vector space.
    """
    parts: List[str] = [ticket["text"]]

    for key in ("summary", "affected_service", "subcategory", "category"):
        value = triage_result.get(key)
        if value:
            parts.append(str(value).replace("_", " "))

    for symptom in (triage_result.get("symptoms") or [])[:3]:
        parts.append(str(symptom))

    query = " ".join(dict.fromkeys(parts))  # de-duplicate, preserve order
    log.info("[investigation] KB query: %r", query[:150])
    return query


def _split_tool_result(result: Any) -> Tuple[Optional[Any], Optional[Dict[str, Any]]]:
    """
    Separate a real tool result from a ToolError.

    Tools return either their data, or {"error": True, ...}. Telling the two
    apart is what stops "the lookup failed" being read as "nothing found".
    """
    if isinstance(result, dict) and result.get("error"):
        return None, result
    return result, None


def reason(
    ticket: Dict[str, Any],
    triage_result: Dict[str, Any],
    kb_evidence: Optional[List[Dict[str, Any]]] = None,
    diagnostics: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    THE INVESTIGATION. One gpt-4.1-mini call over all the gathered evidence.

    kb_evidence and diagnostics may each be:
        None            the tool was not run (triage said it was unnecessary)
        a ToolError     the tool failed - evidence UNAVAILABLE
        real data       chunks, or the four diagnostic booleans

    Out: an InvestigationResult as a plain dict.
    """
    kb_data, kb_error = _split_tool_result(kb_evidence)
    diag_data, diag_error = _split_tool_result(diagnostics)

    # A ToolError for diagnostics is passed through to the prompt as-is so the
    # formatter can say "UNAVAILABLE" rather than showing four missing booleans.
    diagnostics_for_prompt = diag_error if diag_error else diag_data

    user_prompt = investigation_prompts.user_prompt(
        ticket_id=ticket.get("ticket_id", "TICKET-UNKNOWN"),
        ticket_text=ticket.get("text", ""),
        triage=triage_result,
        kb_evidence=kb_data,
        diagnostics=diagnostics_for_prompt,
        kb_error=kb_error,
    )

    # Log the EXACT dossier. You should never have to guess what the agent saw.
    log.info(
        "[investigation] ---------- EVIDENCE DOSSIER ----------\n%s\n"
        "--------------------------------------",
        user_prompt,
    )

    raw = chat_json(investigation_prompts.SYSTEM, user_prompt, max_tokens=1200)
    result: InvestigationResult = safe_validate(
        InvestigationResult, raw, "InvestigationResult"
    )

    _apply_evidence_guardrails(result, kb_data, kb_error, diag_data, diag_error)

    log.info("[investigation] -> %s", json.dumps(result.model_dump(), indent=2))
    return result.model_dump()


def _apply_evidence_guardrails(
    result: InvestigationResult,
    kb_data: Optional[List[Dict[str, Any]]],
    kb_error: Optional[Dict[str, Any]],
    diag_data: Optional[Dict[str, Any]],
    diag_error: Optional[Dict[str, Any]],
) -> None:
    """
    Deterministic corrections the model does not get to override.

    THE IMPORTANT ONE: if no usable evidence was gathered at all, confidence is
    capped at 0.4 regardless of what the model claimed. A model with nothing to
    go on will still cheerfully report 0.9, and that number flows straight into
    the resolution agent's approval decision. This is a floor under that.
    """
    kb_chunks = kb_data or []
    has_kb = bool(kb_chunks)
    has_diagnostics = diag_data is not None and not diag_error

    # Provenance: what the agent was GIVEN, not what it claimed to use.
    result.evidence_sources = {
        "kb_chunks": len(kb_chunks),
        "kb_documents": sorted({c.get("source") for c in kb_chunks if c.get("source")}),
        "kb_pages": sorted(
            {c.get("page_number") for c in kb_chunks if c.get("page_number") is not None}
        ),
        "kb_searched": kb_data is not None or kb_error is not None,
        "kb_failed": bool(kb_error),
        "diagnostics_run": has_diagnostics,
        "diagnostics_failed": bool(diag_error),
    }

    # Tool failures are always missing information, whether the model said so.
    if kb_error:
        note = f"Knowledge base lookup failed: {kb_error.get('message')}"
        if note not in result.missing_information:
            result.missing_information.append(note)
    if diag_error:
        note = f"Diagnostics unavailable: {diag_error.get('message')}"
        if note not in result.missing_information:
            result.missing_information.append(note)

    if not has_kb and not has_diagnostics:
        if result.confidence > 0.4:
            log.warning(
                "[investigation] no usable evidence but model claimed confidence %.2f "
                "- capping at 0.4",
                result.confidence,
            )
            result.confidence = 0.4
        result.requires_more_investigation = True

    # An unresolved root cause with real doubt is incomplete by definition.
    if result.root_cause in (None, "", "null") and result.confidence < 0.5:
        result.requires_more_investigation = True
