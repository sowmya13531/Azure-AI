"""
agents.triage_agent
===================
AGENT 1 of 3. Understand the ticket and plan the investigation.

    raw ticket  ->  TriageResult  (classification + investigation_plan)

WHAT IT SEES
    Only the raw ticket text. No knowledge base results.

WHY IT IS BLIND
    Its job is to decide whether retrieval is worth doing at all. Showing it
    the evidence first would defeat the purpose.

WHAT IT MUST NOT DO
    Search the KB itself. Write the user-facing answer. Invent policy. Solve
    the ticket. It classifies and plans; that is all.

THE INVESTIGATION PLAN IS THE INTERESTING PART
    {"search_kb": true}

    The Durable orchestrator reads this and schedules the retrieval activity
    only when the plan asks for it. That is conditional branching driven by an
    LLM decision - and because the plan is recorded in the orchestration
    history, every replay takes the same branch.

This module also holds validate_ticket(), which is NOT an LLM call - a
deterministic pre-check that runs before the agent, so a two-character ticket
never costs a model call.
"""

from __future__ import annotations

import logging
from typing import Any, Dict

from prompts import triage as triage_prompts
from schemas import TriageResult, safe_validate
from services.azure_openai import chat_json

log = logging.getLogger("agents.triage")

MIN_TICKET_LENGTH = 10
MAX_TICKET_LENGTH = 4000


def validate_ticket(ticket: Dict[str, Any]) -> Dict[str, Any]:
    """
    STEP 1 - deterministic validation and normalisation. No AI, no network.

    In:  {"ticket_id": "TICKET-001", "text": "...", "requester": "..."}
    Out: {"valid": True, "ticket_id": ..., "text": ..., "requester": ...}
     or: {"valid": False, "reason": "..."}

    Runs first and alone, as a sequential gate. There is no point classifying,
    searching and diagnosing a ticket we are going to reject.
    """
    text = (ticket.get("text") or "").strip()
    ticket_id = ticket.get("ticket_id", "TICKET-UNKNOWN")

    log.info("[validate] ticket_id=%s length=%d", ticket_id, len(text))

    if len(text) < MIN_TICKET_LENGTH:
        return {
            "valid": False,
            "reason": f"Ticket text is too short to act on (minimum {MIN_TICKET_LENGTH} characters).",
        }
    if len(text) > MAX_TICKET_LENGTH:
        return {
            "valid": False,
            "reason": f"Ticket text is too long (maximum {MAX_TICKET_LENGTH} characters).",
        }

    return {
        "valid": True,
        "ticket_id": ticket_id,
        "text": text,
        "requester": ticket.get("requester", "unknown"),
    }


def triage(ticket: Dict[str, Any]) -> Dict[str, Any]:
    """
    STEP 2 - the triage agent proper. One gpt-4.1-mini call.

    In:  the validated ticket
    Out: a TriageResult, as a plain dict (Durable passes JSON between activities)

        {
          "category": "VPN",
          "subcategory": "Connection Failure",
          "priority": "P2",
          "summary": "User cannot connect to the corporate VPN from home.",
          "affected_service": "Corporate VPN",
          "affected_user_or_device": "home laptop",
          "business_impact": "User cannot reach internal resources.",
          "symptoms": ["VPN fails to connect from home"],
          "entities": {"application": "Corporate VPN"},
          "missing_information": [],
          "investigation_plan": {
            "search_kb": true,
            "reasoning": "Connectivity symptom - company VPN documentation applies."
          }
        }

    The output is validated through the TriageResult Pydantic model, so every
    downstream stage can rely on the shape. A malformed field is repaired and
    logged here rather than exploding three activities later.
    """
    raw = chat_json(
        triage_prompts.SYSTEM,
        triage_prompts.user_prompt(ticket["text"], ticket.get("requester", "unknown")),
        max_tokens=700,
    )

    result: TriageResult = safe_validate(TriageResult, raw, "TriageResult")

    # If the model gave no summary, fall back to the ticket text rather than
    # leaving downstream prompts with an empty field.
    if not result.summary:
        result.summary = ticket["text"][:160]

    plan = result.investigation_plan
    log.info(
        "[triage] %s/%s %s | service=%r | plan: search_kb=%s (%s)",
        result.category,
        result.subcategory,
        result.priority,
        result.affected_service,
        plan.search_kb,
        plan.reasoning,
    )

    return result.model_dump()
