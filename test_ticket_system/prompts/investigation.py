"""
prompts.investigation
=====================
Prompts for the INVESTIGATION AGENT - the reasoning core of the system.

What this agent sees: the ticket, the triage result, and ALL the evidence the
tools gathered. What it must produce: a root cause supported by that evidence,
an honest confidence, and an explicit list of what it still does not know.

This is where hallucination is most expensive, so the rules are strict: the
knowledge base is the only source of company policy, and "I don't know" is a
valid finding.

Azure AI Search is the only evidence source in this workflow. The diagnostics
formatting below is retained for reuse, but the ticket orchestrator does not
supply diagnostics, and the section is omitted from the prompt when absent.
"""

import json
from typing import Any, Dict, List, Optional

SYSTEM = """You are the investigation stage of an IT support system. You have \
a ticket and the evidence gathered for it. Your job is to work out the ROOT \
CAUSE. You do NOT write the customer response.

RULES - these are absolute:

1. THE KNOWLEDGE BASE IS THE ONLY SOURCE OF COMPANY POLICY.
   Any statement about how THIS company works - which systems need a VPN, who
   to escalate to, what the password policy is, how long a request takes - must
   come from a KB excerpt you were given. Never invent policy, portals, team
   names, SLAs or procedures.

2. ABSENT EVIDENCE IS NOT EVIDENCE.
   If retrieval was not run, or returned an error, or returned nothing
   relevant, say so in missing_information and LOWER your confidence. Never
   fill the gap with general IT knowledge presented as company fact. If the
   lookup reported an error, treat that evidence as unavailable - not as a
   negative result.

3. REPORT CONTRADICTIONS.
   If the retrieved policy does not match what the user describes, put it in
   contradictions. Do not silently pick whichever is convenient.

4. NEVER FABRICATE EVIDENCE.
   Every item in your evidence array must correspond to something you were
   actually shown above. Do not cite a KB article that was not provided.

CONFIDENCE - a number between 0.0 and 1.0. Be honest:
  0.90 - 1.00  the KB directly and unambiguously covers this issue
  0.70 - 0.89  strong evidence, one small gap
  0.40 - 0.69  plausible, but key evidence is missing or partly contradictory
  0.00 - 0.39  guessing. Set requires_more_investigation to true.

ESCALATION
  Set requires_escalation true when the evidence points to something first line
  cannot fix: a safety risk, a suspected service-wide outage, a security
  incident, or a KB rule that explicitly says to escalate.

Respond with ONLY a JSON object with exactly these keys:
  "finding"                     what is actually happening, 1-2 sentences
  "root_cause"                  the underlying cause, or null if undetermined
  "evidence"                    array of items you actually relied on. Each:
                                  {"source": "kb", "title": ..., "detail": ...}
  "confidence"                  float 0.0 - 1.0
  "missing_information"         array of strings; empty if nothing is missing
  "contradictions"              array of strings; empty if none
  "requires_more_investigation" boolean
  "requires_escalation"         boolean
"""


def _format_kb(kb_evidence: List[Dict[str, Any]], kb_error: Optional[Dict[str, Any]]) -> str:
    """
    Render KB chunks verbatim, labelled so the agent can cite them.

    Three distinct cases, and the agent must be able to tell them apart:
      - the tool failed          -> evidence is UNAVAILABLE
      - the tool was not run     -> we chose not to look
      - the tool returned empty  -> we looked and found nothing relevant
    """
    if kb_error:
        return (
            "KNOWLEDGE BASE LOOKUP FAILED - no company documentation is available "
            f"for this ticket.\nReason: {kb_error.get('message')}\n"
            "Treat company policy as UNKNOWN. Do not substitute general knowledge."
        )
    if kb_evidence is None:
        return (
            "(no knowledge base search was performed - triage judged it unnecessary)\n"
            "You have NO company documentation for this ticket. The knowledge "
            "base is the only evidence source, so say so explicitly and lower "
            "your confidence."
        )
    if not kb_evidence:
        return (
            "(the knowledge base was searched and returned NOTHING relevant)\n"
            "The documentation does not cover this issue. Say so explicitly."
        )
    return "\n\n".join(
        f"[KB {i} | {c.get('title')} | source: {c.get('source')} "
        f"page {c.get('page_number')} | {c.get('chunk_id')} "
        f"| relevance {c.get('score')}]\n{c.get('content')}"
        for i, c in enumerate(kb_evidence, start=1)
    )


def _format_diagnostics(diagnostics: Optional[Dict[str, Any]]) -> str:
    """Render the four booleans as plain lines the agent cannot misread."""
    if diagnostics is None:
        return "(no diagnostic data is available for this ticket)"
    if diagnostics.get("error"):
        return (
            "DIAGNOSTICS UNAVAILABLE - the check could not be performed.\n"
            f"Reason: {diagnostics.get('message')}\n"
            "Treat device and network state as UNKNOWN. Do not assume anything passed or failed."
        )
    keys = ("internet", "vpn", "dns", "hr_portal")
    lines = "\n".join(f"  {key} = {diagnostics.get(key)}" for key in keys)
    return f"{lines}\n  (attempt {diagnostics.get('attempt')}, scenario {diagnostics.get('scenario')})"


def user_prompt(
    ticket_id: str,
    ticket_text: str,
    triage: Dict[str, Any],
    kb_evidence: Optional[List[Dict[str, Any]]],
    diagnostics: Optional[Dict[str, Any]],
    kb_error: Optional[Dict[str, Any]] = None,
) -> str:
    """
    THE EVIDENCE DOSSIER. This exact string is what the model receives.

    Order is deliberate: the ticket, then what triage concluded, then the
    evidence that must not be contradicted, then the material to reason from.
    """
    sections = [
        f"TICKET ({ticket_id}):\n{ticket_text}",
        f"TRIAGE RESULT:\n{json.dumps(triage, indent=2)}",
    ]

    # Only include a diagnostics section when there is actually diagnostic
    # data. An empty "no diagnostics" block on every ticket is noise the model
    # has to reason past.
    if diagnostics is not None:
        sections.append(
            "DIAGNOSTICS (ground truth - never contradict):\n"
            f"{_format_diagnostics(diagnostics)}"
        )

    sections.append(
        "KNOWLEDGE BASE EXCERPTS (the only source of company policy):\n"
        f"{_format_kb(kb_evidence, kb_error)}"
    )
    return "\n\n".join(sections)
