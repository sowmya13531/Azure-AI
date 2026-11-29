"""
agents.resolution_agent
=======================
AGENT 3 of 3. Decide what should be DONE about the investigation's findings.

    ticket + triage + investigation
        ->  ResolutionResult (steps + three governance decisions)

WHAT IT SEES
    The ticket, the triage result, and the complete investigation result -
    including its evidence, confidence, gaps and contradictions.

WHAT IT DOES NOT SEE
    Raw tools. By this point the evidence is settled. This agent decides what
    to DO about what is true - not what is true.

THE THREE DECISIONS
    can_auto_resolve         could a machine safely do this unattended?
    requires_human_approval  should a person review before the user sees it?
    requires_escalation      is this beyond first line?

    These have real-world consequences, so they get explicit fields rather than
    being buried in prose. The second drives the human-in-the-loop branch of the
    orchestrator: when true, the workflow PAUSES and waits for an external event.

GUARDRAILS
    Some of those decisions are too important to leave to a model that is
    feeling optimistic. _apply_guardrails() below overrides them in plain
    Python, and records why in approval_forced_because so a reviewer can see it
    was policy rather than the model's choice.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List

from prompts import resolution as resolution_prompts
from schemas import ResolutionResult, safe_validate
from services.azure_openai import chat_json

log = logging.getLogger("agents.resolution")

# Below this, a human reviews before the user sees anything.
APPROVAL_CONFIDENCE_THRESHOLD = 0.70

# Priorities that always get human eyes, regardless of confidence.
ALWAYS_REVIEW_PRIORITIES = {"P1"}


def resolve(
    ticket: Dict[str, Any],
    triage_result: Dict[str, Any],
    investigation_result: Dict[str, Any],
) -> Dict[str, Any]:
    """
    THE RESOLUTION. One gpt-4.1-mini call.

    Out: a ResolutionResult as a plain dict.

        {
          "resolution": "Re-authenticate the VPN client and reconnect.",
          "steps": ["Sign out of the VPN client", "Restart it", ...],
          "reasoning": "Diagnostics show vpn=false; the KB states...",
          "confidence": 0.91,
          "can_auto_resolve": false,
          "requires_human_approval": false,
          "requires_escalation": false,
          "escalation_reason": null,
          "approval_forced_because": []
        }
    """
    user_prompt = resolution_prompts.user_prompt(
        ticket_id=ticket.get("ticket_id", "TICKET-UNKNOWN"),
        ticket_text=ticket.get("text", ""),
        triage=triage_result,
        investigation=investigation_result,
    )

    log.info(
        "[resolution] ---------- DECISION PACKET ----------\n%s\n"
        "-------------------------------------",
        user_prompt,
    )

    raw = chat_json(resolution_prompts.SYSTEM, user_prompt, max_tokens=1000)
    result: ResolutionResult = safe_validate(ResolutionResult, raw, "ResolutionResult")

    _apply_guardrails(result, triage_result, investigation_result)

    log.info("[resolution] -> %s", json.dumps(result.model_dump(), indent=2))
    return result.model_dump()


def _apply_guardrails(
    result: ResolutionResult,
    triage_result: Dict[str, Any],
    investigation_result: Dict[str, Any],
) -> None:
    """
    Policy the model does not get to override.

    Every rule here exists because the alternative failure is expensive: an
    unreviewed wrong answer sent to a user, or an automated action taken on a
    guess.
    """
    investigation_confidence = float(investigation_result.get("confidence", 0.5))

    # You cannot be more certain about the fix than about the cause.
    if result.confidence > investigation_confidence:
        log.info(
            "[resolution] capping confidence %.2f to investigation confidence %.2f",
            result.confidence,
            investigation_confidence,
        )
        result.confidence = investigation_confidence

    # ---- escalation --------------------------------------------------------
    # The investigation can force escalation on its own - it saw the evidence.
    if investigation_result.get("requires_escalation") and not result.requires_escalation:
        log.info("[resolution] investigation requires escalation - honouring it")
        result.requires_escalation = True
        if not result.escalation_reason:
            result.escalation_reason = (
                investigation_result.get("finding")
                or "The investigation determined this needs escalation."
            )

    if not result.requires_escalation:
        result.escalation_reason = None
    elif not result.escalation_reason:
        result.escalation_reason = "Escalation flagged but no reason was given."

    # ---- forced human approval --------------------------------------------
    forced: List[str] = []

    if result.confidence < APPROVAL_CONFIDENCE_THRESHOLD:
        forced.append(
            f"resolution confidence {result.confidence:.2f} is below "
            f"{APPROVAL_CONFIDENCE_THRESHOLD:.2f}"
        )
    if investigation_result.get("contradictions"):
        forced.append("the investigation reported contradictions")
    if investigation_result.get("requires_more_investigation"):
        forced.append("the investigation is incomplete")
    if str(triage_result.get("priority", "")).upper() in ALWAYS_REVIEW_PRIORITIES:
        forced.append(f"the ticket is {triage_result.get('priority')} priority")
    if result.requires_escalation:
        forced.append("escalation is required")

    if forced and not result.requires_human_approval:
        log.info("[resolution] forcing human approval: %s", "; ".join(forced))
        result.requires_human_approval = True
    result.approval_forced_because = forced

    # A fix cannot be applied automatically if a human must sign it off.
    if result.requires_human_approval or result.requires_escalation:
        result.can_auto_resolve = False

    # No steps means no resolution - do not pretend otherwise.
    if not result.steps:
        log.warning("[resolution] model returned no steps - forcing review")
        result.steps = [
            "Gather more detail from the user, then re-run the investigation."
        ]
        result.requires_human_approval = True
        result.can_auto_resolve = False
        if "no resolution steps were produced" not in result.approval_forced_because:
            result.approval_forced_because.append("no resolution steps were produced")
