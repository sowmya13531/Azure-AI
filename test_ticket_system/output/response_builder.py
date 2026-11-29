"""
output.response_builder
=======================
Turns the structured resolution into the things a human and a ticket system
actually consume.

THIS IS NOT AN AGENT. There is no model call in this file, on purpose.

WHY NOT
-------
By the time we get here every decision has been made: the investigation settled
what is true, the resolution settled what to do. All that is left is FORMATTING.

Handing that to a model would mean:
  - a fourth chance to hallucinate, at the last step, after all the guardrails
  - a response shape that is "usually" right instead of always right
  - paying for a model call to do string concatenation

The shape of this output is a CONTRACT with whatever calls the API. Contracts
are built by code that either produces the right keys or raises.

Rule of thumb: let the model decide WHAT to say; let Python decide WHAT SHAPE
it arrives in.

OUTPUT
------
    issue summary        what was reported, classified
    findings             what the investigation concluded, with confidence
    recommended action   the single next thing to do
    resolution + steps   what the user should actually do
    status               where the ticket now stands
    sources              every piece of evidence, traceable
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

log = logging.getLogger("output.response_builder")


# Ticket status derived from the decisions. Deterministic - no model gets a
# vote on what state a ticket ends up in.
STATUS_ESCALATED = "escalated"
STATUS_AWAITING_APPROVAL = "awaiting_approval"
STATUS_NEEDS_INFO = "needs_more_information"
STATUS_RESOLVED = "resolved"
STATUS_PROPOSED = "resolution_proposed"

DIAGNOSTIC_KEYS = ("internet", "vpn", "dns", "hr_portal")


def build_response(
    ticket: Dict[str, Any],
    triage_result: Dict[str, Any],
    investigation_result: Dict[str, Any],
    resolution_result: Dict[str, Any],
    kb_evidence: Optional[List[Dict[str, Any]]] = None,
    diagnostics: Optional[Dict[str, Any]] = None,
    human_decision: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Assemble the final report. Pure formatting - no reasoning, no model call."""
    kb_chunks, kb_error = _split(kb_evidence)
    diag_data, diag_error = _split(diagnostics)

    status = _derive_status(resolution_result, investigation_result, human_decision)

    report = {
        "ticket_id": ticket.get("ticket_id"),
        "status": status,
        # ---- what humans read -------------------------------------------
        "issue_summary": triage_result.get("summary") or ticket.get("text", "")[:200],
        "findings": _render_findings(investigation_result),
        "user_response": _render_user_response(
            resolution_result, investigation_result, human_decision
        ),
        "internal_summary": _render_internal_summary(
            ticket, triage_result, investigation_result, resolution_result,
            diag_data, diag_error, kb_error,
        ),
        "recommended_action": _derive_recommended_action(resolution_result, status),
        # ---- the resolution ----------------------------------------------
        "resolution": resolution_result.get("resolution", ""),
        "steps": resolution_result.get("steps", []),
        # ---- classification ----------------------------------------------
        "category": triage_result.get("category"),
        "subcategory": triage_result.get("subcategory"),
        "priority": triage_result.get("priority"),
        "affected_service": triage_result.get("affected_service"),
        "business_impact": triage_result.get("business_impact"),
        # ---- governance ---------------------------------------------------
        "confidence": resolution_result.get("confidence"),
        "investigation_confidence": investigation_result.get("confidence"),
        "requires_human_approval": bool(resolution_result.get("requires_human_approval")),
        "requires_escalation": bool(resolution_result.get("requires_escalation")),
        "escalation_reason": resolution_result.get("escalation_reason"),
        "approval_forced_because": resolution_result.get("approval_forced_because", []),
        "human_review": human_decision,
        # ---- evidence, traceable ------------------------------------------
        "sources": _collect_sources(kb_chunks, diag_data),
        "diagnostics": _public_diagnostics(diag_data),
        "evidence_unavailable": _evidence_problems(kb_error, diag_error, investigation_result),
        # ---- the full reasoning chain, kept whole ---------------------------
        "triage": triage_result,
        "investigation": investigation_result,
        "resolution_detail": resolution_result,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }

    log.info("[response_builder] status=%s confidence=%s", status, report["confidence"])
    return report


# ---------------------------------------------------------------------------
# Helpers - all deterministic
# ---------------------------------------------------------------------------
def _split(value: Any):
    """Separate real tool data from a ToolError dict."""
    if isinstance(value, dict) and value.get("error"):
        return None, value
    return value, None


def _derive_status(
    resolution: Dict[str, Any],
    investigation: Dict[str, Any],
    human_decision: Optional[Dict[str, Any]],
) -> str:
    """Order matters: escalation beats approval beats incompleteness."""
    if resolution.get("requires_escalation"):
        return STATUS_ESCALATED

    if human_decision is not None:
        if not human_decision.get("approved"):
            return STATUS_ESCALATED
        return STATUS_RESOLVED if resolution.get("can_auto_resolve") else STATUS_PROPOSED

    if resolution.get("requires_human_approval"):
        return STATUS_AWAITING_APPROVAL
    if investigation.get("requires_more_investigation"):
        return STATUS_NEEDS_INFO
    if resolution.get("can_auto_resolve"):
        return STATUS_RESOLVED
    return STATUS_PROPOSED


def _derive_recommended_action(resolution: Dict[str, Any], status: str) -> str:
    """The single next action, for a queue or a dashboard column."""
    if status == STATUS_ESCALATED:
        return f"Escalate: {resolution.get('escalation_reason') or 'see investigation'}"
    if status == STATUS_AWAITING_APPROVAL:
        return "Hold for human approval before sending to the user"
    if status == STATUS_NEEDS_INFO:
        return "Request more detail from the user"
    if status == STATUS_RESOLVED:
        return "Apply the resolution steps"
    return "Send the recommended steps to the user"


def _render_findings(investigation: Dict[str, Any]) -> str:
    """What the investigation concluded, in plain prose."""
    lines = []
    if investigation.get("finding"):
        lines.append(investigation["finding"])
    root_cause = investigation.get("root_cause")
    lines.append(f"Root cause: {root_cause}" if root_cause else "Root cause: not determined.")
    lines.append(f"Investigation confidence: {investigation.get('confidence')}")

    if investigation.get("contradictions"):
        lines.append("Contradictions: " + "; ".join(investigation["contradictions"]))
    if investigation.get("missing_information"):
        lines.append("Missing information: " + "; ".join(investigation["missing_information"]))

    return "\n".join(lines)


def _render_user_response(
    resolution: Dict[str, Any],
    investigation: Dict[str, Any],
    human_decision: Optional[Dict[str, Any]],
) -> str:
    """
    The message for the person who raised the ticket.

    If the investigation admitted it was missing information, that is said out
    loud rather than papered over. An honest "we could not confirm this" is a
    better support experience than a confident wrong answer.
    """
    lines: List[str] = []

    if resolution.get("resolution"):
        lines.extend([resolution["resolution"], ""])

    steps = resolution.get("steps") or []
    if steps:
        lines.append("Please try the following:")
        lines.extend(f"  {i}. {step}" for i, step in enumerate(steps, start=1))
        lines.append("")

    if investigation.get("missing_information"):
        lines.append("To help us confirm this, could you tell us:")
        lines.extend(f"  - {item}" for item in investigation["missing_information"])
        lines.append("")

    if resolution.get("requires_escalation"):
        reason = resolution.get("escalation_reason")
        lines.append(
            "We have escalated this to the relevant team"
            + (f": {reason}" if reason else ".")
        )
        lines.append("")

    if human_decision is not None and not human_decision.get("approved"):
        note = human_decision.get("note")
        lines.append(
            "A support engineer has reviewed this and is handling it directly"
            + (f": {note}" if note else ".")
        )
        lines.append("")

    return "\n".join(lines).strip()


def _render_internal_summary(
    ticket: Dict[str, Any],
    triage: Dict[str, Any],
    investigation: Dict[str, Any],
    resolution: Dict[str, Any],
    diagnostics: Optional[Dict[str, Any]],
    diag_error: Optional[Dict[str, Any]],
    kb_error: Optional[Dict[str, Any]],
) -> str:
    """The technician's view: everything at a glance, including the doubts."""
    lines = [
        f"[{ticket.get('ticket_id')}] {triage.get('category')}/{triage.get('subcategory')} "
        f"- {triage.get('priority')}",
        f"Service: {triage.get('affected_service') or 'unspecified'}",
        f"Impact: {triage.get('business_impact') or 'unspecified'}",
        f"Summary: {triage.get('summary')}",
        f"Finding: {investigation.get('finding')}",
        f"Root cause: {investigation.get('root_cause') or 'not determined'}",
        f"Confidence: investigation={investigation.get('confidence')} "
        f"resolution={resolution.get('confidence')}",
    ]

    if diag_error:
        lines.append(f"Diagnostics: UNAVAILABLE - {diag_error.get('message')}")
    elif diagnostics:
        checks = " ".join(f"{k}={diagnostics.get(k)}" for k in DIAGNOSTIC_KEYS)
        lines.append(f"Diagnostics: {checks}")
    else:
        lines.append("Diagnostics: not run")

    if kb_error:
        lines.append(f"KB: UNAVAILABLE - {kb_error.get('message')}")
    else:
        sources = investigation.get("evidence_sources") or {}
        lines.append(
            f"KB: {sources.get('kb_chunks', 0)} chunk(s) from "
            f"{sources.get('kb_documents') or 'no documents'}"
        )

    if investigation.get("contradictions"):
        lines.append(f"CONTRADICTIONS: {'; '.join(investigation['contradictions'])}")
    if resolution.get("approval_forced_because"):
        lines.append(f"Approval forced: {'; '.join(resolution['approval_forced_because'])}")

    return "\n".join(lines)


def _collect_sources(
    kb_chunks: Optional[List[Dict[str, Any]]],
    diagnostics: Optional[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Every piece of evidence, in a uniform shape.

    Content is truncated - the full text is in the investigation's own evidence
    array. This list is for showing provenance in a UI.
    """
    sources: List[Dict[str, Any]] = [
        {
            "source": "kb",
            "title": chunk.get("title"),
            "document": chunk.get("source"),
            "document_id": chunk.get("document_id"),
            "page_number": chunk.get("page_number"),
            "chunk_id": chunk.get("chunk_id"),
            "score": chunk.get("score"),
            "excerpt": (chunk.get("content") or "")[:220],
        }
        for chunk in (kb_chunks or [])
    ]

    if diagnostics:
        sources.append(
            {
                "source": "diagnostics",
                "title": "Network diagnostics",
                "result": _public_diagnostics(diagnostics),
            }
        )

    return sources


def _public_diagnostics(diagnostics: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Only the four booleans - not the service's internal attempt/scenario."""
    if not diagnostics:
        return None
    return {key: diagnostics.get(key) for key in DIAGNOSTIC_KEYS}


def _evidence_problems(
    kb_error: Optional[Dict[str, Any]],
    diag_error: Optional[Dict[str, Any]],
    investigation: Dict[str, Any],
) -> List[str]:
    """
    Anything that could not be checked. Surfaced at the TOP LEVEL of the report
    so a reader cannot miss that a conclusion was drawn with a gap in it.
    """
    problems: List[str] = []
    if kb_error:
        problems.append(f"knowledge base: {kb_error.get('message')}")
    if diag_error:
        problems.append(f"diagnostics: {diag_error.get('message')}")

    sources = investigation.get("evidence_sources") or {}
    if sources.get("kb_searched") and sources.get("kb_chunks") == 0 and not kb_error:
        problems.append("knowledge base: searched, but nothing relevant was found")

    return problems


def apply_human_decision(report: Dict[str, Any], decision: Dict[str, Any]) -> Dict[str, Any]:
    """
    Stamp a human approval, rejection or timeout onto an existing report.

    Called by its own activity after the orchestration resumes, so the decision
    and its timestamp are recorded in the execution history.

    FAILS CLOSED: anything that is not an explicit approval is treated as a
    rejection and escalated.
    """
    decision = decision or {}
    approved = decision.get("approved") is True  # strict - not truthiness

    report["human_review"] = {
        "approved": approved,
        "approver": decision.get("approver", "unknown"),
        "note": decision.get("note", ""),
        "timed_out": bool(decision.get("timed_out", False)),
        "reviewed_at": datetime.now(timezone.utc).isoformat(),
    }

    if not approved:
        report["status"] = STATUS_ESCALATED
        report["requires_escalation"] = True
        report["escalation_reason"] = (
            decision.get("note")
            or ("No human responded before the deadline." if decision.get("timed_out")
                else "The proposed resolution was rejected on review.")
        )
        report["recommended_action"] = f"Escalate: {report['escalation_reason']}"
    else:
        can_auto = bool((report.get("resolution_detail") or {}).get("can_auto_resolve"))
        report["status"] = STATUS_RESOLVED if can_auto else STATUS_PROPOSED
        report["recommended_action"] = "Send the recommended steps to the user"

    # Re-render the user-facing text now that the decision is known.
    report["user_response"] = _render_user_response(
        report.get("resolution_detail", {}),
        report.get("investigation", {}),
        report["human_review"],
    )

    log.info("[response_builder] human review: %s", json.dumps(report["human_review"]))
    return report
