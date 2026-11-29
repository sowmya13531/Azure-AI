"""
schemas.results
===============
Pydantic models for every structured output in the system.

WHY PYDANTIC AND NOT RAW DICTS
------------------------------
An LLM asked for JSON usually returns the right shape. "Usually" is the
problem: the failure surfaces three activities later as a KeyError inside the
orchestrator, where it is expensive to debug and has already cost you two model
calls.

Validating at the boundary means a malformed field is caught, logged and
repaired at the exact step that produced it.

TOLERANT BY DESIGN
------------------
Every model here uses defaults rather than required fields, and coerces where
it sensibly can. A missing "subcategory" should not fail a ticket. Genuinely
unusable output is caught by the validators and replaced with a safe value -
never silently, always with a log line.

Durable Functions passes JSON between activities, so everything round-trips
through .model_dump() on the way out and .model_validate() on the way in.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator

log = logging.getLogger("schemas")


# ---------------------------------------------------------------------------
# Shared vocabularies
# ---------------------------------------------------------------------------
# Priority uses the P1-P4 convention from the KB's ticket priority guidelines.
VALID_PRIORITIES = {"P1", "P2", "P3", "P4"}

PRIORITY_ALIASES = {
    "critical": "P1",
    "urgent": "P1",
    "high": "P2",
    "medium": "P3",
    "normal": "P3",
    "low": "P4",
    "1": "P1",
    "2": "P2",
    "3": "P3",
    "4": "P4",
}


def _coerce_priority(value: Any) -> str:
    """Accept P1-P4, or map common words onto them. Default P3."""
    if value is None:
        return "P3"
    text = str(value).strip().upper()
    if text in VALID_PRIORITIES:
        return text
    mapped = PRIORITY_ALIASES.get(str(value).strip().lower())
    if mapped:
        return mapped
    log.warning("[schemas] unrecognised priority %r -> defaulting to P3", value)
    return "P3"


def _as_list(value: Any) -> List[Any]:
    """Models occasionally return a string where a list was asked for."""
    if value is None or value == "":
        return []
    if isinstance(value, list):
        return [v for v in value if v not in (None, "")]
    return [value]


def _clamp_confidence(value: Any) -> float:
    """Confidence must be a float in [0, 1]. Anything else becomes 0.5."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        log.warning("[schemas] non-numeric confidence %r -> defaulting to 0.5", value)
        return 0.5
    if number > 1.0 and number <= 100.0:
        number = number / 100.0  # the model gave a percentage
    return round(max(0.0, min(1.0, number)), 2)


# ---------------------------------------------------------------------------
# TRIAGE
# ---------------------------------------------------------------------------
class InvestigationPlan(BaseModel):
    """
    What evidence the triage agent thinks is worth gathering.

    Azure AI Search is the only evidence source, so this is a single decision:
    is company documentation likely to help with this ticket?
    """

    search_kb: bool = Field(True, description="Query the knowledge base?")
    reasoning: str = Field("", description="One sentence explaining the choice")


class TriageResult(BaseModel):
    """Output of AGENT 1. Understands the ticket and plans the investigation."""

    category: str = Field("Other", description="e.g. VPN, Account/Password, Hardware")
    subcategory: str = Field("", description="e.g. Connection Failure")
    priority: str = Field("P3", description="P1 (critical) to P4 (low)")

    summary: str = Field("", description="Neutral restatement of the problem")
    affected_service: str = Field("", description="e.g. Corporate VPN, HR Portal")
    affected_user_or_device: str = Field("", description="e.g. laptop, user@corp")
    business_impact: str = Field("", description="What the user cannot do")

    symptoms: List[str] = Field(default_factory=list)
    entities: Dict[str, Any] = Field(default_factory=dict)
    missing_information: List[str] = Field(default_factory=list)

    investigation_plan: InvestigationPlan = Field(default_factory=InvestigationPlan)

    @field_validator("priority", mode="before")
    @classmethod
    def _priority(cls, v: Any) -> str:
        return _coerce_priority(v)

    @field_validator("symptoms", "missing_information", mode="before")
    @classmethod
    def _lists(cls, v: Any) -> List[Any]:
        return _as_list(v)

    @field_validator("entities", mode="before")
    @classmethod
    def _entities(cls, v: Any) -> Dict[str, Any]:
        return v if isinstance(v, dict) else {}

    @field_validator("category", "subcategory", "summary", "affected_service",
                     "affected_user_or_device", "business_impact", mode="before")
    @classmethod
    def _strings(cls, v: Any) -> str:
        return "" if v is None else str(v)


# ---------------------------------------------------------------------------
# INVESTIGATION
# ---------------------------------------------------------------------------
class EvidenceItem(BaseModel):
    """One piece of evidence the investigation agent actually relied on."""

    source: str = Field("kb", description="kb | diagnostics")
    title: str = Field("", description="Document title, or 'Network diagnostics'")
    detail: str = Field("", description="What this evidence shows")


class InvestigationResult(BaseModel):
    """Output of AGENT 2. Determines what is actually true."""

    finding: str = Field("", description="What is happening")
    root_cause: Optional[str] = Field(None, description="The underlying cause, or null")

    evidence: List[Any] = Field(default_factory=list)
    confidence: float = Field(0.5, ge=0.0, le=1.0)

    missing_information: List[str] = Field(default_factory=list)
    contradictions: List[str] = Field(default_factory=list)

    requires_more_investigation: bool = False
    requires_escalation: bool = False

    # Provenance: what the agent was GIVEN, regardless of what it cited.
    # Filled in by the agent, not the model - so it cannot be faked.
    evidence_sources: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("confidence", mode="before")
    @classmethod
    def _confidence(cls, v: Any) -> float:
        return _clamp_confidence(v)

    @field_validator("evidence", "missing_information", "contradictions", mode="before")
    @classmethod
    def _lists(cls, v: Any) -> List[Any]:
        return _as_list(v)

    @field_validator("finding", mode="before")
    @classmethod
    def _finding(cls, v: Any) -> str:
        return "" if v is None else str(v)


# ---------------------------------------------------------------------------
# RESOLUTION
# ---------------------------------------------------------------------------
class ResolutionResult(BaseModel):
    """Output of AGENT 3. Decides what should be done, and who must sign off."""

    resolution: str = Field("", description="What should happen and why")
    steps: List[str] = Field(default_factory=list, description="Ordered, imperative")
    reasoning: str = Field("", description="Why this resolution fits the evidence")

    confidence: float = Field(0.5, ge=0.0, le=1.0)

    can_auto_resolve: bool = False
    requires_human_approval: bool = False
    requires_escalation: bool = False
    escalation_reason: Optional[str] = None

    # Populated by deterministic guardrails in the agent, not by the model.
    approval_forced_because: List[str] = Field(default_factory=list)

    @field_validator("confidence", mode="before")
    @classmethod
    def _confidence(cls, v: Any) -> float:
        return _clamp_confidence(v)

    @field_validator("steps", "approval_forced_because", mode="before")
    @classmethod
    def _lists(cls, v: Any) -> List[Any]:
        return [str(item).strip() for item in _as_list(v) if str(item).strip()]

    @field_validator("resolution", "reasoning", mode="before")
    @classmethod
    def _strings(cls, v: Any) -> str:
        return "" if v is None else str(v)


# ---------------------------------------------------------------------------
# TOOL OUTPUTS
# ---------------------------------------------------------------------------
class KBChunk(BaseModel):
    """
    One retrieved knowledge-base chunk.

    Field names mirror the Azure AI Search index exactly, so evidence can be
    cited as "<source> page <page_number>".
    """

    source_type: str = "kb"
    id: str = ""
    document_id: str = ""
    chunk_id: str = ""
    title: str = ""
    content: str = ""
    source: str = ""
    page_number: Optional[int] = None
    score: float = 0.0


class ToolError(BaseModel):
    """
    A tool failure that must NOT be retried, returned instead of raised.

    Durable retries anything an activity raises. For a permanent failure -
    bad credentials, a KB that was never ingested - retrying three times just
    burns time and still fails. Returning this instead means no retry, and the
    investigation agent is told plainly that the evidence is unavailable.
    """

    error: bool = True
    permanent: bool = True
    tool: str = ""
    message: str = ""
    hint: str = ""


def safe_validate(model: type[BaseModel], data: Any, label: str) -> BaseModel:
    """
    Validate model output, falling back to defaults rather than crashing.

    A ValidationError here means the LLM returned something structurally wrong.
    We log it loudly and continue with a default instance, because losing the
    whole ticket to one malformed field is a worse outcome than proceeding with
    a low-confidence default that the guardrails will then catch.
    """
    try:
        return model.model_validate(data if isinstance(data, dict) else {})
    except Exception as exc:  # noqa: BLE001 - pydantic ValidationError and friends
        log.error(
            "[schemas] %s failed validation (%s). Falling back to defaults. Raw: %r",
            label,
            exc,
            str(data)[:300],
        )
        return model()
