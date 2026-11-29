"""
schemas
=======
Pydantic models for every structured output in the system.

    TriageResult         AGENT 1 output
    InvestigationResult  AGENT 2 output
    ResolutionResult     AGENT 3 output
    InvestigationPlan    the branching decision inside TriageResult
    KBChunk              one retrieved knowledge-base chunk
    ToolError            a permanent tool failure, returned rather than raised

Validating LLM output at the boundary means a malformed field is caught at the
step that produced it - not three activities later, inside the orchestrator,
after two more model calls have already been paid for.
"""

from schemas.results import (
    EvidenceItem,
    InvestigationPlan,
    InvestigationResult,
    KBChunk,
    ResolutionResult,
    ToolError,
    TriageResult,
    safe_validate,
)

__all__ = [
    "TriageResult",
    "InvestigationPlan",
    "InvestigationResult",
    "ResolutionResult",
    "EvidenceItem",
    "KBChunk",
    "ToolError",
    "safe_validate",
]
