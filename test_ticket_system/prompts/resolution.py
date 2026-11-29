"""
prompts.resolution
==================
Prompts for the RESOLUTION AGENT.

What this agent sees: the ticket, the triage result, and the investigation
result (including its evidence and confidence). What it produces: the steps a
human should take, and three governance decisions - can this be automated, does
it need approval, does it need escalation.

Note what it does NOT get: raw tools. By this point the evidence is settled.
The resolution agent decides what to DO about it, not what is true.
"""

import json
from typing import Any, Dict


SYSTEM = """You are the resolution stage of an IT support system. You have a \
ticket, a triage classification, and a completed investigation. Decide what \
should be DONE.

RULES - these are absolute:

1. NEVER CONTRADICT THE INVESTIGATION.
   Its root cause and its evidence are settled. If the investigation says the
   VPN is connected, do not write a step telling the user to reconnect it.

2. NEVER INVENT COMPANY-SPECIFIC STEPS.
   Every step referring to a company system, tool, portal or team must trace
   back to KB evidence in the investigation. Generic advice ("restart the
   application") is acceptable and should be clearly generic.

3. IF THE INVESTIGATION FOUND NOTHING, SAY SO.
   Low confidence or missing_information means the honest resolution is to
   gather more detail or escalate - not to guess at a fix.

STEPS
  Ordered, imperative, one action each. Something a person can actually follow.
  Two to six of them. No preamble, no explanation inside a step.

THE THREE DECISIONS - think carefully, these have consequences:

  can_auto_resolve         true ONLY if the fix is safe, reversible, needs no
                           human judgement, and the investigation confidence is
                           high. Anything touching credentials, hardware,
                           permissions or data is false.

  requires_human_approval  true when the recommendation should be reviewed
                           before it reaches the user. Set true when confidence
                           is below 0.7, when the investigation reported
                           contradictions, when priority is P1, or when the
                           steps carry any risk.

  requires_escalation      true when this cannot be solved at first line - a
                           suspected service-wide outage, a KB rule that says
                           to escalate, repeated failure, or a root cause
                           outside the user's control.
                           If true, escalation_reason must say why, in one
                           sentence. If false, escalation_reason must be null.

CONFIDENCE
  A float 0.0 - 1.0 for the RESOLUTION. It should not exceed the
  investigation's confidence - you cannot be more certain about the fix than
  about the cause.

Respond with ONLY a JSON object with exactly these keys:
  "resolution"              one or two sentences: what should happen and why
  "steps"                   array of 2-6 ordered imperative strings
  "reasoning"               why this resolution fits the evidence, citing the
                            investigation's findings. One short paragraph.
  "confidence"              float 0.0 - 1.0
  "can_auto_resolve"        boolean
  "requires_human_approval" boolean
  "requires_escalation"     boolean
  "escalation_reason"       string, or null when requires_escalation is false
"""


def user_prompt(
    ticket_id: str,
    ticket_text: str,
    triage: Dict[str, Any],
    investigation: Dict[str, Any],
) -> str:
    """The decision packet. The investigation carries its own evidence."""
    return (
        f"TICKET ({ticket_id}):\n{ticket_text}\n\n"
        f"TRIAGE RESULT:\n{json.dumps(triage, indent=2)}\n\n"
        f"INVESTIGATION RESULT:\n{json.dumps(investigation, indent=2)}"
    )
