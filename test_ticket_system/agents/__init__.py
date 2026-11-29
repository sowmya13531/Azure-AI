"""
agents
======
THE THREE AI AGENTS. Nothing else in this project is an agent.

    1. triage_agent        understand the ticket, plan the investigation
    2. investigation_agent reason over evidence, find the root cause
    3. resolution_agent    decide what should be done about it

WHAT MAKES SOMETHING AN AGENT HERE
----------------------------------
It calls a language model and produces a JUDGEMENT that changes what the system
does next. All three do. Nothing else in this codebase does.

    triage        decides which tools run       -> drives orchestrator branching
    investigation decides what is true          -> drives confidence
    resolution    decides what should happen    -> drives approval/escalation

WHAT IS DELIBERATELY NOT AN AGENT
---------------------------------
    tools/knowledge_search    Azure AI Search is a search engine. Give it the
                              same query twice, it returns the same chunks.
                              No judgement, so not an agent.

    output/response_builder   Formats a settled decision into text. It does not
                              reason about the problem. Not an agent.

    services/*                Clients over Azure OpenAI and Azure AI Search.
                              Wires, not decision-makers.

Calling all of those "agents" would have hidden where the real decisions in
this system are made. They are made in exactly three places, and they are all
in this package.

THE FLOW
--------
    validate (deterministic, in triage_agent)
        |
    triage_agent.triage()                  -> investigation_plan
        |
    [orchestrator retrieves from Azure AI Search]  -> kb_evidence
        |
    investigation_agent.reason()           -> root cause + confidence
        |
    resolution_agent.resolve()             -> steps + governance decisions
        |
    [orchestrator pauses if approval required]
        |
    output/response_builder                -> the final report
"""

from agents.investigation_agent import build_search_query, reason
from agents.resolution_agent import resolve
from agents.triage_agent import triage, validate_ticket

__all__ = [
    "validate_ticket",
    "triage",
    "build_search_query",
    "reason",
    "resolve",
]
