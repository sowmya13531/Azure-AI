"""
prompts
=======
Every prompt in the system, one module per agent.

    triage.py         understand and plan
    investigation.py  reason over evidence
    resolution.py     decide what to do

Prompts live apart from the agents that use them because this is the part you
tune most often, and because a copy-paste divergence between "the prompt I
tested" and "the prompt that runs" is the most expensive bug in an LLM system.
The agents import from here; so do the test scripts. There is exactly one copy.

Read these files before reading the agents. The behaviour of this system is
defined far more by what is in here than by the Python around it.
"""
