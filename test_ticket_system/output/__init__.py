"""
output
======
The final formatting stage. NOT an agent.

    response_builder.py   structured resolution -> user response, internal
                          summary, recommended action, status, sources

Every decision has already been made by the time anything in this package runs.
There is no model call here, deliberately: the shape of the output is a contract
with whatever consumes the API, and contracts are built by code that either
produces the right keys or raises - not by a model that usually does.
"""

from output.response_builder import apply_human_decision, build_response

__all__ = ["build_response", "apply_human_decision"]
