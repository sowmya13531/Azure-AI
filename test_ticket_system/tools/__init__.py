"""
tools
=====
CAPABILITIES the workflow uses. Not agents.

    knowledge_search.py    query the Azure AI Search KB index
    diagnostics_client.py  call the FastAPI diagnostics service
    kb_ingestion.py        extract / chunk / embed / index a PDF

WHAT MAKES SOMETHING A TOOL RATHER THAN AN AGENT
------------------------------------------------
A tool is deterministic and has no judgement. Give it the same input twice and
it does the same thing twice. It never decides whether it should run -
something else decides that.

    knowledge_search    takes a query, returns chunks. It does not decide
                        whether a KB lookup was warranted.
    diagnostics_client  takes a ticket, returns network booleans. It does not
                        interpret them.
    kb_ingestion        takes a PDF reference, produces indexed chunks. Its
                        only model call is the embedding model, which cannot
                        reason.

Azure AI Search is a search engine. Blob Storage is a filesystem. FastAPI is a
web service. None of them reason, so none of them are agents. Calling them
agents would hide where the real decisions are made - which is only ever
inside agents/.
"""

from tools.diagnostics_client import run_diagnostics
from tools.knowledge_search import search_knowledge

__all__ = ["search_knowledge", "run_diagnostics"]
