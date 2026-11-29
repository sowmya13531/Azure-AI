"""
tools.knowledge_search
======================
THE RETRIEVAL TOOL. Queries the Azure AI Search knowledge base.

    query text -> embedding (Foundry) -> Azure AI Search -> top-k chunks

WHAT THIS IS NOT
----------------
It is NOT an agent. It has no judgement: the triage agent decides whether a KB
lookup is warranted, and the investigation agent interprets what comes back.

It NEVER ingests. The index is built by the kb_orchestrator Durable workflow.
services/azure_search.py keeps the query client and the index-management
client separate, so nothing on this path can write to the index.

EVIDENCE METADATA
-----------------
Every result carries source, page_number, chunk_id and document_id. The
investigation agent needs these to say WHERE a claim came from - "per
IT_Policies.pdf page 2" is checkable; "per company policy" is not.

ERRORS ARE EXPLICIT, NEVER SILENT
---------------------------------
Three outcomes are kept distinct, because they mean completely different
things to the investigation agent:

    list of chunks   we looked and found these
    empty list       we looked and found nothing relevant
    ToolError dict   we could NOT look - evidence is unavailable

An empty list reads as "the KB has no guidance on this". A ToolError must not.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Union

from schemas import ToolError
from services import azure_search, config
from services.azure_openai import ModelPermanentError, embed_one

log = logging.getLogger("tools.knowledge_search")

SearchResult = Union[List[Dict[str, Any]], Dict[str, Any]]


def search_knowledge(query: str, top_k: int = None, mode: str = None) -> SearchResult:
    """
    Retrieve the KB chunks most relevant to a query.

    Args:
        query: natural-language text, usually the ticket plus its triage summary
        top_k: how many chunks to return (default SEARCH_TOP_K, normally 4)
        mode:  "hybrid" (BM25 + vector, default) or "vector" (pure ANN)

    Returns a list of evidence dicts, best match first:

        [{"source_type": "kb",
          "document_id": "doc-a1b2c3",
          "chunk_id": "chunk_007",
          "title": "IT Support Knowledge Base",
          "content": "Employees should use the approved self-service...",
          "source": "IT_Ticket_Knowledge_Base_Policies.pdf",
          "page_number": 1,
          "score": 0.0312}, ...]

    Or a ToolError dict when retrieval could not be performed at all.

    ABOUT THE SCORE
    Vector mode returns cosine similarity. Hybrid returns a Reciprocal Rank
    Fusion score, a much smaller number on a different scale. Compare ordering
    between modes, never the raw numbers.
    """
    if not query or not query.strip():
        return ToolError(
            tool="knowledge_search",
            message="Empty query - nothing to search for.",
            hint="The ticket text was blank after validation.",
        ).model_dump()

    # ---- 1. is the index there at all? (cheap, no embedding call yet) ------
    try:
        if not azure_search.index_exists():
            log.error("[knowledge_search] index %s missing", config.AZURE_SEARCH_INDEX)
            return ToolError(
                tool="knowledge_search",
                message=(
                    f"Azure AI Search index {config.AZURE_SEARCH_INDEX!r} does not exist."
                ),
                hint="Ingest a KB document first: POST /api/kb/upload",
            ).model_dump()
    except azure_search.SearchPermanentError as exc:
        log.error("[knowledge_search] permanent search failure: %s", exc)
        return ToolError(
            tool="knowledge_search",
            message=f"Azure AI Search unavailable: {exc}",
            hint="Check AZURE_SEARCH_ENDPOINT and AZURE_SEARCH_KEY.",
        ).model_dump()
    # SearchTransientError deliberately propagates so Durable retries.

    # ---- 2. embed the query with the SAME model that built the index -------
    try:
        query_vector = embed_one(query)
    except ModelPermanentError as exc:
        log.error("[knowledge_search] permanent embedding failure: %s", exc)
        return ToolError(
            tool="knowledge_search",
            message=f"Embedding generation failed permanently: {exc}",
            hint="Check AZURE_API_KEY, AZURE_ENDPOINT and the EMBEDDING_MODEL deployment.",
        ).model_dump()
    # ModelTransientError propagates so Durable retries.

    k = top_k or config.SEARCH_TOP_K
    chosen_mode = (mode or config.SEARCH_MODE).lower()

    log.info(
        "[knowledge_search] mode=%s top_k=%d dims=%d query=%r",
        chosen_mode,
        k,
        len(query_vector),
        query[:70],
    )

    # ---- 3. search ---------------------------------------------------------
    try:
        chunks = azure_search.search(query, query_vector, top_k=k, mode=chosen_mode)
    except azure_search.SearchPermanentError as exc:
        log.error("[knowledge_search] permanent search failure: %s", exc)
        return ToolError(
            tool="knowledge_search",
            message=f"Azure AI Search query failed: {exc}",
            hint=f"Check the index {config.AZURE_SEARCH_INDEX!r} schema and credentials.",
        ).model_dump()

    # Log every chunk retrieved, with its citation. You should always be able
    # to trace a sentence in the final answer back to a line printed here.
    log.info("[knowledge_search] %d chunk(s) retrieved", len(chunks))
    for c in chunks:
        log.info(
            "    score=%.5f  %s p.%s %s  %s...",
            c["score"],
            c.get("source"),
            c.get("page_number"),
            c.get("chunk_id"),
            (c.get("content") or "")[:70].replace("\n", " "),
        )

    return chunks


def is_available() -> Dict[str, Any]:
    """Cheap health probe. Makes no embedding call and costs nothing."""
    return azure_search.health()
