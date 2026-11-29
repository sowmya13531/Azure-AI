"""
test_search.py
==============
Test the knowledge_search TOOL on its own - no agents, no Durable Functions.

    query -> embedding (Foundry) -> Azure AI Search -> top-k chunks

Calls tools/knowledge_search.py, the same tool the workflow uses, so what you
see here is exactly what the investigation agent receives.

COST: one embedding call per query. Fractions of a cent.

Run:
    python scripts/test_search.py
    python scripts/test_search.py "I forgot my password"
    python scripts/test_search.py "vpn will not connect" --k 6
    python scripts/test_search.py "burning smell" --compare
"""

from __future__ import annotations

import argparse
import logging
import sys

import _bootstrap  # noqa: F401  - puts the repo root on sys.path

from services import config
from tools.knowledge_search import is_available, search_knowledge

DEFAULT_QUERY = "I am working from home and the corporate VPN keeps failing to connect."


def show(title: str, result) -> bool:
    """Print one result set. Returns False if it was a tool error."""
    print("-" * 78)
    print(title)
    print("-" * 78)

    if isinstance(result, dict) and result.get("error"):
        print(f"\n  TOOL ERROR: {result['message']}")
        print(f"  hint: {result['hint']}")
        print()
        print("  This is NOT the same as 'no results'. The investigation agent")
        print("  is told the evidence is UNAVAILABLE and lowers its confidence,")
        print("  rather than concluding the KB has no guidance.")
        return False

    if not result:
        print("\n  Nothing relevant found.")
        print("  The KB was searched successfully and returned no close matches.")
        print("  The agent is told this explicitly and must say so rather than")
        print("  inventing company policy.")
        return True

    for rank, c in enumerate(result, start=1):
        print(f"\n#{rank}  score={c['score']:.5f}  {c['title']}")
        print(f"    source : {c['source']}  page {c['page_number']}  ({c['chunk_id']})")
        print(f"    doc_id : {c['document_id']}")
        print(f"    {c['content']}")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Test the Azure AI Search retrieval tool.")
    parser.add_argument("query", nargs="?", default=DEFAULT_QUERY)
    parser.add_argument("--k", type=int, default=None, help="How many chunks to retrieve")
    parser.add_argument("--mode", choices=["hybrid", "vector"], default=None)
    parser.add_argument("--compare", action="store_true", help="Run hybrid AND vector side by side")
    parser.add_argument("--quiet", action="store_true", help="Hide the tool's own log lines")
    args = parser.parse_args()

    if not args.quiet:
        logging.basicConfig(level=logging.INFO, format="  %(name)-24s %(message)s")

    print("=" * 78)
    print("KNOWLEDGE SEARCH TOOL TEST")
    print("=" * 78)
    print(f"Query    : {args.query}")
    print(f"Endpoint : {config.AZURE_SEARCH_ENDPOINT or '(MISSING)'}")
    print(f"Index    : {config.AZURE_SEARCH_INDEX}")
    print(f"Model    : {config.EMBEDDING_MODEL} ({config.EMBEDDING_DIMENSIONS} dims)")
    print(f"Mode     : {args.mode or config.SEARCH_MODE}")
    print(f"Top-k    : {args.k or config.SEARCH_TOP_K}")
    print()

    stats = is_available()
    if not stats.get("available"):
        print(f"ERROR: {stats.get('error')}")
        return 1
    if not stats.get("index_exists"):
        print(f"ERROR: index {stats.get('index')!r} does not exist.")
        print("Ingest a document first:  POST /api/kb/upload   or")
        print("                          python scripts/ingest_kb.py")
        return 1
    if not stats.get("ingested"):
        print(f"ERROR: index {stats.get('index')!r} exists but holds 0 chunks.")
        return 1
    print(f"Index holds {stats['chunk_count']} chunk(s).\n")

    if args.compare:
        ok = show("HYBRID  (BM25 keyword + vector, fused by RRF)",
                  search_knowledge(args.query, top_k=args.k, mode="hybrid"))
        print()
        ok = show("VECTOR ONLY  (pure nearest-neighbour)",
                  search_knowledge(args.query, top_k=args.k, mode="vector")) and ok
        print()
        print("-" * 78)
        print("READING THE TWO")
        print("-" * 78)
        print("The SCORES ARE NOT COMPARABLE. Vector mode returns cosine")
        print("similarity; hybrid returns a Reciprocal Rank Fusion score, a much")
        print("smaller number on a different scale. Compare the ORDERING and")
        print("WHICH chunks appear, not the numbers.")
        return 0 if ok else 1

    ok = show("RETRIEVED CHUNKS  (exactly what the investigation agent receives)",
              search_knowledge(args.query, top_k=args.k, mode=args.mode))
    if ok:
        print()
        print("-" * 78)
        print("Every chunk carries source + page_number + chunk_id, so the")
        print("investigation agent can cite WHERE a claim came from. These are")
        print("EVIDENCE, not an answer - nothing has been generated yet.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
