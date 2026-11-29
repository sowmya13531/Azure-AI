"""
test_agents.py
==============
Run the ENTIRE agent pipeline locally, without Durable Functions.

    validate -> TRIAGE -> [tools per plan] -> INVESTIGATION -> RESOLUTION -> report

This is the same sequence the orchestrator performs, executed as plain Python.
It uses the identical agents, tools and prompts - the only thing missing is the
durability: no checkpoints, no retries, no replay, no dashboard.

That makes it the fastest way to iterate on prompts and agent logic. Once the
reasoning is right here, the orchestrator adds durability around it unchanged.

Run:
    python scripts/test_agents.py
    python scripts/test_agents.py --test 3
    python scripts/test_agents.py --all
    python scripts/test_agents.py --text "the printer on floor 3 is jammed"
    python scripts/test_agents.py --scenario healthy --stage triage
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import _bootstrap  # noqa: F401  - puts the repo root on sys.path

from agents import investigation_agent, resolution_agent, triage_agent
from output import response_builder
from services import config
from tools import knowledge_search

ROOT = Path(__file__).resolve().parent.parent
TICKETS_FILE = ROOT / "data" / "test-tickets.json"

DEFAULT_TEXT = "My laptop is connected to Wi-Fi but I cannot access the HR portal."


def banner(text: str) -> None:
    print()
    print("=" * 78)
    print(text)
    print("=" * 78)


def run_pipeline(ticket_input: dict, stop_after: str | None = None) -> dict | None:
    """Execute the full agent pipeline for one ticket."""

    # ---- 1. VALIDATE (deterministic, no AI) --------------------------------
    banner("STEP 1  VALIDATE   (deterministic - no model call)")
    validated = triage_agent.validate_ticket(ticket_input)
    if not validated.get("valid"):
        print(f"  REJECTED: {validated['reason']}")
        return None
    print(f"  ticket_id : {validated['ticket_id']}")
    print(f"  text      : {validated['text'][:100]}")

    # ---- 2. TRIAGE AGENT ---------------------------------------------------
    banner("STEP 2  TRIAGE AGENT   (sees ONLY the ticket text)")
    triage_result = triage_agent.triage(validated)
    print(json.dumps(triage_result, indent=2))

    plan = triage_result["investigation_plan"]
    print()
    print(f"  --> {triage_result['category']}/{triage_result['subcategory']} "
          f"{triage_result['priority']} | service={triage_result['affected_service']!r}")
    print(f"  --> PLAN: search_kb={plan['search_kb']}")
    print(f"      reason: {plan.get('reasoning')}")
    print("      In the workflow, this plan decides which activities get scheduled.")

    if stop_after == "triage":
        return None

    # ---- 3. TOOLS (conditional, per the plan) ------------------------------
    banner("STEP 3  RETRIEVAL   (Azure AI Search - the only evidence source)")
    kb_evidence = []

    if plan["search_kb"]:
        query = investigation_agent.build_search_query(validated, triage_result)
        print(f"  [knowledge_search] query: {query[:110]}")
        kb_evidence = knowledge_search.search_knowledge(query)
        if isinstance(kb_evidence, dict) and kb_evidence.get("error"):
            print(f"  [knowledge_search] TOOL ERROR: {kb_evidence['message']}")
            print(f"      hint: {kb_evidence['hint']}")
        else:
            print(f"  [knowledge_search] {len(kb_evidence)} chunk(s):")
            for c in kb_evidence:
                print(f"      sim={c['score']:.4f}  {c['source']} p.{c['page_number']} "
                      f"{c['chunk_id']}  {c['title']}")
    else:
        print("  [knowledge_search] SKIPPED - triage said the KB would not help")


    if stop_after == "retrieval":
        return None

    # ---- 4. INVESTIGATION AGENT --------------------------------------------
    banner("STEP 4  INVESTIGATION AGENT   (correlates everything)")
    investigation_result = investigation_agent.reason(
        validated, triage_result, kb_evidence
    )
    print(json.dumps(investigation_result, indent=2))

    if stop_after == "investigation":
        return None

    # ---- 5. RESOLUTION AGENT -----------------------------------------------
    banner("STEP 5  RESOLUTION AGENT   (decides what to DO)")
    resolution_result = resolution_agent.resolve(validated, triage_result, investigation_result)
    print(json.dumps(resolution_result, indent=2))

    if resolution_result.get("approval_forced_because"):
        print()
        print("  NOTE: human approval was FORCED by a guardrail in Python, not")
        print("        chosen by the model:")
        for reason in resolution_result["approval_forced_because"]:
            print(f"          - {reason}")

    if stop_after == "resolution":
        return None

    # ---- 6. RESPONSE BUILDER (no LLM) --------------------------------------
    banner("STEP 6  RESPONSE BUILDER   (deterministic - no model call)")
    report = response_builder.build_response(
        ticket=validated,
        triage_result=triage_result,
        investigation_result=investigation_result,
        resolution_result=resolution_result,
        kb_evidence=kb_evidence,
    )

    banner("FINAL REPORT")
    print(f"status              : {report['status']}")
    print(f"category            : {report['category']}/{report['subcategory']}  ({report['priority']})")
    print(f"confidence          : {report['confidence']}")
    print(f"requires_escalation : {report['requires_escalation']}")
    print(f"recommended_action  : {report['recommended_action']}")
    print()
    print("--- user_response ---")
    print(report["user_response"])
    print()
    print("--- internal_summary ---")
    print(report["internal_summary"])
    print()
    if report.get("evidence_unavailable"):
        print("--- evidence UNAVAILABLE ---")
        for problem in report["evidence_unavailable"]:
            print(f"  {problem}")
        print()
    print("--- sources ---")
    for s in report["sources"]:
        if s["source"] == "kb":
            print(f"  kb          {s['title']} ({s.get('document')} p.{s.get('page_number')} "
                  f"{s.get('chunk_id')}) score={s.get('score')}")
        else:
            print(f"  diagnostics {s['result']}")

    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the agent pipeline without Durable Functions.")
    parser.add_argument("--test", type=int, choices=[1, 2, 3, 4, 5, 6], default=1)
    parser.add_argument("--all", action="store_true", help="Run all five test tickets")
    parser.add_argument("--text", help="Use your own ticket text")
    parser.add_argument(
        "--stage",
        choices=["triage", "retrieval", "investigation", "resolution"],
        help="Stop after this stage",
    )
    parser.add_argument("--quiet", action="store_true", help="Hide agent/tool log lines")
    args = parser.parse_args()

    if not args.quiet:
        logging.basicConfig(level=logging.INFO, format="  %(name)-26s %(message)s")

    if not config.AZURE_ENDPOINT or not config.AZURE_API_KEY:
        print("ERROR: AZURE_ENDPOINT / AZURE_API_KEY not set. Copy .env.example to .env.")
        return 1

    if args.text:
        tickets = [{
            "name": "custom ticket",
            "payload": {
                "ticket_id": "TICKET-CUSTOM",
                "text": args.text,
            },
        }]
    else:
        with TICKETS_FILE.open(encoding="utf-8") as f:
            all_tickets = json.load(f)["tickets"]
        tickets = all_tickets if args.all else [all_tickets[args.test - 1]]

    for ticket in tickets:
        print()
        print("#" * 78)
        print(f"# {ticket['name']}")
        if ticket.get("expectation"):
            print(f"# expected: {ticket['expectation']}")
        print("#" * 78)

        payload = dict(ticket["payload"])

        try:
            run_pipeline(payload, stop_after=args.stage)
        except RuntimeError as exc:
            print(f"\nERROR: {exc}")
            return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
