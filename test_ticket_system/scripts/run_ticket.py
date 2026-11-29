"""
run_ticket.py
=============
End-to-end driver. Posts a ticket to the Durable Functions app, polls until the
orchestration finishes, and prints the final report.

Needs the whole local stack running:
    docker run -d --name dtsemulator -p 8080:8080 -p 8082:8082 mcr.microsoft.com/dts/dts-emulator:latest
    docker run -d --name azurite -p 10000:10000 -p 10001:10001 -p 10002:10002 mcr.microsoft.com/azure-storage/azurite
    cd durable-app && func start

For iterating on agent logic WITHOUT any of that, use scripts/test_agents.py.

Run:
    python scripts/run_ticket.py                          # test 1 (password reset)
    python scripts/run_ticket.py --test 2                 # VPN, both tools
    python scripts/run_ticket.py --test 3                 # overheating laptop, P1
    python scripts/run_ticket.py --all                    # all six
    python scripts/run_ticket.py --text "my own ticket"
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
TICKETS_FILE = ROOT / "data" / "test-tickets.json"

FUNCTION_BASE_URL = "http://localhost:7071"
POLL_INTERVAL_SECONDS = 2
POLL_TIMEOUT_SECONDS = 240


def load_tickets() -> list[dict]:
    with TICKETS_FILE.open(encoding="utf-8") as f:
        return json.load(f)["tickets"]


def post_ticket(payload: dict) -> dict:
    """Start the orchestration. Returns the management-URL payload."""
    url = f"{FUNCTION_BASE_URL}/api/tickets"

    print(f"POST {url}")
    print(json.dumps(payload, indent=2))
    print()

    response = requests.post(url, json=payload, timeout=30)
    response.raise_for_status()
    data = response.json()

    print(f"HTTP {response.status_code} - orchestration accepted")
    print(f"  instance id : {data.get('id')}")
    print()
    print("Notice how fast that returned. The workflow has NOT run yet - the")
    print("starter only handed it to the durable backend.")
    print()
    return data


def poll(status_url: str, instance_id: str) -> dict:
    """
    Poll until the orchestration reaches a terminal state.

    Watch the customStatus line: it names each stage as the workflow moves
    through triage -> evidence -> investigation -> resolution -> report. If it
    stops at "AWAITING HUMAN APPROVAL", the resolution agent decided a human
    must sign off - see the approval command printed below.
    """
    print("Polling", end="", flush=True)
    deadline = time.time() + POLL_TIMEOUT_SECONDS
    last_custom = None
    approval_hint_shown = False

    while time.time() < deadline:
        state = requests.get(status_url, timeout=30).json()
        runtime_status = state.get("runtimeStatus")
        custom = state.get("customStatus")

        if custom and custom != last_custom:
            print(f"\n  [{runtime_status}] {custom}", end="", flush=True)
            last_custom = custom

            if custom == "AWAITING HUMAN APPROVAL" and not approval_hint_shown:
                approval_hint_shown = True
                print("\n\n  The workflow has PAUSED. It costs nothing while it waits.")
                print("  Approve it from another terminal with:")
                print(f"    curl -X POST {FUNCTION_BASE_URL}/api/approve/{instance_id} \\")
                print('         -H "Content-Type: application/json" \\')
                print('         -d "{\\"approved\\": true, \\"approver\\": \\"you\\"}"')
                print("\n  Continuing to poll", end="", flush=True)
        else:
            print(".", end="", flush=True)

        if runtime_status in ("Completed", "Failed", "Terminated"):
            print(f"\n\nFinal runtimeStatus: {runtime_status}\n")
            return state

        time.sleep(POLL_INTERVAL_SECONDS)

    print("\n\nTimed out waiting for the orchestration.")
    print("If it is still AWAITING HUMAN APPROVAL, that is correct behaviour -")
    print("approve it with the command above and it will resume.")
    return {"runtimeStatus": "TimedOutClientSide"}


def print_report(state: dict) -> None:
    report = state.get("output")

    print("=" * 78)
    print("FINAL REPORT")
    print("=" * 78)

    if report is None:
        print("No output. Full status payload:")
        print(json.dumps(state, indent=2))
        return

    if not isinstance(report, dict):
        print(json.dumps(report, indent=2))
        return

    if report.get("status") == "rejected":
        print(f"REJECTED at validation: {report.get('reason')}")
        return

    print(f"status              : {report.get('status')}")
    print(f"category            : {report.get('category')}/{report.get('subcategory')} "
          f"({report.get('priority')})")
    print(f"affected_service    : {report.get('affected_service')}")
    print(f"confidence          : resolution={report.get('confidence')} "
          f"investigation={report.get('investigation_confidence')}")
    print(f"approval required   : {report.get('requires_human_approval')}")
    print(f"escalation required : {report.get('requires_escalation')}")
    if report.get("escalation_reason"):
        print(f"escalation reason   : {report['escalation_reason']}")
    print(f"recommended_action  : {report.get('recommended_action')}")

    if report.get("approval_forced_because"):
        print()
        print("  approval was FORCED by a Python guardrail, not chosen by the model:")
        for reason in report["approval_forced_because"]:
            print(f"    - {reason}")

    print()
    print("--- issue summary ---")
    print(report.get("issue_summary"))

    print()
    print("--- findings ---")
    print(report.get("findings"))

    print()
    print("--- user response ---")
    print(report.get("user_response"))

    if report.get("evidence_unavailable"):
        print()
        print("--- evidence UNAVAILABLE ---")
        for problem in report["evidence_unavailable"]:
            print(f"  {problem}")

    print()
    print("--- sources ---")
    for s in report.get("sources", []):
        if s.get("source") == "kb":
            print(f"  kb          {s.get('title')} "
                  f"({s.get('document')} p.{s.get('page_number')} {s.get('chunk_id')}) "
                  f"score={s.get('score')}")
        else:
            print(f"  diagnostics {s.get('result')}")
    if not report.get("sources"):
        print("  (none - no evidence was gathered)")

    if report.get("human_review"):
        print()
        print(f"--- human review --- {report['human_review']}")


def run_one(payload: dict) -> None:
    started = post_ticket(payload)
    state = poll(started["statusQueryGetUri"], started["id"])
    print_report(state)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a ticket through the durable workflow.")
    parser.add_argument("--test", type=int, choices=[1, 2, 3, 4, 5, 6], default=1)
    parser.add_argument("--all", action="store_true", help="Run every test ticket in sequence")
    parser.add_argument("--text", help="Use your own ticket text instead of a canned test")
    args = parser.parse_args()

    try:
        requests.get(f"{FUNCTION_BASE_URL}/api/status/ping", timeout=5)
    except requests.exceptions.ConnectionError:
        print(f"ERROR: cannot reach the function app at {FUNCTION_BASE_URL}")
        print("Start it first:  cd durable-app && func start")
        return 1
    except requests.exceptions.RequestException:
        pass  # a 404 from the ping is fine - the host answered

    tickets = load_tickets()

    if args.all:
        for ticket in tickets:
            print("\n" + "#" * 78)
            print(f"# {ticket['name']}")
            print("#" * 78 + "\n")
            run_one(ticket["payload"])
            print("\n")
        return 0

    if args.text:
        payload = {
            "ticket_id": "TICKET-CUSTOM",
            "text": args.text,
            "requester": "cli",
        }
    else:
        ticket = tickets[args.test - 1]
        print("#" * 78)
        print(f"# {ticket['name']}")
        print(f"# expectation: {ticket['expectation']}")
        print("#" * 78 + "\n")
        payload = dict(ticket["payload"])

    run_one(payload)
    return 0


if __name__ == "__main__":
    sys.exit(main())
