"""
ingest_kb.py
============
Thin convenience wrapper around the KB upload endpoint.

    POST /api/kb/upload  ->  Blob Storage  ->  kb_orchestrator
        extract_pdf -> chunk_document -> generate_embeddings
        -> store_vectors -> validate_kb

THIS SCRIPT IS OPTIONAL.
------------------------
The application does NOT depend on it. Ingestion is an HTTP endpoint; this is
just a curl replacement that also polls the orchestration to completion so you
can watch the whole pipeline from one terminal.

It performs no ingestion of its own - no local chunking, no direct writes to
Azure AI Search. Everything happens inside the Durable workflow, exactly as it
would if you called the endpoint from Postman.

Run:
    python scripts/ingest_kb.py path/to/document.pdf
    python scripts/ingest_kb.py path/to/document.pdf --no-wait
    python scripts/ingest_kb.py path/to/document.pdf --host http://localhost:7071
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import requests

DEFAULT_HOST = "http://localhost:7071"
POLL_INTERVAL_SECONDS = 3
POLL_TIMEOUT_SECONDS = 600


def upload(host: str, pdf: Path) -> dict:
    """POST the PDF to /api/kb/upload and return the 202 body."""
    url = f"{host.rstrip('/')}/api/kb/upload"
    params = {"filename": pdf.name}

    print(f"POST {url}?filename={pdf.name}")
    print(f"  {pdf}  ({pdf.stat().st_size / 1024:.1f} KB)")
    print()

    response = requests.post(
        url,
        params=params,
        data=pdf.read_bytes(),
        headers={"Content-Type": "application/pdf"},
        timeout=120,
    )

    if response.status_code != 202:
        print(f"HTTP {response.status_code}")
        print(response.text[:600])
        raise SystemExit(1)

    body = response.json()
    print(f"HTTP 202 - ingestion started")
    print(f"  instance_id : {body['instance_id']}")
    print(f"  document_id : {body['document_id']}")
    print(f"  blob        : {body['blob_container']}/{body['blob_name']}")
    print()
    print("The PDF is now in Blob Storage. Only that reference went into the")
    print("orchestration - no binary data entered Durable history.")
    print()
    return body


def wait(host: str, instance_id: str) -> dict:
    """Poll /api/kb/status/{id} until the orchestration reaches a terminal state."""
    url = f"{host.rstrip('/')}/api/kb/status/{instance_id}"
    deadline = time.time() + POLL_TIMEOUT_SECONDS
    last = None

    print("Polling", end="", flush=True)
    while time.time() < deadline:
        state = requests.get(url, timeout=30).json()
        runtime = str(state.get("runtime_status", ""))
        custom = state.get("custom_status")

        if custom and custom != last:
            print(f"\n  [{runtime.split('.')[-1]}] {custom}", end="", flush=True)
            last = custom
        else:
            print(".", end="", flush=True)

        if runtime.endswith(("Completed", "Failed", "Terminated")):
            print(f"\n\nFinal runtime status: {runtime.split('.')[-1]}\n")
            return state

        time.sleep(POLL_INTERVAL_SECONDS)

    print("\n\nTimed out waiting for ingestion.")
    return {}


def report(state: dict) -> int:
    output = state.get("output")
    print("=" * 78)
    print("KB INGESTION RESULT")
    print("=" * 78)

    if not isinstance(output, dict):
        print(json.dumps(state, indent=2, default=str)[:1500])
        return 1

    for key in ("status", "document_id", "filename", "index_name",
                "pages", "total_chunks", "indexed_chunks", "failed_chunks",
                "search_test"):
        if key in output:
            print(f"  {key:<16}: {output[key]}")

    if output.get("failed_checks"):
        print(f"  failed_checks   : {output['failed_checks']}")

    if output.get("status") == "ready":
        print()
        print("The knowledge base is queryable. Inspect it in the Azure Portal:")
        print("  Azure AI Search > your service > Search management > Search explorer")
        print()
        print("Then submit a ticket:  POST /api/tickets")
        return 0

    print()
    print("Ingestion did not complete cleanly - see the fields above.")
    return 1


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Upload a PDF to the KB ingestion endpoint and watch it run."
    )
    parser.add_argument("pdf", help="Path to the PDF to ingest")
    parser.add_argument("--host", default=DEFAULT_HOST, help=f"Functions host (default {DEFAULT_HOST})")
    parser.add_argument("--no-wait", action="store_true", help="Return as soon as 202 arrives")
    args = parser.parse_args()

    pdf = Path(args.pdf)
    if not pdf.exists():
        print(f"ERROR: {pdf} not found")
        return 1
    if pdf.suffix.lower() != ".pdf":
        print(f"ERROR: {pdf.name} is not a .pdf")
        return 1

    try:
        requests.get(f"{args.host.rstrip('/')}/api/kb/status/ping", timeout=5)
    except requests.exceptions.ConnectionError:
        print(f"ERROR: cannot reach the Functions host at {args.host}")
        print("Start it first:  cd durable-app && func start")
        return 1
    except requests.exceptions.RequestException:
        pass  # a 404 from the ping is fine - the host answered

    body = upload(args.host, pdf)
    if args.no_wait:
        print(f"Check progress:  GET {args.host}/api/kb/status/{body['instance_id']}")
        return 0

    return report(wait(args.host, body["instance_id"]))


if __name__ == "__main__":
    sys.exit(main())
