"""
check_setup.py
==============
The health check to run before every phase. Answers "is my environment ready?"
instead of letting you find out halfway through a workflow run.

Checks, in order:
    1. Python version         (Azure Functions supports 3.10 - 3.13)
    2. Packages importable
    3. Architecture intact    (agents / tools / services / prompts / output)
    4. Configuration present  (keys masked)
    5. KB documents in kb/
    6. Azure AI Search index (exists? ingested?)
    8. ticket-api             (:8001)
    9. DTS emulator + Azurite (:8080 :8082 :10000)
   10. Function app           (:7071)
   11. Deployment copies      (only matters for Phase 12)

Makes no Azure calls except a cheap document count. Nothing here costs money.

Run:
    python scripts/check_setup.py
"""

from __future__ import annotations

import socket
import sys
from pathlib import Path

import _bootstrap  # noqa: F401  - puts the repo root on sys.path

ROOT = Path(__file__).resolve().parent.parent

OK = "  [ OK ]"
WARN = "  [WARN]"
FAIL = "  [FAIL]"


def port_open(host: str, port: int, timeout: float = 1.0) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def check_python() -> bool:
    v = sys.version_info
    label = f"{v.major}.{v.minor}.{v.micro}"
    print("1. Python version")
    if (3, 10) <= (v.major, v.minor) <= (3, 13):
        print(f"{OK} {label} - supported by Azure Functions v4")
        return True
    print(f"{FAIL} {label} - Azure Functions supports 3.10 to 3.13 only.")
    print("       The Functions host will refuse to start. Use a venv on 3.12.")
    return False


def check_packages() -> bool:
    print("\n2. Packages")
    required = {
        "openai": "chat + embeddings",
        "azure.search.documents": "Azure AI Search",
        "azure.storage.blob": "Blob Storage",
        "pydantic": "structured agent outputs",
        "requests": "HTTP calls",
        "dotenv": "loads .env",
        "pypdf": "PDF extraction (ingestion only)",
    }
    all_ok = True
    for module, purpose in required.items():
        try:
            __import__(module)
            print(f"{OK} {module:<26} {purpose}")
        except ImportError:
            print(f"{FAIL} {module:<26} {purpose}  - pip install -r scripts/requirements.txt")
            all_ok = False
    return all_ok


def check_architecture() -> bool:
    """The layering should be visible on disk, and importable."""
    print("\n3. Architecture")
    expected = {
        "agents": ("triage_agent", "investigation_agent", "resolution_agent"),
        "tools": ("knowledge_search", "kb_ingestion"),
        "services": ("config", "azure_openai", "azure_search", "blob_storage"),
        "prompts": ("triage", "investigation", "resolution"),
        "output": ("response_builder",),
        "schemas": ("results",),
    }
    all_ok = True
    for package, modules in expected.items():
        missing = [m for m in modules if not (ROOT / package / f"{m}.py").exists()]
        if missing:
            print(f"{FAIL} {package:<10} missing: {', '.join(missing)}")
            all_ok = False
        else:
            print(f"{OK} {package:<10} {', '.join(modules)}")

    try:
        import agents  # noqa: F401
        import output  # noqa: F401
        import schemas  # noqa: F401
        import tools  # noqa: F401

        print(f"{OK} {'imports':<10} all packages import cleanly")
    except Exception as exc:  # noqa: BLE001
        print(f"{FAIL} {'imports':<10} {type(exc).__name__}: {exc}")
        all_ok = False

    return all_ok


def check_config() -> bool:
    print("\n4. Configuration")
    try:
        from services import config
    except ImportError as exc:
        print(f"{FAIL} cannot import services.config: {exc}")
        return False

    all_ok = True
    for key, value in config.describe().items():
        marker = FAIL if value == "(MISSING)" else OK
        if marker == FAIL:
            all_ok = False
        print(f"{marker} {key:<22} {value}")

    if not all_ok:
        print("       Copy .env.example to .env and fill in the missing values.")
    return all_ok


def check_kb_documents() -> bool:
    print("\n5. KB source documents")
    pdfs = sorted((ROOT / "kb").glob("*.pdf"))
    if pdfs:
        for pdf in pdfs:
            print(f"{OK} kb/{pdf.name}  ({pdf.stat().st_size / 1024:.1f} KB)")
        return True
    print(f"{WARN} no PDFs in kb/ - see kb/README.md")
    return False


def check_search_index() -> bool:
    print("\n6. Azure AI Search index")
    try:
        from tools.knowledge_search import is_available

        result = is_available()
    except Exception as exc:  # noqa: BLE001
        print(f"{WARN} could not check: {exc}")
        return False

    if not result.get("available"):
        print(f"{WARN} Azure AI Search not reachable")
        print(f"       {str(result.get('error'))[:160]}")
        return False
    if not result.get("index_exists"):
        print(f"{WARN} index {result.get('index')!r} does not exist yet")
        print("       Ingest a document:  POST /api/kb/upload")
        print("       or dev helper:      python scripts/ingest_kb.py")
        return False
    if not result.get("ingested"):
        print(f"{WARN} index {result['index']!r} exists but holds 0 chunks")
        return False

    print(f"{OK} index {result['index']!r} holds {result['chunk_count']} chunk(s)")
    return True


def check_ticket_api() -> bool:
    print("\n8. ticket-api (the front door)")
    if port_open("localhost", 8001):
        print(f"{OK} listening on :8001  -> http://localhost:8001/docs")
        return True
    print(f"{WARN} nothing on :8001")
    print("       cd ticket-api && uvicorn app:app --reload --port 8001")
    return False


def check_durable_infra() -> bool:
    print("\n9. Durable Task Scheduler emulator + Azurite")
    grpc_up = port_open("localhost", 8080)
    dashboard_up = port_open("localhost", 8082)
    azurite_up = port_open("localhost", 10000)

    print(f"{OK if grpc_up else WARN} DTS gRPC on :8080")
    print(f"{OK if dashboard_up else WARN} DTS dashboard on :8082  -> http://localhost:8082")
    print(f"{OK if azurite_up else WARN} Azurite blob on :10000")

    if not (grpc_up and dashboard_up):
        print("       docker run -d --name dtsemulator -p 8080:8080 -p 8082:8082 \\")
        print("           mcr.microsoft.com/dts/dts-emulator:latest")
    if not azurite_up:
        print("       docker run -d --name azurite -p 10000:10000 -p 10001:10001 \\")
        print("           -p 10002:10002 mcr.microsoft.com/azure-storage/azurite")

    return grpc_up and dashboard_up and azurite_up


def check_function_app() -> bool:
    print("\n10. Durable Functions app")
    if port_open("localhost", 7071):
        print(f"{OK} listening on :7071")
        return True
    print(f"{WARN} nothing on :7071")
    print("       cd durable-app && func start")
    return False


def check_deployment_copies() -> None:
    print("\n11. Deployment copies (only matters for Phase 12)")
    packages = ["agents", "tools", "services", "prompts", "output", "schemas"]
    present = [p for p in packages if (ROOT / "durable-app" / p).exists()]
    if len(present) == len(packages):
        print(f"{OK} all {len(packages)} package copies present in durable-app/")
    elif present:
        print(f"{WARN} partial copies present: {', '.join(present)}")
        print("       python scripts/sync_packages.py")
    else:
        print(f"{WARN} not copied - fine for local dev")
        print("       Before deploying:  python scripts/sync_packages.py")


def main() -> int:
    print("=" * 78)
    print("ENVIRONMENT CHECK")
    print("=" * 78)
    print()

    results = {
        "python": check_python(),
        "packages": check_packages(),
        "architecture": check_architecture(),
        "config": check_config(),
        "kb_documents": check_kb_documents(),
        "vector_db": check_search_index(),
        "ticket_api": check_ticket_api(),
        "durable_infra": check_durable_infra(),
        "function_app": check_function_app(),
    }
    check_deployment_copies()

    print()
    print("=" * 78)
    print("SUMMARY")
    print("=" * 78)
    for name, passed in results.items():
        print(f"  {'PASS' if passed else 'not ready':<12} {name}")
    print()
    print("Not everything needs to pass at every phase:")
    print("  Phase 2-3  python, packages, architecture")
    print("  Phase 4-5  + config, kb_documents, vector_db")
    print("  Phase 6+   + durable_infra, function_app")

    return 0


if __name__ == "__main__":
    sys.exit(main())
