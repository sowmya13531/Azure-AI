"""
tests/test_offline.py
=====================
Everything that can be verified WITHOUT calling Azure or spending a token.

Covers:
    - every module compiles and imports
    - no ChromaDB references survive anywhere
    - the Azure AI Search index schema is correct (offline, no service call)
    - Pydantic schemas repair malformed LLM output
    - the resolution guardrails fire
    - the response builder derives the right status
    - human-in-the-loop FAILS CLOSED
    - Durable activity wiring: every called activity exists
    - the orchestrator contains no non-deterministic calls

Run:
    python tests/test_offline.py          plain, no pytest needed
    pytest tests/test_offline.py -v       if you prefer pytest
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FAILURES: list[str] = []
PASSES: list[str] = []


def check(condition: bool, label: str, detail: str = "") -> None:
    if condition:
        PASSES.append(label)
        print(f"  PASS  {label}")
    else:
        FAILURES.append(f"{label}{' - ' + detail if detail else ''}")
        print(f"  FAIL  {label}{' - ' + detail if detail else ''}")


# ---------------------------------------------------------------------------
def test_imports() -> None:
    print("\n[1] imports")
    import agents  # noqa: F401
    import output  # noqa: F401
    import prompts  # noqa: F401
    import schemas  # noqa: F401
    import services  # noqa: F401
    import tools  # noqa: F401
    from agents import investigation_agent, resolution_agent, triage_agent  # noqa: F401
    from services import azure_openai, azure_search, blob_storage, config  # noqa: F401
    from tools import kb_ingestion, knowledge_search  # noqa: F401

    check(True, "all packages import")
    check(len(agents.__all__) == 5, "agents exports the expected surface")


def test_no_azure_search() -> None:
    print("\n[2] no ChromaDB references remain")
    banned = [
        "chromadb",
        "CHROMA_PERSIST_DIRECTORY",
        "CHROMA_COLLECTION",
        "PersistentClient",
        "vector_store",
        "kb_agent",
        "diagnostics_agent",
        "response_agent",
    ]
    skip_dirs = {".venv", "__pycache__", ".git", "data", "node_modules", "tests"}
    hits: list[str] = []

    for path in ROOT.rglob("*"):
        if not path.is_file() or path.suffix not in (".py", ".md", ".txt", ".json", ".example"):
            continue
        if any(part in skip_dirs for part in path.parts):
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for term in banned:
            # response_builder legitimately contains "response_"
            if term == "response_agent" and "response_builder" in text:
                if not re.search(r"\bresponse_agent\b", text):
                    continue
            if term in text:
                hits.append(f"{path.relative_to(ROOT)}: {term}")

    check(not hits, "no banned references", "; ".join(hits[:6]))


def test_search_index_schema() -> None:
    """The index definition is built offline - no Azure call, no cost."""
    print("\n[3] Azure AI Search index schema (offline)")
    from services import azure_search, config

    index = azure_search.build_index_definition()
    fields = {f.name: f for f in index.fields}

    check(index.name == config.AZURE_SEARCH_INDEX,
          f"index name is {config.AZURE_SEARCH_INDEX}", index.name)

    for name in ("id", "document_id", "chunk_id", "title", "content",
                 "source", "page_number", "content_vector"):
        check(name in fields, f"field {name!r} present")

    key = [f for f in index.fields if getattr(f, "key", False)]
    check(len(key) == 1 and key[0].name == "id", "id is the key field")

    vector = fields.get("content_vector")
    check(getattr(vector, "vector_search_dimensions", None) == 1536,
          "content_vector is 1536 dimensions",
          str(getattr(vector, "vector_search_dimensions", None)))
    check(getattr(vector, "hidden", False) or vector.retrievable is False,
          "content_vector is NOT retrievable")

    algo = index.vector_search.algorithms[0]
    check(algo.parameters.metric == "cosine", "cosine similarity configured",
          str(algo.parameters.metric))
    check(type(algo).__name__.startswith("Hnsw"), "HNSW algorithm configured",
          type(algo).__name__)

    profile = index.vector_search.profiles[0]
    check(profile.algorithm_configuration_name == algo.name,
          "vector profile references the HNSW config")

    check(fields["content"].searchable and fields["title"].searchable,
          "content and title are searchable (hybrid search needs this)")
    check(fields["source"].filterable and fields["page_number"].filterable,
          "citation metadata is filterable")


def test_kb_chunking() -> None:
    """Chunking preserves page numbers and source - offline, deterministic."""
    print("\n[3b] KB chunking preserves citation metadata")
    from tools import kb_ingestion

    pages = [
        {"page_number": 1, "text": "Alpha sentence one. " * 40},
        {"page_number": 2, "text": "Beta sentence two. " * 40},
    ]
    chunks = kb_ingestion.chunk_pages("doc-test", "Policies_Guide.pdf", pages)

    check(len(chunks) > 2, f"produced {len(chunks)} chunks")
    check(all(c["source"] == "Policies_Guide.pdf" for c in chunks), "source preserved")
    check(all(c["document_id"] == "doc-test" for c in chunks), "document_id preserved")
    check({c["page_number"] for c in chunks} == {1, 2}, "both page numbers present")
    check(all(c["title"] == "Policies Guide" for c in chunks), "title derived from filename")
    check(len({c["id"] for c in chunks}) == len(chunks), "chunk ids are unique")
    check(all(c["chunk_id"].startswith("chunk_") for c in chunks), "chunk_id format")

    # No chunk may span pages, or its citation would be wrong.
    page1 = [c for c in chunks if c["page_number"] == 1]
    check(all("Beta" not in c["content"] for c in page1), "chunks never span pages")

    again = kb_ingestion.chunk_pages("doc-test", "Policies_Guide.pdf", pages)
    check([c["id"] for c in again] == [c["id"] for c in chunks], "chunking is deterministic")


def test_schemas() -> None:
    print("\n[4] Pydantic schemas repair malformed model output")
    from schemas import InvestigationResult, ResolutionResult, TriageResult, safe_validate

    t = safe_validate(TriageResult, {"priority": "urgent", "symptoms": "just one string"}, "T")
    check(t.priority == "P1", "priority 'urgent' -> P1", t.priority)
    check(t.symptoms == ["just one string"], "string coerced to list")

    t2 = safe_validate(TriageResult, {"priority": "nonsense"}, "T")
    check(t2.priority == "P3", "unknown priority -> P3 default")

    i = safe_validate(InvestigationResult, {"confidence": "87"}, "I")
    check(i.confidence == 0.87, "percentage 87 -> 0.87", str(i.confidence))

    i2 = safe_validate(InvestigationResult, {"confidence": "not a number"}, "I")
    check(i2.confidence == 0.5, "junk confidence -> 0.5")

    r = safe_validate(ResolutionResult, "this is not even a dict", "R")
    check(r.confidence == 0.5 and r.steps == [], "non-dict input -> safe defaults")


def test_guardrails() -> None:
    print("\n[5] resolution guardrails override the model")
    from agents.resolution_agent import _apply_guardrails
    from schemas import ResolutionResult

    # Low confidence must force approval even though the model said no.
    r = ResolutionResult(
        resolution="do x", steps=["a"], confidence=0.95,
        requires_human_approval=False, can_auto_resolve=True,
    )
    _apply_guardrails(r, {"priority": "P3"}, {"confidence": 0.5})
    check(r.confidence == 0.5, "confidence capped to investigation's", str(r.confidence))
    check(r.requires_human_approval, "low confidence forces approval")
    check(not r.can_auto_resolve, "approval disables auto-resolve")

    # P1 always gets human eyes.
    r2 = ResolutionResult(
        resolution="do x", steps=["a"], confidence=0.99,
        requires_human_approval=False, can_auto_resolve=True,
    )
    _apply_guardrails(r2, {"priority": "P1"}, {"confidence": 0.99})
    check(r2.requires_human_approval, "P1 forces approval")
    check(
        any("P1" in reason for reason in r2.approval_forced_because),
        "reason recorded in approval_forced_because",
    )

    # Contradictions force approval.
    r3 = ResolutionResult(resolution="x", steps=["a"], confidence=0.99)
    _apply_guardrails(r3, {"priority": "P3"}, {"confidence": 0.99, "contradictions": ["kb vs diag"]})
    check(r3.requires_human_approval, "contradictions force approval")

    # Investigation escalation is honoured.
    r4 = ResolutionResult(resolution="x", steps=["a"], confidence=0.9)
    _apply_guardrails(r4, {"priority": "P3"}, {"confidence": 0.9, "requires_escalation": True})
    check(r4.requires_escalation and r4.escalation_reason, "investigation escalation honoured")

    # No steps -> forced review.
    r5 = ResolutionResult(resolution="x", steps=[], confidence=0.9)
    _apply_guardrails(r5, {"priority": "P3"}, {"confidence": 0.9})
    check(r5.steps and r5.requires_human_approval, "empty steps force review")


def test_evidence_guardrails() -> None:
    print("\n[6] investigation caps confidence without evidence")
    from agents.investigation_agent import _apply_evidence_guardrails
    from schemas import InvestigationResult

    r = InvestigationResult(finding="x", confidence=0.95)
    _apply_evidence_guardrails(r, None, None, None, None)
    check(r.confidence == 0.4, "no evidence -> confidence capped at 0.4", str(r.confidence))
    check(r.requires_more_investigation, "no evidence -> requires more investigation")

    kb = [{"document_name": "kb.pdf", "content": "x", "chunk_index": 0}]
    r2 = InvestigationResult(finding="x", confidence=0.95)
    _apply_evidence_guardrails(r2, kb, None, {"vpn": False}, None)
    check(r2.confidence == 0.95, "with evidence -> confidence kept")
    check(r2.evidence_sources["kb_chunks"] == 1, "provenance recorded")

    # A tool error must be recorded as missing information.
    r3 = InvestigationResult(finding="x", confidence=0.9)
    _apply_evidence_guardrails(
        r3, None, {"error": True, "message": "KB not ingested"}, None, None
    )
    check(
        any("Knowledge base lookup failed" in m for m in r3.missing_information),
        "KB failure recorded as missing information",
    )
    check(r3.evidence_sources["kb_failed"], "kb_failed flag set")


def test_response_builder() -> None:
    print("\n[7] response builder status derivation + FAIL CLOSED")
    from output import response_builder

    ticket = {"ticket_id": "T-1", "text": "vpn broken"}
    triage = {"category": "VPN", "subcategory": "Connection", "priority": "P3", "summary": "s"}
    inv = {"confidence": 0.9, "requires_more_investigation": False, "finding": "f"}

    res_ok = {"requires_escalation": False, "requires_human_approval": False,
              "can_auto_resolve": False, "confidence": 0.9, "steps": ["a"], "resolution": "r"}
    rep = response_builder.build_response(ticket, triage, inv, res_ok, [], None)
    check(rep["status"] == "resolution_proposed", "normal -> resolution_proposed", rep["status"])

    res_appr = dict(res_ok, requires_human_approval=True)
    rep2 = response_builder.build_response(ticket, triage, inv, res_appr, [], None)
    check(rep2["status"] == "awaiting_approval", "approval -> awaiting_approval")

    res_esc = dict(res_ok, requires_escalation=True, escalation_reason="outage")
    rep3 = response_builder.build_response(ticket, triage, inv, res_esc, [], None)
    check(rep3["status"] == "escalated", "escalation -> escalated")

    # --- FAIL CLOSED: only an explicit boolean True approves ---
    for bad in ({"approved": "yes"}, {"approved": 1}, {}, {"approved": None},
                {"approver": "x"}, {"approved": "true"}):
        out = response_builder.apply_human_decision(dict(rep2), bad)
        if out["status"] != "escalated":
            check(False, f"fail-closed for {bad!r}", f"got {out['status']}")
            break
    else:
        check(True, "non-boolean/absent approval treated as rejection (fails closed)")

    good = response_builder.apply_human_decision(dict(rep2), {"approved": True, "approver": "v"})
    check(good["status"] == "resolution_proposed", "explicit True approves")

    timeout = response_builder.apply_human_decision(
        dict(rep2), {"approved": False, "timed_out": True}
    )
    check(timeout["status"] == "escalated", "timeout -> escalated")

    # Tool errors must surface at the top level.
    rep4 = response_builder.build_response(
        ticket, triage, inv, res_ok,
        {"error": True, "message": "KB empty"}, {"error": True, "message": "diag down"},
    )
    check(len(rep4["evidence_unavailable"]) == 2, "tool failures surfaced in evidence_unavailable")


def test_activity_wiring() -> None:
    print("\n[8] Durable activity wiring")
    source = (ROOT / "durable-app" / "function_app.py").read_text(encoding="utf-8")
    tree = ast.parse(source)

    called, defined = set(), set()
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr in ("call_activity", "call_activity_with_retry")):
            if node.args and isinstance(node.args[0], ast.Constant):
                called.add(node.args[0].value)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            for d in node.decorator_list:
                if (isinstance(d, ast.Call) and isinstance(d.func, ast.Attribute)
                        and d.func.attr == "activity_trigger"):
                    defined.add(node.name)

    check(not (called - defined), "every called activity is defined", str(called - defined))
    check(not (defined - called), "no orphan activities", str(defined - called))
    check(len(defined) == 12, f"12 activities registered (found {len(defined)})")


def test_orchestrator_determinism() -> None:
    print("\n[9] orchestrator determinism")
    source = (ROOT / "durable-app" / "function_app.py").read_text(encoding="utf-8")
    tree = ast.parse(source)

    orchestrators = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and any(
            isinstance(d, ast.Call) and isinstance(d.func, ast.Attribute)
            and d.func.attr == "orchestration_trigger"
            for d in node.decorator_list
        )
    ]
    check(len(orchestrators) == 2, f"2 orchestrators found ({[o.name for o in orchestrators]})")

    banned_calls = {"now", "utcnow", "time", "uuid4", "getenv", "get", "post", "open", "random"}
    problems: list[str] = []
    for orch in orchestrators:
        for node in ast.walk(orch):
            if isinstance(node, ast.Call):
                name = None
                if isinstance(node.func, ast.Attribute):
                    name = node.func.attr
                elif isinstance(node.func, ast.Name):
                    name = node.func.id
                if name in banned_calls:
                    # context.get_input() and dict.get() are fine
                    if name == "get" and isinstance(node.func, ast.Attribute):
                        continue
                    problems.append(f"{orch.name}: {name}() at line {node.lineno}")

    check(not problems, "no non-deterministic calls in orchestrator", "; ".join(problems))
    # Strip comments before checking - the orchestrator legitimately MENTIONS
    # os.getenv in a comment explaining why it must not call it.
    for orch in orchestrators:
        segment = ast.get_source_segment(source, orch) or ""
        code_only = " ".join(line.split("#")[0] for line in segment.splitlines())
        check("getenv" not in code_only,
              f"{orch.name} does not read the environment")


def test_approval_event_parsing() -> None:
    """Regression: the durable runtime delivers external events as JSON STRINGS.

    A valid approval was previously treated as malformed and silently rejected.
    Fails closed for everything except an explicit boolean true.
    """
    print("\n[10] approval event parsing (fail-closed)")
    import importlib.util
    import json as _json

    spec = importlib.util.spec_from_file_location(
        "fa", ROOT / "durable-app" / "function_app.py")
    fa = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fa)

    cases = [
        ("JSON string, approved true", _json.dumps({"approved": True, "approver": "v"}), True),
        ("dict, approved true",        {"approved": True},                                True),
        ("JSON string, approved false", _json.dumps({"approved": False}),                 False),
        ('JSON string, approved "yes"', _json.dumps({"approved": "yes"}),               False),
        ("JSON string, approved 1",    _json.dumps({"approved": 1}),                      False),
        ("undecodable string",         "garbage{{",                                       False),
        ("None",                       None,                                              False),
        ("list",                       ["approved"],                                      False),
        ("empty dict",                 {},                                                False),
    ]
    for label, raw, expected in cases:
        got = fa._parse_approval(raw)["approved"]
        check(got == expected, f"{label} -> approved={expected}", f"got {got}")

    parsed = fa._parse_approval(_json.dumps(
        {"approved": True, "approver": "vishwas", "note": "ok"}))
    check(parsed["approver"] == "vishwas" and parsed["note"] == "ok",
          "approver and note preserved from JSON string")


def test_kb_evidence_field_contract() -> None:
    """
    Regression: the Azure AI Search migration renamed KB evidence fields.

    knowledge_search returns source/page_number/chunk_id. Consumers that still
    read document_name/chunk_index get None (silent) or KeyError (crash).
    """
    print("\n[11] KB evidence field contract")
    stale = ("document_name", "chunk_index")
    consumers = [
        "prompts/investigation.py",
        "agents/investigation_agent.py",
        "output/response_builder.py",
        "scripts/test_agents.py",
        "scripts/run_ticket.py",
        "schemas/results.py",
    ]
    hits = []
    for rel in consumers:
        text = (ROOT / rel).read_text(encoding="utf-8")
        for i, line in enumerate(text.splitlines(), 1):
            for field in stale:
                if field in line:
                    hits.append(f"{rel}:{i} ({field})")
    check(not hits, "no consumer reads renamed KB fields", "; ".join(hits[:5]))

    from services import azure_search
    produced = set(azure_search._SELECT) | {"source_type", "score"}
    for required in ("source", "page_number", "chunk_id", "document_id", "title", "content"):
        check(required in produced, f"search returns {required!r} for citations")


def main() -> int:
    print("=" * 74)
    print("OFFLINE TEST SUITE  (no Azure calls, no cost)")
    print("=" * 74)

    for fn in (
        test_imports, test_no_azure_search, test_search_index_schema, test_kb_chunking, test_schemas,
        test_guardrails, test_evidence_guardrails, test_response_builder,
        test_activity_wiring, test_orchestrator_determinism, test_approval_event_parsing,
        test_kb_evidence_field_contract,
    ):
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            FAILURES.append(f"{fn.__name__} raised {type(exc).__name__}: {exc}")
            print(f"  ERROR {fn.__name__}: {type(exc).__name__}: {exc}")

    print()
    print("=" * 74)
    print(f"{len(PASSES)} passed, {len(FAILURES)} failed")
    print("=" * 74)
    for failure in FAILURES:
        print(f"  FAILED: {failure}")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
