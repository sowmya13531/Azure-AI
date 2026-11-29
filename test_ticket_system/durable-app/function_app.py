"""
Durable Functions app: knowledge-base ingestion and IT support ticket workflows.

Two orchestrations:
    kb_orchestrator      PDF in Blob Storage -> Azure AI Search index
    ticket_orchestrator  ticket -> triage -> Azure AI Search retrieval ->
                         investigation -> resolution -> report ->
                         optional human approval

Business logic lives in agents/, tools/ and services/. This module only
sequences it and owns the HTTP surface.
"""

from __future__ import annotations

# The shared packages live at the repo root, but Azure deploys only the folder
# containing host.json. Look for the deploy-time copy first, then the local
# source. scripts/sync_packages.py creates the copies before deployment.
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
for _candidate in (_HERE, _HERE.parent):
    if (_candidate / "agents" / "__init__.py").exists():
        if str(_candidate) not in sys.path:
            sys.path.insert(0, str(_candidate))
        break

import json  # noqa: E402
import logging  # noqa: E402
import uuid  # noqa: E402
from datetime import timedelta  # noqa: E402
from typing import Any, Dict, List, Optional  # noqa: E402

import azure.durable_functions as df  # noqa: E402
import azure.functions as func  # noqa: E402

from agents import investigation_agent, resolution_agent, triage_agent  # noqa: E402
from output import response_builder  # noqa: E402
from services import blob_storage, config  # noqa: E402
from tools import kb_ingestion, knowledge_search  # noqa: E402

app = df.DFApp(http_auth_level=func.AuthLevel.ANONYMOUS)

# Read at module scope, never inside an orchestrator: an environment change
# between replays would make the orchestration non-deterministic.
APPROVAL_TIMEOUT_MINUTES = config.APPROVAL_TIMEOUT_MINUTES
EMBED_BATCH_SIZE = config.EMBED_BATCH_SIZE

MAX_PDF_BYTES = 20 * 1024 * 1024


# ---------------------------------------------------------------------------
# Retry policies
#
# Contract: raising marks an activity failed and triggers the policy
# (transient errors). Returning a structured error marks it successful, so
# permanent failures are recorded once instead of retried pointlessly.
# ---------------------------------------------------------------------------
def _model_retry() -> df.RetryOptions:
    """Azure OpenAI: throttling and timeouts."""
    options = df.RetryOptions(first_retry_interval_in_milliseconds=2000, max_number_of_attempts=3)
    options.backoff_coefficient = 2.0
    return options


def _tool_retry() -> df.RetryOptions:
    """Azure AI Search and Blob Storage: network errors and 5xx."""
    options = df.RetryOptions(first_retry_interval_in_milliseconds=3000, max_number_of_attempts=3)
    options.backoff_coefficient = 2.0
    return options


# ---------------------------------------------------------------------------
# HTTP: tickets
# ---------------------------------------------------------------------------


@app.route(route="tickets", methods=["POST"])
@app.durable_client_input(client_name="client")
async def start_ticket(req: func.HttpRequest, client: df.DurableOrchestrationClient) -> func.HttpResponse:
    """
    POST /api/tickets - start a ticket orchestration.

    Body: {"title": str, "description": str, "requester": str}
       or: {"text": str, "ticket_id": str, "requester": str}

    title and description are folded into a single 'text' field, which is what
    the triage agent reads.
    """
    try:
        payload = req.get_json()
    except ValueError:
        return _json_error("Body must be valid JSON.", 400)

    if not isinstance(payload, dict):
        return _json_error("Body must be a JSON object.", 400)

    text = _ticket_text(payload)
    if not text:
        return _json_error(
            "Body must contain 'text', or 'title' and/or 'description'.", 400
        )
    payload["text"] = text

    payload.setdefault("ticket_id", "TICKET-UNKNOWN")
    # Passed as orchestration input so the orchestrator never reads config.
    payload["approval_timeout_minutes"] = APPROVAL_TIMEOUT_MINUTES

    instance_id = await client.start_new("ticket_orchestrator", client_input=payload)

    logging.info(
        "[starter] ticket orchestration started instance_id=%s ticket_id=%s",
        instance_id,
        payload["ticket_id"],
    )
    return client.create_check_status_response(req, instance_id)


@app.route(route="approve/{instance_id}", methods=["POST"])
@app.durable_client_input(client_name="client")
async def approve(req: func.HttpRequest, client: df.DurableOrchestrationClient) -> func.HttpResponse:
    """
    POST /api/approve/{instance_id} - resolve a pending human approval.

    Body: {"approved": bool, "approver": str, "note": str}

    Fails closed: malformed JSON, a missing "approved" field, or a non-boolean
    value returns 400 and raises no event. Approval is never inferred.
    """
    instance_id = req.route_params.get("instance_id")

    try:
        decision = req.get_json()
    except ValueError:
        return _json_error(
            "Body must be valid JSON containing an explicit boolean 'approved' field. "
            "Approval is never assumed.",
            400,
        )

    if not isinstance(decision, dict):
        return _json_error("Body must be a JSON object.", 400)
    if "approved" not in decision:
        return _json_error(
            "Body must contain an explicit 'approved' field (true or false). "
            "Approval is never assumed.",
            400,
        )
    if not isinstance(decision["approved"], bool):
        return _json_error(
            f"'approved' must be a boolean, got {type(decision['approved']).__name__}.", 400
        )

    status = await client.get_status(instance_id)
    if status is None or status.runtime_status is None:
        return _json_error(f"No orchestration found with id {instance_id}", 404)

    # Forward only known fields so the event cannot carry unvetted data.
    clean_decision = {
        "approved": decision["approved"],
        "approver": str(decision.get("approver", "unknown")),
        "note": str(decision.get("note", "")),
    }

    await client.raise_event(instance_id, "ApprovalEvent", clean_decision)

    logging.info("[approve] ApprovalEvent raised instance_id=%s approved=%s",
                 instance_id, clean_decision["approved"])
    return func.HttpResponse(
        json.dumps({"raised": "ApprovalEvent", "instance_id": instance_id, "decision": clean_decision}),
        status_code=202,
        mimetype="application/json",
    )


@app.route(route="status/{instance_id}", methods=["GET"])
@app.durable_client_input(client_name="client")
async def get_ticket_status(req: func.HttpRequest, client: df.DurableOrchestrationClient) -> func.HttpResponse:
    """GET /api/status/{instance_id} - runtime status, custom status and output."""
    return await _status_response(req, client, req.route_params.get("instance_id"))


# ---------------------------------------------------------------------------
# HTTP: knowledge base
# ---------------------------------------------------------------------------


@app.route(route="kb/upload", methods=["POST"])
@app.durable_client_input(client_name="client")
async def kb_upload(req: func.HttpRequest, client: df.DurableOrchestrationClient) -> func.HttpResponse:
    """
    POST /api/kb/upload - upload a PDF and start KB ingestion.

    Accepts multipart/form-data with a "file" part, or a raw PDF body with
    ?filename=... Returns 202 immediately; ingestion runs in the background.

    The PDF goes to Blob Storage and only a small reference enters the
    orchestration, keeping binary data out of Durable history entirely.
    """
    filename, data = _read_upload(req)

    if not data:
        return _json_error(
            "No file content. POST multipart/form-data with a 'file' part, "
            "or the raw PDF bytes with ?filename=<name>.pdf",
            400,
        )
    if not filename.lower().endswith(".pdf"):
        return _json_error(f"Only .pdf files are supported, got {filename!r}.", 400)
    if not data.startswith(b"%PDF"):
        return _json_error("File does not look like a PDF (missing %PDF header).", 400)
    if len(data) > MAX_PDF_BYTES:
        return _json_error(
            f"File is {len(data) // 1024 // 1024} MB; the limit is "
            f"{MAX_PDF_BYTES // 1024 // 1024} MB.",
            413,
        )

    document_id = f"doc-{uuid.uuid4().hex[:12]}"

    try:
        blob_ref = blob_storage.upload_pdf(data, document_id, filename)
    except blob_storage.BlobError as exc:
        logging.error("[kb_upload] blob upload failed: %s", exc)
        return _json_error(f"Could not store the document: {exc}", 502)

    instance_id = await client.start_new("kb_orchestrator", client_input=blob_ref)

    logging.info(
        "[kb_upload] instance_id=%s document_id=%s filename=%s size=%d",
        instance_id,
        document_id,
        filename,
        len(data),
    )
    return func.HttpResponse(
        json.dumps(
            {
                "message": "Knowledge base ingestion started",
                "instance_id": instance_id,
                "document_id": document_id,
                "filename": filename,
                "blob_container": blob_ref["blob_container"],
                "blob_name": blob_ref["blob_name"],
                "status_url": f"/api/kb/status/{instance_id}",
            }
        ),
        status_code=202,
        mimetype="application/json",
    )


@app.route(route="kb/status/{instance_id}", methods=["GET"])
@app.durable_client_input(client_name="client")
async def kb_status(req: func.HttpRequest, client: df.DurableOrchestrationClient) -> func.HttpResponse:
    """GET /api/kb/status/{instance_id} - KB ingestion progress or result."""
    return await _status_response(req, client, req.route_params.get("instance_id"))


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------
def _read_upload(req: func.HttpRequest):
    """
    Pull (filename, bytes) out of the request.

    Supports multipart/form-data and a raw body, because curl and the Azure
    portal test console differ in what they send.
    """
    try:
        files = req.files  # type: ignore[attr-defined]
        if files:
            part = files.get("file") or next(iter(files.values()))
            return (getattr(part, "filename", "") or "upload.pdf", part.read())
    except Exception:  # noqa: BLE001 - not multipart, fall through
        pass

    body = req.get_body() or b""
    name = req.params.get("filename") or "upload.pdf"
    return name, body


async def _status_response(
    req: func.HttpRequest, client: df.DurableOrchestrationClient, instance_id: str
) -> func.HttpResponse:
    status = await client.get_status(instance_id, show_history=False, show_history_output=False)
    if status is None or status.runtime_status is None:
        return _json_error(f"No orchestration found with id {instance_id}", 404)

    return func.HttpResponse(
        json.dumps(
            {
                "instance_id": instance_id,
                "runtime_status": str(status.runtime_status),
                "created_at": str(status.created_time),
                "last_updated": str(status.last_updated_time),
                "custom_status": status.custom_status,
                "output": status.output,
            },
            indent=2,
            default=str,
        ),
        status_code=200,
        mimetype="application/json",
    )


def _ticket_text(payload: Dict[str, Any]) -> str:
    """
    Build the ticket body the triage agent reads.

    Accepts either a single 'text' field or the {title, description} shape, so
    both request styles work without changing the agents.
    """
    if payload.get("text"):
        return str(payload["text"]).strip()

    parts = [str(payload.get(key, "")).strip() for key in ("title", "description")]
    return "\n\n".join(part for part in parts if part).strip()


def _json_error(message: str, status_code: int) -> func.HttpResponse:
    return func.HttpResponse(
        json.dumps({"error": message}), status_code=status_code, mimetype="application/json"
    )


# ---------------------------------------------------------------------------
# Orchestrator: knowledge base ingestion
# ---------------------------------------------------------------------------


@app.orchestration_trigger(context_name="context")
def kb_orchestrator(context: df.DurableOrchestrationContext):
    """
    Ingest one PDF into Azure AI Search.

        extract_pdf -> chunk_document -> generate_embeddings (fan-out)
                    -> store_vectors (fan-out) -> validate_kb

    Input is a blob REFERENCE only:
        {"blob_container", "blob_name", "document_id", "filename"}

    Embedding and storage fan out over batches of EMBED_BATCH_SIZE chunks.
    That bounds each activity payload regardless of document length, and
    embeds batches concurrently.
    """
    blob_ref = context.get_input() or {}
    document_id = blob_ref.get("document_id", "doc-unknown")
    filename = blob_ref.get("filename", "unknown.pdf")

    if not context.is_replaying:
        logging.info(
            "[kb_orchestrator] START instance=%s document_id=%s filename=%s",
            context.instance_id,
            document_id,
            filename,
        )

    tool_retry = _tool_retry()
    model_retry = _model_retry()

    context.set_custom_status("extracting text from PDF")
    extracted = yield context.call_activity_with_retry("extract_pdf", tool_retry, blob_ref)

    if extracted.get("status") == "failed":
        context.set_custom_status("failed: extract_pdf")
        return extracted

    context.set_custom_status("chunking document")
    chunks = yield context.call_activity(
        "chunk_document",
        {
            "document_id": document_id,
            "filename": filename,
            "pages": extracted["pages"],
        },
    )

    if not chunks:
        context.set_custom_status("failed: no chunks produced")
        return {
            "status": "failed",
            "stage": "chunk_document",
            "document_id": document_id,
            "error_type": "EmptyDocument",
            "message": "No usable text chunks were produced from the document.",
        }

    # Deterministic slicing - same batches on every replay.
    batches = [chunks[i : i + EMBED_BATCH_SIZE] for i in range(0, len(chunks), EMBED_BATCH_SIZE)]

    if not context.is_replaying:
        logging.info(
            "[kb_orchestrator] document_id=%s chunks=%d batches=%d",
            document_id,
            len(chunks),
            len(batches),
        )

    context.set_custom_status(f"embedding {len(chunks)} chunks in {len(batches)} batch(es)")
    embedded_batches = yield context.task_all(
        [
            context.call_activity_with_retry(
                "generate_embeddings", model_retry,
                {"document_id": document_id, "batch_index": i, "chunks": batch},
            )
            for i, batch in enumerate(batches)
        ]
    )

    context.set_custom_status("indexing vectors in Azure AI Search")
    store_results = yield context.task_all(
        [
            context.call_activity_with_retry(
                "store_vectors", tool_retry,
                {"document_id": document_id, "chunks": batch},
            )
            for batch in embedded_batches
        ]
    )

    indexed = sum(r.get("indexed_chunks", 0) for r in store_results)
    failed = sum(r.get("failed_chunks", 0) for r in store_results)

    if not context.is_replaying:
        logging.info(
            "[kb_orchestrator] document_id=%s indexed=%d failed=%d", document_id, indexed, failed
        )

    context.set_custom_status("validating knowledge base")
    validation = yield context.call_activity_with_retry(
        "validate_kb", tool_retry,
        {"document_id": document_id, "expected_chunks": len(chunks)},
    )

    context.set_custom_status("completed")
    result = {
        "status": validation.get("status", "failed"),
        "document_id": document_id,
        "filename": filename,
        "index_name": validation.get("index_name"),
        "total_chunks": len(chunks),
        "indexed_chunks": indexed,
        "failed_chunks": failed,
        "pages": extracted.get("pages_with_text"),
        "search_test": validation.get("search_test"),
        "failed_checks": validation.get("failed_checks", []),
    }

    if not context.is_replaying:
        logging.info("[kb_orchestrator] DONE document_id=%s status=%s", document_id, result["status"])

    return result


# ---------------------------------------------------------------------------
# Orchestrator: ticket workflow
# ---------------------------------------------------------------------------


@app.orchestration_trigger(context_name="context")
def ticket_orchestrator(context: df.DurableOrchestrationContext):
    """
    Ticket workflow: validate, triage, retrieve KB evidence from Azure AI
    Search, investigate, resolve, report, and optionally wait for approval.

    Azure AI Search is the only evidence source - there is no diagnostics step.
    """
    ticket = context.get_input() or {}
    ticket_id = ticket.get("ticket_id", "TICKET-UNKNOWN")

    # From orchestration input, not config - keeps replays deterministic.
    approval_timeout = int(ticket.get("approval_timeout_minutes", 60))

    # Logs are guarded by is_replaying so replayed steps do not re-emit them.
    if not context.is_replaying:
        logging.info(
            "[ticket_orchestrator] START instance=%s ticket_id=%s", context.instance_id, ticket_id
        )

    context.set_custom_status("validating")
    validated = yield context.call_activity("validate_ticket", ticket)

    if not validated.get("valid"):
        if not context.is_replaying:
            logging.warning("[ticket_orchestrator] rejected ticket_id=%s reason=%s",
                            ticket_id, validated.get("reason"))
        return {"ticket_id": ticket_id, "status": "rejected", "reason": validated.get("reason")}

    model_retry = _model_retry()
    tool_retry = _tool_retry()

    context.set_custom_status("triage: understanding the ticket")
    triage_result = yield context.call_activity_with_retry("run_triage", model_retry, validated)

    plan = triage_result.get("investigation_plan", {})
    search_kb = bool(plan.get("search_kb", True))

    if not context.is_replaying:
        logging.info(
            "[ticket_orchestrator] ticket_id=%s triage=%s/%s %s plan(search_kb=%s)",
            ticket_id,
            triage_result.get("category"),
            triage_result.get("subcategory"),
            triage_result.get("priority"),
            search_kb,
        )

    # Azure AI Search is the only evidence source. The branch is driven by
    # triage_result, which is recorded in history, so every replay takes the
    # same path.
    context.set_custom_status("retrieving knowledge base evidence")

    kb_evidence: Optional[Any] = None
    if search_kb:
        kb_evidence = yield context.call_activity_with_retry(
            "search_knowledge_base", tool_retry,
            {"ticket": validated, "triage": triage_result},
        )

    if not context.is_replaying:
        logging.info(
            "[ticket_orchestrator] ticket_id=%s kb evidence: %s",
            ticket_id,
            _describe_evidence(kb_evidence),
        )

    context.set_custom_status("investigating: correlating evidence")
    investigation_result = yield context.call_activity_with_retry(
        "run_investigation", model_retry,
        {
            "ticket": validated,
            "triage": triage_result,
            "kb_evidence": kb_evidence,
        },
    )

    if not context.is_replaying:
        logging.info(
            "[ticket_orchestrator] ticket_id=%s root_cause=%r confidence=%s",
            ticket_id,
            investigation_result.get("root_cause"),
            investigation_result.get("confidence"),
        )

    context.set_custom_status("deciding resolution")
    resolution_result = yield context.call_activity_with_retry(
        "run_resolution", model_retry,
        {"ticket": validated, "triage": triage_result, "investigation": investigation_result},
    )

    # No retry: local formatting only, nothing transient to recover from.
    context.set_custom_status("building report")
    report = yield context.call_activity(
        "build_report",
        {
            "ticket": validated,
            "triage": triage_result,
            "investigation": investigation_result,
            "resolution": resolution_result,
            "kb_evidence": kb_evidence,
        },
    )

    if resolution_result.get("requires_human_approval"):
        context.set_custom_status("AWAITING HUMAN APPROVAL")
        if not context.is_replaying:
            logging.info(
                "[ticket_orchestrator] ticket_id=%s awaiting approval - "
                'POST /api/approve/%s with {"approved": true}',
                ticket_id,
                context.instance_id,
            )

        approval_task = context.wait_for_external_event("ApprovalEvent")

        # current_utc_datetime is the replay-safe clock; datetime.now() would
        # yield a different deadline on every replay.
        timeout_task = context.create_timer(
            context.current_utc_datetime + timedelta(minutes=approval_timeout)
        )

        winner = yield context.task_any([approval_task, timeout_task])

        if winner == approval_task:
            timeout_task.cancel()  # unfired timers keep the instance alive
            decision = _parse_approval(approval_task.result)
            if not context.is_replaying:
                logging.info("[ticket_orchestrator] ticket_id=%s decision approved=%s by=%s",
                             ticket_id, decision["approved"], decision["approver"])
        else:
            # Fail closed on timeout: never auto-execute an unreviewed action.
            decision = {
                "approved": False,
                "approver": "system",
                "note": "No human responded before the deadline. Auto-escalated.",
                "timed_out": True,
            }
            if not context.is_replaying:
                logging.warning("[ticket_orchestrator] ticket_id=%s approval timed out", ticket_id)

        report = yield context.call_activity(
            "apply_human_decision", {"report": report, "decision": decision}
        )

    context.set_custom_status("completed")
    if not context.is_replaying:
        logging.info("[ticket_orchestrator] DONE ticket_id=%s status=%s",
                     ticket_id, report.get("status"))

    return report


def _parse_approval(raw: Any) -> Dict[str, Any]:
    """
    Normalise an ApprovalEvent payload into a decision dict.

    The durable runtime delivers external-event payloads as a JSON string, not
    as the dict that was raised, so it must be decoded before inspection.

    Fails closed: anything that is not an explicit boolean true - a string, a
    missing field, undecodable JSON - is treated as a rejection.

    Pure function, no I/O: safe to call from the orchestrator.
    """
    if isinstance(raw, (str, bytes)):
        try:
            raw = json.loads(raw)
        except (ValueError, TypeError):
            return {
                "approved": False,
                "approver": "unknown",
                "note": "Unreadable approval event - treated as rejection.",
                "timed_out": False,
            }

    if not isinstance(raw, dict):
        return {
            "approved": False,
            "approver": "unknown",
            "note": "Malformed approval event - treated as rejection.",
            "timed_out": False,
        }

    return {
        "approved": raw.get("approved") is True,
        "approver": str(raw.get("approver", "unknown")),
        "note": str(raw.get("note", "")),
        "timed_out": False,
    }


def _describe_evidence(value: Any) -> str:
    """Summarise a tool result for logging. Pure function, replay-safe."""
    if value is None:
        return "not run"
    if isinstance(value, dict) and value.get("error"):
        return "FAILED"
    if isinstance(value, list):
        return f"{len(value)} chunk(s)"
    return "ok"


# ---------------------------------------------------------------------------
# Activities: knowledge base ingestion
# ---------------------------------------------------------------------------


@app.activity_trigger(input_name="blobref")
def extract_pdf(blobref: Dict[str, Any]) -> Dict[str, Any]:
    """
    Download the PDF from Blob Storage and extract text per page.

    An unreadable or scanned PDF is a permanent failure: it is returned as a
    structured error rather than raised, so Durable does not retry something
    that cannot succeed. Blob network errors DO raise, so they are retried.
    """
    try:
        return kb_ingestion.extract_pdf_pages(
            container=blobref["blob_container"],
            blob_name=blobref["blob_name"],
            document_id=blobref["document_id"],
            filename=blobref["filename"],
        )
    except kb_ingestion.InvalidDocumentError as exc:
        logging.error("[extract_pdf] permanent failure: %s", exc)
        return {
            "status": "failed",
            "stage": "extract_pdf",
            "error_type": "InvalidDocument",
            "message": str(exc),
            "document_id": blobref.get("document_id"),
        }
    except blob_storage.BlobPermanentError as exc:
        logging.error("[extract_pdf] blob permanent failure: %s", exc)
        return {
            "status": "failed",
            "stage": "extract_pdf",
            "error_type": "BlobPermanentError",
            "message": str(exc),
            "document_id": blobref.get("document_id"),
        }


@app.activity_trigger(input_name="payload")
def chunk_document(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Split extracted pages into chunks, preserving source and page number."""
    return kb_ingestion.chunk_pages(
        document_id=payload["document_id"],
        filename=payload["filename"],
        pages=payload["pages"],
    )


@app.activity_trigger(input_name="payload")
def generate_embeddings(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Embed one batch of chunks with text-embedding-3-small.

    Transient model errors raise so the retry policy fires. Dimension
    mismatches raise ModelPermanentError, which fails the orchestration fast
    rather than writing unusable vectors to the index.
    """
    logging.info(
        "[generate_embeddings] document_id=%s batch=%s chunks=%d",
        payload.get("document_id"),
        payload.get("batch_index"),
        len(payload.get("chunks", [])),
    )
    return kb_ingestion.embed_chunks(payload["chunks"])


@app.activity_trigger(input_name="payload")
def store_vectors(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Ensure the index exists, then upload one batch of embedded chunks."""
    return kb_ingestion.store_chunks(payload["document_id"], payload["chunks"])


@app.activity_trigger(input_name="payload")
def validate_kb(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Deterministic post-ingestion checks. No LLM reasoning involved."""
    return kb_ingestion.validate_ingestion(
        document_id=payload["document_id"],
        expected_chunks=int(payload["expected_chunks"]),
    )


# ---------------------------------------------------------------------------
# Activities: ticket workflow
# ---------------------------------------------------------------------------


@app.activity_trigger(input_name="ticket")
def validate_ticket(ticket: Dict[str, Any]) -> Dict[str, Any]:
    """Normalise and validate the incoming ticket. No AI, no network."""
    return triage_agent.validate_ticket(ticket)


@app.activity_trigger(input_name="ticket")
def run_triage(ticket: Dict[str, Any]) -> Dict[str, Any]:
    """Classify the ticket and produce the investigation plan."""
    return triage_agent.triage(ticket)


@app.activity_trigger(input_name="payload")
def run_investigation(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Correlate the gathered evidence and determine the root cause."""
    return investigation_agent.reason(
        ticket=payload["ticket"],
        triage_result=payload["triage"],
        kb_evidence=payload.get("kb_evidence"),
    )


@app.activity_trigger(input_name="payload")
def run_resolution(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Decide the resolution steps and the approval/escalation flags."""
    return resolution_agent.resolve(
        ticket=payload["ticket"],
        triage_result=payload["triage"],
        investigation_result=payload["investigation"],
    )


@app.activity_trigger(input_name="payload")
def search_knowledge_base(payload: Dict[str, Any]):
    """Query Azure AI Search. Returns KB chunks, or a ToolError dict."""
    query = investigation_agent.build_search_query(payload["ticket"], payload["triage"])
    return knowledge_search.search_knowledge(query)


@app.activity_trigger(input_name="payload")
def build_report(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Assemble the final report. Deterministic, no model call."""
    return response_builder.build_response(
        ticket=payload["ticket"],
        triage_result=payload["triage"],
        investigation_result=payload["investigation"],
        resolution_result=payload["resolution"],
        kb_evidence=payload.get("kb_evidence"),
    )


@app.activity_trigger(input_name="payload")
def apply_human_decision(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Apply the human decision to the report and re-derive its status."""
    return response_builder.apply_human_decision(payload["report"], payload.get("decision"))
