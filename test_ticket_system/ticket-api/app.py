"""
ticket-api
==========

THE HUMAN-FACING REST API. This is the front door of the whole system.

WHERE THIS SITS
---------------
Three services, three jobs, three ports:

    ticket-api      :8001   <- YOU ARE HERE. People and tools talk to this.
    durable-app     :7071   the workflow. This service starts it.
    system-check    :8000   mock diagnostics. The WORKFLOW calls that one.

    person ──POST /tickets──► ticket-api ──starts──► durable-app
                                  ▲                       │
                                  │                       ├─► Azure AI Search (KB)
                                  └──GET /tickets/{id}────┤
                                     reads the result     └─► system-check :8000

Keeping this separate from system-check matters: system-check is a thing the
workflow CALLS, this is the thing that STARTS the workflow. Pointing them in
opposite directions in one service would make the architecture impossible to
follow.

STORAGE IS IN MEMORY, ON PURPose
--------------------------------
Tickets live in a Python dict. Restart the service and they are gone. That is a
deliberate choice for a learning project - a real system would use a database,
but a database would add a container, a schema, migrations and a connection
string without teaching anything about Durable Functions or RAG.

The durable state that actually matters - the workflow history - IS persisted,
by the Durable Task Scheduler. That is the point being taught.

WORKS BEFORE THE WORKFLOW EXISTS
--------------------------------
The durable app does not exist until Phase 6. Until then, POST /tickets still
creates a ticket and simply records that no workflow was started. Nothing here
breaks while you are still building the rest.
"""

from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from enum import Enum
from itertools import count
from typing import Dict, List, Optional

import requests
from fastapi import Body, FastAPI, File, HTTPException, Path, Query, UploadFile, status
from pydantic import BaseModel, Field

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
)
log = logging.getLogger("ticket-api")

# Where the Durable Functions app lives. When it is not running, tickets are
# still created - they just carry workflow.state = "not_started".
DURABLE_APP_URL = os.getenv("DURABLE_APP_URL", "http://localhost:7071")
DURABLE_TIMEOUT_SECONDS = int(os.getenv("DURABLE_TIMEOUT_SECONDS", "10"))


API_DESCRIPTION = """
The front door of the IT Support Ticket Intelligence Agent.

Create a ticket here and an **Azure Durable Functions workflow** starts in the
background. It classifies the ticket with an AI model, retrieves company
documentation using vector search (RAG), calls a diagnostics service, and writes
a grounded recommendation.

### The normal flow

1. **POST /tickets** - submit the problem. Returns `201` immediately with a
   `ticket_id`. The answer is **not** ready yet.
2. **GET /tickets/{ticket_id}** - poll this. Once `workflow.state` is
   `Completed`, the `report` field holds the AI recommendation.
3. **PATCH /tickets/{ticket_id}** - a human updates status, priority or assignee.
4. **POST /tickets/{ticket_id}/comments** - add a reply. Set `approve` to
   resume a workflow that is waiting for human sign-off.

### Why POST does not return the answer

The workflow takes a few seconds and involves three external services. Holding
the HTTP connection open for that is exactly what Durable Functions exists to
avoid, so you get a ticket id and poll for the result. This is the standard
async request-reply pattern.

### Before the workflow exists

Until Phase 6 there is no durable app running. Tickets are still created and
stored; `workflow.state` will read `not_started`. Everything on this page works
either way.
"""

app = FastAPI(
    title="ticket-api",
    version="1.0.0",
    summary="IT support tickets, answered by an AI agent workflow",
    description=API_DESCRIPTION,
    openapi_tags=[
        {"name": "tickets", "description": "Create, read, update and close support tickets."},
        {"name": "comments", "description": "The conversation on a ticket."},
        {
            "name": "knowledge-base",
            "description": "Upload and monitor knowledge-base documents.",
        },
        {"name": "service", "description": "Service metadata and liveness."},
    ],
)


# ===========================================================================
# ENUMS - these render as dropdowns in the Swagger UI
# ===========================================================================
class TicketStatus(str, Enum):
    """Where a ticket is in its lifecycle."""

    new = "new"
    in_progress = "in_progress"
    waiting_on_user = "waiting_on_user"
    resolved = "resolved"
    closed = "closed"


class Priority(str, Enum):
    """How urgent the ticket is."""

    low = "low"
    medium = "medium"
    high = "high"
    critical = "critical"


class Scenario(str, Enum):
    """
    TEST HARNESS ONLY. Decides what the mock diagnostics service reports for
    this ticket. A real ticket would not carry this.
    """

    vpn_down = "vpn_down"
    dns_down = "dns_down"
    healthy = "healthy"
    offline = "offline"


class WorkflowState(str, Enum):
    """Status of the Durable Functions orchestration behind a ticket."""

    not_started = "not_started"
    pending = "Pending"
    running = "Running"
    completed = "Completed"
    failed = "Failed"
    terminated = "Terminated"
    unavailable = "unavailable"


# ===========================================================================
# MODELS
# ===========================================================================
class Comment(BaseModel):
    """One message on a ticket."""

    id: int
    author: str
    body: str
    created_at: datetime

    model_config = {
        "json_schema_extra": {
            "example": {
                "id": 1,
                "author": "vishwas",
                "body": "Reconnected the VPN and the portal loads now.",
                "created_at": "2026-09-04T10:15:00Z",
            }
        }
    }


class WorkflowInfo(BaseModel):
    """The Durable Functions orchestration behind this ticket."""

    state: WorkflowState = Field(..., description="Orchestration runtime status")
    instance_id: Optional[str] = Field(None, description="Durable orchestration instance id")
    step: Optional[str] = Field(None, description="What the workflow is doing right now")
    detail: Optional[str] = Field(None, description="Explanation when the workflow could not run")


class TicketCreate(BaseModel):
    """Request body for POST /tickets."""

    text: str = Field(
        ...,
        min_length=10,
        max_length=4000,
        description="Describe the problem in your own words. This is what the AI agent reads.",
    )
    requester: str = Field("unknown", description="Who raised the ticket")
    priority: Priority = Field(Priority.medium, description="How urgent this is")
    ticket_id: Optional[str] = Field(
        None,
        description="Leave empty and one is generated for you (TICKET-001, TICKET-002, ...)",
    )
    scenario: Scenario = Field(
        Scenario.vpn_down,
        description="TEST ONLY - what the mock diagnostics service should report for this ticket.",
    )
    start_workflow: bool = Field(
        True,
        description="Start the AI workflow. Set false to create the ticket without running it.",
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "text": "My laptop is connected to Wi-Fi but I cannot access the HR portal.",
                "requester": "vishwas",
                "priority": "medium",
                "scenario": "vpn_down",
                "start_workflow": True,
            }
        }
    }


class TicketUpdate(BaseModel):
    """
    Request body for PATCH /tickets/{ticket_id}.

    Every field is optional. Send only what you want to change - anything you
    leave out is untouched. That is what makes this a PATCH and not a PUT.
    """

    status: Optional[TicketStatus] = Field(None, description="Move the ticket through its lifecycle")
    priority: Optional[Priority] = Field(None, description="Re-prioritise")
    assignee: Optional[str] = Field(None, description="Who is working on it")

    model_config = {
        "json_schema_extra": {
            "example": {"status": "in_progress", "assignee": "helpdesk-team", "priority": "high"}
        }
    }


class CommentCreate(BaseModel):
    """Request body for POST /tickets/{ticket_id}/comments."""

    author: str = Field(..., description="Who is writing")
    body: str = Field(..., min_length=1, max_length=4000, description="The message")
    approve: Optional[bool] = Field(
        None,
        description=(
            "Only for workflows waiting on human sign-off. true approves and resumes the "
            "orchestration, false rejects it. Leave empty for an ordinary comment."
        ),
    )

    model_config = {
        "json_schema_extra": {
            "example": {"author": "vishwas", "body": "Confirmed - please proceed.", "approve": True}
        }
    }


class Ticket(BaseModel):
    """A support ticket. This is what every endpoint on this page returns."""

    ticket_id: str
    text: str
    requester: str
    status: TicketStatus
    priority: Priority
    assignee: Optional[str] = None
    scenario: Scenario
    created_at: datetime
    updated_at: datetime
    comments: List[Comment] = []
    workflow: WorkflowInfo
    report: Optional[dict] = Field(
        None,
        description="The AI recommendation. Populated once workflow.state is Completed.",
    )


# ===========================================================================
# STORAGE - in memory, cleared on restart
# ===========================================================================
_tickets: Dict[str, Ticket] = {}
_ticket_counter = count(1)
_comment_counter = count(1)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _next_ticket_id() -> str:
    return f"TICKET-{next(_ticket_counter):03d}"


def _get_or_404(ticket_id: str) -> Ticket:
    """Every endpoint that takes a ticket_id starts here."""
    ticket = _tickets.get(ticket_id)
    if ticket is None:
        raise HTTPException(
            status_code=404,
            detail=f"No ticket with id {ticket_id!r}. Known ids: {sorted(_tickets) or 'none yet'}",
        )
    return ticket


# ===========================================================================
# TALKING TO THE DURABLE FUNCTIONS APP
# ===========================================================================
def _start_workflow(ticket: Ticket) -> WorkflowInfo:
    """
    Call the Durable Functions starter. THIS is service-to-service communication.

        ticket-api  ──POST /api/tickets──►  durable-app

    The durable app answers in milliseconds with an instance id, because it only
    hands the work to the durable backend. Nothing has executed yet at that point.

    If the durable app is not running, we do NOT fail the ticket. The ticket is
    real and worth keeping; the workflow can be started later.
    """
    payload = {
        "ticket_id": ticket.ticket_id,
        "text": ticket.text,
        "scenario": ticket.scenario.value,
    }

    try:
        response = requests.post(
            f"{DURABLE_APP_URL.rstrip('/')}/api/tickets",
            json=payload,
            timeout=DURABLE_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        instance_id = response.json().get("id")
        log.info("[workflow] started instance=%s for %s", instance_id, ticket.ticket_id)
        return WorkflowInfo(state=WorkflowState.pending, instance_id=instance_id)

    except requests.exceptions.ConnectionError:
        log.warning("[workflow] durable app not reachable at %s", DURABLE_APP_URL)
        return WorkflowInfo(
            state=WorkflowState.not_started,
            detail=(
                f"Durable Functions app not reachable at {DURABLE_APP_URL}. "
                f"The ticket was created. Start the app with 'func start' in durable-app/."
            ),
        )
    except requests.exceptions.RequestException as exc:
        log.error("[workflow] failed to start: %s", exc)
        return WorkflowInfo(state=WorkflowState.unavailable, detail=str(exc))


def _refresh_workflow(ticket: Ticket) -> Ticket:
    """
    Ask the durable app how the orchestration is going, and pull in the report
    once it has finished.

    Called on every GET so the ticket you read is always current.
    """
    if not ticket.workflow.instance_id:
        return ticket

    if ticket.workflow.state == WorkflowState.completed and ticket.report is not None:
        return ticket  # already final, nothing to fetch

    try:
        response = requests.get(
            f"{DURABLE_APP_URL.rstrip('/')}/api/status/{ticket.workflow.instance_id}",
            timeout=DURABLE_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        state = response.json()

        runtime_status = str(state.get("runtime_status", "")).split(".")[-1]
        try:
            ticket.workflow.state = WorkflowState(runtime_status)
        except ValueError:
            ticket.workflow.state = WorkflowState.running

        ticket.workflow.step = state.get("custom_status")

        output = state.get("output")
        if ticket.workflow.state == WorkflowState.completed and isinstance(output, dict):
            ticket.report = output
            # Mirror what the agent decided onto the ticket itself.
            if output.get("escalation_required"):
                ticket.status = TicketStatus.waiting_on_user
            ticket.updated_at = _now()

    except requests.exceptions.RequestException as exc:
        log.warning("[workflow] could not refresh %s: %s", ticket.ticket_id, exc)

    return ticket


# ===========================================================================
# ENDPOINTS
# ===========================================================================
@app.post(
    "/tickets",
    response_model=Ticket,
    status_code=status.HTTP_201_CREATED,
    summary="Create a new support ticket",
    tags=["tickets"],
)
def create_ticket(payload: TicketCreate) -> Ticket:
    """
    Submit a problem and start the AI workflow.

    Returns **201 Created** straight away with a `ticket_id`. The AI answer is
    **not** in this response - the workflow has only just been handed off.

    Poll `GET /tickets/{ticket_id}` until `workflow.state` is `Completed`, then
    read the `report` field.
    """
    ticket_id = payload.ticket_id or _next_ticket_id()
    if ticket_id in _tickets:
        raise HTTPException(status_code=409, detail=f"Ticket {ticket_id!r} already exists.")

    now = _now()
    ticket = Ticket(
        ticket_id=ticket_id,
        text=payload.text,
        requester=payload.requester,
        status=TicketStatus.new,
        priority=payload.priority,
        scenario=payload.scenario,
        created_at=now,
        updated_at=now,
        comments=[],
        workflow=WorkflowInfo(state=WorkflowState.not_started),
    )

    if payload.start_workflow:
        ticket.workflow = _start_workflow(ticket)
        if ticket.workflow.instance_id:
            ticket.status = TicketStatus.in_progress

    _tickets[ticket_id] = ticket
    log.info("[ticket] created %s by %s", ticket_id, payload.requester)
    return ticket


@app.get(
    "/tickets",
    response_model=List[Ticket],
    summary="List all tickets",
    tags=["tickets"],
)
def list_tickets(
    ticket_status: Optional[TicketStatus] = Query(
        None, alias="status", description="Only return tickets in this state"
    ),
    priority: Optional[Priority] = Query(None, description="Only return tickets at this priority"),
) -> List[Ticket]:
    """
    Every ticket, newest first. Optionally filtered.

    Remember these live in memory - restarting the service empties the list.
    """
    results = sorted(_tickets.values(), key=lambda t: t.created_at, reverse=True)
    if ticket_status:
        results = [t for t in results if t.status == ticket_status]
    if priority:
        results = [t for t in results if t.priority == priority]
    return [_refresh_workflow(t) for t in results]


@app.get(
    "/tickets/{ticket_id}",
    response_model=Ticket,
    summary="Get ticket details and status",
    tags=["tickets"],
    responses={404: {"description": "No ticket with that id"}},
)
def get_ticket(
    ticket_id: str = Path(..., description="e.g. TICKET-001", examples=["TICKET-001"]),
) -> Ticket:
    """
    Read one ticket, including the AI recommendation once it is ready.

    **This is the endpoint you poll.** Each call asks the durable app how the
    orchestration is progressing:

    | workflow.state | meaning |
    |---|---|
    | `not_started` | the durable app was not running when the ticket was created |
    | `Pending` / `Running` | still working - check `workflow.step` |
    | `Completed` | done. `report` now holds the recommendation |
    | `Failed` | the orchestration failed, e.g. every retry was exhausted |
    """
    return _refresh_workflow(_get_or_404(ticket_id))


@app.patch(
    "/tickets/{ticket_id}",
    response_model=Ticket,
    summary="Update status, priority or assignment",
    tags=["tickets"],
    responses={404: {"description": "No ticket with that id"}},
)
def update_ticket(
    ticket_id: str = Path(..., description="e.g. TICKET-001", examples=["TICKET-001"]),
    payload: TicketUpdate = Body(...),
) -> Ticket:
    """
    A human takes control of the ticket.

    Send only the fields you want to change. Omitted fields are left alone -
    that is the difference between PATCH (partial update) and PUT (replace).

    This does **not** touch the workflow. The orchestration keeps running
    regardless of what a human sets here.
    """
    ticket = _get_or_404(ticket_id)

    changes = payload.model_dump(exclude_unset=True, exclude_none=True)
    if not changes:
        raise HTTPException(
            status_code=400,
            detail="Nothing to update. Send at least one of: status, priority, assignee.",
        )

    for field, value in changes.items():
        setattr(ticket, field, value)
    ticket.updated_at = _now()

    log.info("[ticket] %s updated: %s", ticket_id, changes)
    return ticket


@app.post(
    "/tickets/{ticket_id}/comments",
    response_model=Ticket,
    status_code=status.HTTP_201_CREATED,
    summary="Add a comment or reply",
    tags=["comments"],
    responses={404: {"description": "No ticket with that id"}},
)
def add_comment(
    ticket_id: str = Path(..., description="e.g. TICKET-001", examples=["TICKET-001"]),
    payload: CommentCreate = Body(...),
) -> Ticket:
    """
    Add a message to the ticket conversation.

    **The interesting part:** if you set `approve`, this also sends an *external
    event* to the running orchestration. A workflow paused waiting for human
    sign-off wakes up and continues.

    That is the human-in-the-loop pattern. The orchestration may have been
    waiting for seconds or for days - waiting costs nothing, because a paused
    orchestration is not running. It is a row of state in the durable backend.
    """
    ticket = _get_or_404(ticket_id)

    comment = Comment(
        id=next(_comment_counter),
        author=payload.author,
        body=payload.body,
        created_at=_now(),
    )
    ticket.comments.append(comment)
    ticket.updated_at = _now()
    log.info("[comment] %s by %s on %s", comment.id, payload.author, ticket_id)

    # Optionally resume a paused orchestration.
    if payload.approve is not None and ticket.workflow.instance_id:
        try:
            requests.post(
                f"{DURABLE_APP_URL.rstrip('/')}/api/approve/{ticket.workflow.instance_id}",
                json={
                    "approved": payload.approve,
                    "approver": payload.author,
                    "note": payload.body,
                },
                timeout=DURABLE_TIMEOUT_SECONDS,
            ).raise_for_status()
            log.info("[comment] raised ApprovalEvent (approved=%s)", payload.approve)
        except requests.exceptions.RequestException as exc:
            log.warning("[comment] could not raise approval event: %s", exc)

    return _refresh_workflow(ticket)


@app.delete(
    "/tickets/{ticket_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    response_model=None,
    summary="Delete a ticket",
    tags=["tickets"],
    responses={404: {"description": "No ticket with that id"}},
)
def delete_ticket(
    ticket_id: str = Path(..., description="e.g. TICKET-001", examples=["TICKET-001"]),
) -> None:
    """
    Remove a ticket from this service.

    Note what this does **not** delete: the orchestration history in the Durable
    Task Scheduler. That is separate durable state, and it survives - which is
    exactly the property that makes it durable. Purge it from the dashboard or
    with the orchestration's own purge URL.
    """
    _get_or_404(ticket_id)
    del _tickets[ticket_id]
    log.info("[ticket] deleted %s", ticket_id)


@app.get("/health", summary="Health check", tags=["service"])
def get_health() -> dict:
    """Liveness probe, plus whether the durable app is currently reachable."""
    try:
        requests.get(f"{DURABLE_APP_URL.rstrip('/')}/api/status/ping", timeout=3)
        durable_reachable = True
    except requests.exceptions.ConnectionError:
        durable_reachable = False
    except requests.exceptions.RequestException:
        durable_reachable = True  # a 404 still means the host answered

    return {
        "status": "ok",
        "tickets_in_memory": len(_tickets),
        "durable_app_url": DURABLE_APP_URL,
        "durable_app_reachable": durable_reachable,
    }


# ===========================================================================
# KNOWLEDGE BASE
# ===========================================================================
# These two endpoints are a THIN PROXY onto the Durable Functions KB workflow.
#
# FastAPI is the front door only. It does not extract, chunk, embed, or touch
# Azure AI Search - all of that happens inside kb_orchestrator, so ingestion
# stays durable, retryable and observable in the DTS dashboard.
#
#   POST /kb/upload  ->  POST {DURABLE_APP_URL}/api/kb/upload
#                        -> Blob Storage -> kb_orchestrator
#   GET  /kb/status  ->  GET  {DURABLE_APP_URL}/api/kb/status/{id}


@app.post(
    "/kb/upload",
    status_code=status.HTTP_202_ACCEPTED,
    summary="Upload a knowledge-base document",
    tags=["knowledge-base"],
    responses={
        400: {"description": "No file supplied, or the file is not a PDF"},
        502: {"description": "The Durable Functions app is unreachable or returned an error"},
    },
)
async def upload_knowledge_document(
    file: UploadFile = File(..., description="The knowledge-base PDF to ingest"),
) -> dict:
    """
    Upload a PDF and start knowledge-base ingestion.

    Returns **202 Accepted** with the Durable orchestration `instance_id`. The
    document is NOT indexed yet - poll `GET /kb/status/{instance_id}` until the
    status reads `ready`.

    The file is forwarded straight to the Durable Functions app, which stores
    it in Blob Storage and runs extract -> chunk -> embed -> index. No PDF
    processing happens in this service.
    """
    filename = (file.filename or "").strip()
    if not filename:
        raise HTTPException(status_code=400, detail="No file was supplied.")
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400, detail=f"Only .pdf files are supported, got {filename!r}."
        )

    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")

    url = f"{DURABLE_APP_URL.rstrip('/')}/api/kb/upload"
    log.info("[kb] forwarding %s (%d bytes) to %s", filename, len(data), url)

    try:
        response = requests.post(
            url,
            params={"filename": filename},
            data=data,
            headers={"Content-Type": "application/pdf"},
            timeout=DURABLE_TIMEOUT_SECONDS,
        )
    except requests.exceptions.RequestException as exc:
        log.error("[kb] durable app unreachable: %s", exc)
        raise HTTPException(
            status_code=502,
            detail=f"Could not reach the Durable Functions app at {DURABLE_APP_URL}.",
        ) from exc

    if response.status_code >= 400:
        log.error("[kb] durable app returned %d: %s", response.status_code, response.text[:200])
        raise HTTPException(
            status_code=502,
            detail=f"Durable Functions returned HTTP {response.status_code}: "
            f"{response.text[:300]}",
        )

    return response.json()


@app.get(
    "/kb/status/{instance_id}",
    summary="Get knowledge-base ingestion status",
    tags=["knowledge-base"],
    responses={
        404: {"description": "No orchestration with that instance id"},
        502: {"description": "The Durable Functions app is unreachable"},
    },
)
def get_knowledge_status(
    instance_id: str = Path(..., description="Durable orchestration id returned by /kb/upload"),
) -> dict:
    """
    Poll the KB ingestion orchestration.

    `status` reads `ready` once the document is chunked, embedded and indexed
    in Azure AI Search.
    """
    url = f"{DURABLE_APP_URL.rstrip('/')}/api/kb/status/{instance_id}"

    try:
        response = requests.get(url, timeout=DURABLE_TIMEOUT_SECONDS)
    except requests.exceptions.RequestException as exc:
        log.error("[kb] durable app unreachable: %s", exc)
        raise HTTPException(
            status_code=502,
            detail=f"Could not reach the Durable Functions app at {DURABLE_APP_URL}.",
        ) from exc

    if response.status_code == 404:
        raise HTTPException(
            status_code=404, detail=f"No orchestration found with id {instance_id}."
        )
    if response.status_code >= 400:
        raise HTTPException(
            status_code=502,
            detail=f"Durable Functions returned HTTP {response.status_code}: "
            f"{response.text[:300]}",
        )

    return response.json()
