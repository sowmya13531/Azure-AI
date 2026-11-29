"""
system-check-service
====================

A TINY mock IT diagnostics API.

WHAT THIS IS
------------
In a real company, IT has an internal service that can query an endpoint agent
and report "is this laptop online? is the VPN up? does DNS resolve?".

We are NOT going to inspect your real machine. This service returns *mock*
data. Its only job in this learning project is to be a separate service,
running in its own process and its own container, that a Durable Functions
activity calls over HTTP. That is what teaches service-to-service communication.

WHY FastAPI
-----------
FastAPI is a Python web framework. You write a normal Python function, add a
decorator like @app.get("/diagnostics"), and it becomes an HTTP endpoint. It
also generates the interactive API docs at /docs for free.

ENDPOINTS
---------
    GET  /                        service information
    GET  /health                  liveness probe
    GET  /diagnostics             THE MAIN ONE - run the mock checks
    GET  /diagnostics/scenarios   list every mock scenario
    POST /diagnostics/reset       clear the attempt counters

WHY IT IS DELIBERATELY CONTROLLABLE
-----------------------------------
Three query parameters drive the whole test matrix and the retry demos without
ever editing code:

    scenario     which mock result to return (a dropdown in /docs)
    fail_times   fail the first N calls for this ticket_id, then succeed
    fail_always  always fail (permanent-failure demo)

fail_times is the key to Phase 8: the Durable Functions retry policy will call
us 3 times, we fail twice, and the third call succeeds. You will watch that
happen in the Durable Task Scheduler dashboard.
"""

from __future__ import annotations

import logging
import os
from collections import defaultdict
from enum import Enum
from typing import Dict

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
)
log = logging.getLogger("system-check")


# This markdown renders at the top of http://localhost:8000/docs
API_DESCRIPTION = """
Mock IT diagnostics service. Returns **fake** network health data so a Durable
Functions activity has a real HTTP service to call. It never inspects your
actual machine.

### How to try this out

1. Expand **GET /diagnostics** below and click **Try it out**.
2. Pick a `scenario` from the dropdown - that decides what comes back:

   | scenario | internet | vpn | dns | hr_portal | use it for |
   |---|---|---|---|---|---|
   | `vpn_down` | true | **false** | true | **false** | Test 1 - the classic VPN case |
   | `dns_down` | true | true | **false** | **false** | Test 2 - VPN fine, DNS broken |
   | `healthy`  | true | true | true | true | Test 3 - nothing wrong |
   | `offline`  | **false** | **false** | **false** | **false** | no connectivity at all |

3. Leave everything else at its default and click **Execute**.

That is all you need for normal use. `ticket_id`, `fail_times` and
`fail_always` only matter for the retry demos in Phase 8.

### Retry demo

Set `ticket_id` to something new (e.g. `DEMO-1`) and `fail_times` to `2`:

```
call 1 -> 503    call 2 -> 503    call 3 -> 200
```

The counter is per `ticket_id` and lives in memory. To run the demo again, either
use a **new** `ticket_id` or call **POST /diagnostics/reset** first.
"""

app = FastAPI(
    title="system-check-service",
    version="1.0.0",
    summary="Mock IT diagnostics for the ticket agent workflow",
    description=API_DESCRIPTION,
    openapi_tags=[
        {"name": "diagnostics", "description": "The mock health checks themselves."},
        {"name": "service", "description": "Service metadata and liveness."},
    ],
)


# ===========================================================================
# MODELS
# ===========================================================================
class Scenario(str, Enum):
    """
    The mock scenarios.

    Declaring this as an Enum (rather than a plain string) is what makes
    Swagger render a DROPDOWN instead of a free-text box - so there is nothing
    to guess or mistype.
    """

    vpn_down = "vpn_down"
    dns_down = "dns_down"
    healthy = "healthy"
    offline = "offline"


class NetworkChecks(BaseModel):
    """The four booleans the AI agent reasons over."""

    internet: bool = Field(..., description="Can the machine reach the public internet?")
    vpn: bool = Field(..., description="Is the corporate VPN tunnel established?")
    dns: bool = Field(..., description="Does internal DNS resolve?")
    hr_portal: bool = Field(..., description="Is the HR portal reachable?")

    model_config = {
        "json_schema_extra": {
            "example": {"internet": True, "vpn": False, "dns": True, "hr_portal": False}
        }
    }


class DiagnosticsResult(NetworkChecks):
    """What GET /diagnostics returns: the four checks plus a little metadata."""

    scenario: Scenario = Field(..., description="Which mock scenario produced this result")
    attempt: int = Field(..., description="How many times this ticket_id has called this endpoint")

    model_config = {
        "json_schema_extra": {
            "example": {
                "internet": True,
                "vpn": False,
                "dns": True,
                "hr_portal": False,
                "scenario": "vpn_down",
                "attempt": 1,
            }
        }
    }


class ServiceInfo(BaseModel):
    """What GET / returns."""

    service: str
    version: str
    docs: str
    default_scenario: Scenario
    endpoints: list[str]


class HealthStatus(BaseModel):
    """What GET /health returns."""

    status: str = Field(..., description='Always "ok" when the service is up')

    model_config = {"json_schema_extra": {"example": {"status": "ok"}}}


class ResetResult(BaseModel):
    """What POST /diagnostics/reset returns."""

    reset: bool
    cleared_tickets: int = Field(..., description="How many ticket_id counters were discarded")

    model_config = {"json_schema_extra": {"example": {"reset": True, "cleared_tickets": 3}}}


# ===========================================================================
# THE MOCK DATA
# ===========================================================================
SCENARIOS: Dict[Scenario, NetworkChecks] = {
    # Test 1 - the classic: online, but VPN is down so internal apps fail.
    Scenario.vpn_down: NetworkChecks(internet=True, vpn=False, dns=True, hr_portal=False),
    # Test 2 - VPN is fine, but name resolution is broken.
    Scenario.dns_down: NetworkChecks(internet=True, vpn=True, dns=False, hr_portal=False),
    # Test 3 - everything is fine. The agent must NOT invent a VPN problem.
    Scenario.healthy: NetworkChecks(internet=True, vpn=True, dns=True, hr_portal=True),
    # Bonus - no connectivity at all.
    Scenario.offline: NetworkChecks(internet=False, vpn=False, dns=False, hr_portal=False),
}

DEFAULT_SCENARIO = Scenario(os.getenv("DEFAULT_SCENARIO", "vpn_down"))

# In-memory attempt counter, keyed by ticket_id.
# This exists ONLY so fail_times can fail the first N attempts of a ticket.
# Deliberately in memory: restart the service and the counters reset.
_attempts: Dict[str, int] = defaultdict(int)


# ===========================================================================
# ENDPOINTS
# ===========================================================================
@app.get(
    "/",
    response_model=ServiceInfo,
    summary="Service information",
    tags=["service"],
)
def get_service_info() -> ServiceInfo:
    """Confirms the service is alive and lists what it can do."""
    return ServiceInfo(
        service="system-check-service",
        version="1.0.0",
        docs="/docs",
        default_scenario=DEFAULT_SCENARIO,
        endpoints=["/health", "/diagnostics", "/diagnostics/scenarios", "/diagnostics/reset"],
    )


@app.get(
    "/health",
    response_model=HealthStatus,
    summary="Health check",
    tags=["service"],
)
def get_health() -> HealthStatus:
    """
    Liveness probe.

    Returns `{"status": "ok"}` and nothing else. Azure Container Apps can point
    a health probe at this, and `scripts/check_setup.py` uses it to tell you
    whether the service is running.
    """
    return HealthStatus(status="ok")


@app.get(
    "/diagnostics",
    response_model=DiagnosticsResult,
    summary="Run the diagnostic checks",
    tags=["diagnostics"],
    responses={
        503: {"description": "Simulated failure (fail_times / fail_always). Triggers the Durable retry policy."},
    },
)
def run_diagnostics(
    scenario: Scenario = Query(
        DEFAULT_SCENARIO,
        description="Which mock result to return. Pick one from the dropdown.",
    ),
    ticket_id: str = Query(
        "anonymous",
        description=(
            "Any string. Only used to count attempts per ticket so `fail_times` works. "
            "Leave it alone for normal use."
        ),
        examples=["TICKET-001"],
    ),
    fail_times: int = Query(
        0,
        ge=0,
        le=10,
        description=(
            "Fail the first N calls for this `ticket_id`, then succeed. "
            "Leave at 0 for normal use. Set to 2 for the retry demo."
        ),
    ),
    fail_always: bool = Query(
        False,
        description="Always return 503. Only for the permanent-failure demo.",
    ),
) -> DiagnosticsResult:
    """
    Run the (mock) diagnostic checks and return the four network booleans.

    **Normal use** - just pick a scenario:

        GET /diagnostics?scenario=vpn_down
        -> {"internet": true, "vpn": false, "dns": true, "hr_portal": false,
            "scenario": "vpn_down", "attempt": 1}

    **Retry demo** - fail twice, then succeed:

        GET /diagnostics?ticket_id=DEMO-1&fail_times=2
        call 1 -> 503
        call 2 -> 503
        call 3 -> 200

    The attempt counter is per `ticket_id` and held in memory. To repeat the
    demo, use a new `ticket_id` or call `POST /diagnostics/reset` first.
    """
    _attempts[ticket_id] += 1
    attempt = _attempts[ticket_id]

    if fail_always:
        log.error("ticket=%s attempt=%d -> FORCED PERMANENT FAILURE", ticket_id, attempt)
        raise HTTPException(
            status_code=503,
            detail=f"Diagnostic agent unreachable (forced permanent failure). Attempt {attempt}.",
        )

    if attempt <= fail_times:
        log.warning(
            "ticket=%s attempt=%d of fail_times=%d -> SIMULATED FAILURE (503)",
            ticket_id,
            attempt,
            fail_times,
        )
        raise HTTPException(
            status_code=503,
            detail=(
                f"Diagnostic agent temporarily unavailable. "
                f"Attempt {attempt} of {fail_times} simulated failures."
            ),
        )

    checks = SCENARIOS[scenario]
    result = DiagnosticsResult(**checks.model_dump(), scenario=scenario, attempt=attempt)

    log.info(
        "ticket=%s attempt=%d scenario=%s -> %s",
        ticket_id,
        attempt,
        scenario.value,
        result.model_dump(),
    )
    return result


@app.get(
    "/diagnostics/scenarios",
    response_model=Dict[str, NetworkChecks],
    summary="List the available scenarios",
    tags=["diagnostics"],
)
def list_scenarios() -> Dict[str, NetworkChecks]:
    """
    Show every mock scenario and exactly what each one returns.

    Call this first if you are not sure which `scenario` to pick.
    """
    return {scenario.value: checks for scenario, checks in SCENARIOS.items()}


@app.post(
    "/diagnostics/reset",
    response_model=ResetResult,
    summary="Reset the attempt counters",
    tags=["diagnostics"],
)
def reset_attempts() -> ResetResult:
    """
    Clear every `ticket_id` attempt counter.

    Run this before repeating a `fail_times` retry demo with the same
    `ticket_id` - otherwise the counter is already past the threshold and
    nothing will fail.
    """
    count = len(_attempts)
    _attempts.clear()
    log.info("Reset attempt counters for %d ticket(s)", count)
    return ResetResult(reset=True, cleared_tickets=count)
