"""
tools.diagnostics_client
========================
THE DIAGNOSTICS TOOL. Calls the LOCAL FastAPI system-check service over HTTP.

    tool -> GET {DIAGNOSTICS_URL}/diagnostics -> FastAPI (:8000, local)

WHAT THIS IS NOT
----------------
It is NOT an agent. FastAPI returns four booleans and has no opinion about
them. Deciding whether diagnostics are needed is the triage agent's job;
interpreting the result is the investigation agent's job.

TRANSIENT VS PERMANENT - this is the whole point of the file
------------------------------------------------------------
Durable Functions retries anything an activity RAISES. So the two cases are
handled deliberately differently:

    RAISE (retried)     503, 502, 500, timeouts, connection refused
                        -> the service is down or busy; trying again may work.
                        This is what the fail_times retry demo exercises.

    RETURN ToolError    400, 401, 403, 404, 422
    (not retried)       -> we asked for something impossible. Retrying an
                        unknown scenario name three times still returns 422.

Returning a ToolError instead of raising means the activity SUCCEEDS with a
result that says "diagnostics unavailable, and here is why". The investigation
agent is told plainly and lowers its confidence, rather than the whole
orchestration failing.

IDEMPOTENCY
-----------
A retry runs this again with the same input, which is safe because
/diagnostics only READS. If this tool created a ticket in ServiceNow, three
retries would create three tickets - which is why real tools either only read,
or carry a deduplication key derived from their input.
"""

from __future__ import annotations

import logging
from typing import Any, Dict

from schemas import ToolError
from services import config

log = logging.getLogger("tools.diagnostics_client")

# HTTP statuses that will never succeed on retry.
PERMANENT_STATUSES = {400, 401, 403, 404, 405, 422}


def run_diagnostics(ticket: Dict[str, Any]) -> Dict[str, Any]:
    """
    Run the (mock) network diagnostics for a ticket.

    In:  the normalised ticket, including any test-harness knobs
    Out: {"source": "diagnostics",
          "internet": True, "vpn": False, "dns": True, "hr_portal": False,
          "scenario": "vpn_down", "attempt": 1}

    Or a ToolError dict for a permanent failure.

    Raises requests.HTTPError / RequestException for TRANSIENT failures, so the
    Durable retry policy fires.
    """
    import requests

    ticket_id = ticket.get("ticket_id", "anonymous")

    params = {
        "scenario": ticket.get("scenario", "vpn_down"),
        "ticket_id": ticket_id,
        "fail_times": ticket.get("fail_times", 0),
        # FastAPI parses booleans from the strings "true"/"false".
        "fail_always": str(ticket.get("fail_always", False)).lower(),
    }
    url = f"{config.DIAGNOSTICS_URL.rstrip('/')}/diagnostics"

    log.info("[diagnostics] GET %s params=%s", url, params)

    try:
        response = requests.get(url, params=params, timeout=config.DIAGNOSTICS_TIMEOUT_SECONDS)
    except requests.exceptions.Timeout as exc:
        log.warning("[diagnostics] timeout - transient, will retry: %s", exc)
        raise  # transient -> Durable retries
    except requests.exceptions.ConnectionError as exc:
        log.warning("[diagnostics] connection refused - transient, will retry: %s", exc)
        raise  # the service may still be starting up

    if response.status_code in PERMANENT_STATUSES:
        # We asked for something impossible. Retrying cannot help.
        log.error(
            "[diagnostics] PERMANENT failure %d: %s",
            response.status_code,
            response.text[:200],
        )
        return ToolError(
            tool="diagnostics",
            message=(
                f"Diagnostics service rejected the request "
                f"(HTTP {response.status_code}): {response.text[:200]}"
            ),
            hint=f"Check the scenario name {params['scenario']!r} and the request parameters.",
        ).model_dump()

    # Everything else non-2xx (5xx, 429, ...) raises -> Durable retries.
    response.raise_for_status()

    data = response.json()
    data["source"] = "diagnostics"

    log.info(
        "[diagnostics] OK attempt=%s scenario=%s -> internet=%s vpn=%s dns=%s hr_portal=%s",
        data.get("attempt"),
        data.get("scenario"),
        data.get("internet"),
        data.get("vpn"),
        data.get("dns"),
        data.get("hr_portal"),
    )
    return data


def is_available() -> Dict[str, Any]:
    """
    Reachability probe for the diagnostics service. Costs nothing.

    Used by scripts/check_setup.py to give a clear "is FastAPI running?" answer
    instead of a confusing failure deep inside a workflow.
    """
    import requests

    url = f"{config.DIAGNOSTICS_URL.rstrip('/')}/health"
    try:
        response = requests.get(url, timeout=5)
        return {"available": response.ok, "url": url, "status_code": response.status_code}
    except requests.exceptions.RequestException as exc:
        return {"available": False, "url": url, "error": str(exc)}
