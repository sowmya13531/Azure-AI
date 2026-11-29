"""
services.blob_storage
=====================
Source PDF storage for the knowledge base.

WHY THIS EXISTS
---------------
Durable Functions records every activity input and output in orchestration
history. Passing a PDF through that history would bloat it, slow every replay,
and can exceed payload limits outright.

So the upload endpoint writes the PDF to Blob Storage and the orchestration
carries only a small reference:

    {"blob_container": "kb-documents",
     "blob_name": "doc-a1b2c3/IT_Policies.pdf",
     "document_id": "doc-a1b2c3",
     "filename": "IT_Policies.pdf"}

The extract_pdf activity downloads the blob when it needs the bytes. Nothing
binary ever enters orchestration history.

ERRORS
------
Transient (network, 5xx, timeouts) raise BlobTransientError so Durable retries.
Permanent (bad connection string, missing blob) raise BlobPermanentError.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, Optional

from services import config

log = logging.getLogger("services.blob_storage")

_blob_service: Optional[Any] = None


class BlobError(RuntimeError):
    """Base class for Blob Storage failures."""


class BlobTransientError(BlobError):
    """Network blip or 5xx - retrying may succeed."""


class BlobPermanentError(BlobError):
    """Bad credentials or missing blob - retrying will not help."""


def get_blob_service():
    """
    The BlobServiceClient, built once per process.

    Connection string today. To move to Managed Identity later, replace the
    body with BlobServiceClient(account_url=..., credential=DefaultAzureCredential())
    and the required role is "Storage Blob Data Contributor".
    """
    global _blob_service
    if _blob_service is None:
        from azure.storage.blob import BlobServiceClient

        # Missing configuration is PERMANENT - never worth a Durable retry.
        try:
            config.require(AZURE_STORAGE_CONNECTION_STRING=config.AZURE_STORAGE_CONNECTION_STRING)
        except RuntimeError as exc:
            raise BlobPermanentError(str(exc)) from exc

        try:
            _blob_service = BlobServiceClient.from_connection_string(
                config.AZURE_STORAGE_CONNECTION_STRING
            )
        except Exception as exc:  # noqa: BLE001
            raise BlobPermanentError(f"Invalid storage connection string: {exc}") from exc
        log.info("[blob] service client ready")
    return _blob_service


def _classify(exc: BaseException) -> BlobError:
    # Already classified - never re-wrap, or permanent becomes transient.
    if isinstance(exc, BlobError):
        return exc

    from azure.core.exceptions import (
        ClientAuthenticationError,
        HttpResponseError,
        ResourceNotFoundError,
        ServiceRequestError,
        ServiceResponseError,
    )

    if isinstance(exc, (ClientAuthenticationError, ResourceNotFoundError)):
        return BlobPermanentError(f"{type(exc).__name__}: {exc}")
    if isinstance(exc, (ServiceRequestError, ServiceResponseError)):
        return BlobTransientError(f"{type(exc).__name__}: {exc}")
    if isinstance(exc, HttpResponseError):
        status = getattr(exc, "status_code", None)
        if status in (408, 429, 500, 502, 503, 504):
            return BlobTransientError(f"HTTP {status}: {exc}")
        return BlobPermanentError(f"HTTP {status}: {exc}")
    return BlobTransientError(f"{type(exc).__name__}: {exc}")


def ensure_container(container: str = None) -> str:
    """Create the KB container if it does not exist. Idempotent."""
    from azure.core.exceptions import ResourceExistsError

    name = container or config.KB_BLOB_CONTAINER
    try:
        get_blob_service().create_container(name)
        log.info("[blob] container %s created", name)
    except ResourceExistsError:
        pass
    except Exception as exc:  # noqa: BLE001
        raise _classify(exc) from exc
    return name


def safe_blob_name(document_id: str, filename: str) -> str:
    """
    Build a collision-free, path-safe blob name.

    Namespacing by document_id means re-uploading the same filename never
    overwrites a previous document.
    """
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", filename or "document.pdf")
    return f"{document_id}/{cleaned}"


def upload_pdf(data: bytes, document_id: str, filename: str, container: str = None) -> Dict[str, Any]:
    """
    Store the uploaded PDF and return only the reference the workflow needs.

    The returned dict is exactly what goes into orchestration input - small,
    JSON-safe, and containing no file content.
    """
    name = ensure_container(container)
    blob_name = safe_blob_name(document_id, filename)

    try:
        from azure.storage.blob import ContentSettings

        get_blob_service().get_blob_client(container=name, blob=blob_name).upload_blob(
            data,
            overwrite=True,
            content_settings=ContentSettings(content_type="application/pdf"),
        )
    except Exception as exc:  # noqa: BLE001
        raise _classify(exc) from exc

    log.info("[blob] uploaded %s/%s (%d bytes)", name, blob_name, len(data))
    return {
        "blob_container": name,
        "blob_name": blob_name,
        "document_id": document_id,
        "filename": filename,
        "size_bytes": len(data),
    }


def download_blob(container: str, blob_name: str) -> bytes:
    """Fetch the PDF bytes. Called only from inside the extract_pdf activity."""
    try:
        client = get_blob_service().get_blob_client(container=container, blob=blob_name)
        data = client.download_blob().readall()
    except Exception as exc:  # noqa: BLE001
        raise _classify(exc) from exc

    log.info("[blob] downloaded %s/%s (%d bytes)", container, blob_name, len(data))
    return data


def blob_exists(container: str, blob_name: str) -> bool:
    try:
        return get_blob_service().get_blob_client(container=container, blob=blob_name).exists()
    except Exception as exc:  # noqa: BLE001
        raise _classify(exc) from exc


def health() -> Dict[str, Any]:
    """Cheap status probe for scripts/check_setup.py."""
    if not config.AZURE_STORAGE_CONNECTION_STRING:
        return {"available": False, "error": "AZURE_STORAGE_CONNECTION_STRING not set"}
    try:
        service = get_blob_service()
        exists = any(
            c.name == config.KB_BLOB_CONTAINER for c in service.list_containers()
        )
        return {
            "available": True,
            "container": config.KB_BLOB_CONTAINER,
            "container_exists": exists,
        }
    except BlobError as exc:
        return {"available": False, "error": str(exc)}
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "error": f"{type(exc).__name__}: {exc}"}
