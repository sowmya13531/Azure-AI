"""
services.config
===============
Every setting in the system, in one place.

ARCHITECTURE
------------
    Microsoft Foundry   gpt-4.1-mini + text-embedding-3-small
    Azure AI Search     THE vector store - index it-ticket-knowledge
    Azure Blob Storage  source PDFs - container kb-documents
    Durable Functions   orchestration, backed by Durable Task Scheduler

There is no ChromaDB and no second vector database.

WHERE EACH VALUE COMES FROM
---------------------------
    AZURE_ENDPOINT / AZURE_API_KEY
        Foundry portal > your project > Overview, or
        Portal > Azure OpenAI resource > Keys and Endpoint
    AZURE_SEARCH_ENDPOINT / AZURE_SEARCH_KEY
        Portal > your Search service > Overview / Settings > Keys (admin key)
    AZURE_STORAGE_CONNECTION_STRING
        Portal > Storage account > Security + networking > Access keys
    DURABLE_TASK_SCHEDULER_CONNECTION_STRING
        Portal > Durable Task Scheduler, or the local emulator endpoint
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Dict

log = logging.getLogger("services.config")

ROOT = Path(__file__).resolve().parent.parent

# Load .env when running as a plain script. Under Azure Functions this is a
# no-op: the host already loaded application settings into os.environ.
try:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except ImportError:  # pragma: no cover - expected inside Azure Functions
    pass


# --------------------------------------------------------------------------
# MICROSOFT FOUNDRY / AZURE OPENAI
# --------------------------------------------------------------------------
AZURE_ENDPOINT = os.getenv("AZURE_ENDPOINT", "")
AZURE_API_KEY = os.getenv("AZURE_API_KEY", "")
AZURE_API_VERSION = os.getenv("AZURE_API_VERSION", "2024-10-21")

# ONE chat deployment shared by all three agents, ONE embedding deployment
# shared by KB ingestion and query-time search.
CHAT_MODEL = os.getenv("CHAT_MODEL", "gpt-4.1-mini")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")

# Must match the embedding model AND the Azure AI Search vector field.
# text-embedding-3-small -> 1536. Changing this requires re-creating the index.
EMBEDDING_DIMENSIONS = int(os.getenv("EMBEDDING_DIMENSIONS", "1536"))

CHAT_TEMPERATURE = float(os.getenv("CHAT_TEMPERATURE", "0.2"))

# How many chunks go into one embeddings API call, and therefore how much
# vector data flows through a single Durable activity result. Keeping this
# modest bounds orchestration history size regardless of document length.
EMBED_BATCH_SIZE = int(os.getenv("EMBED_BATCH_SIZE", "16"))


# --------------------------------------------------------------------------
# AZURE AI SEARCH - the only vector store
# --------------------------------------------------------------------------
AZURE_SEARCH_ENDPOINT = os.getenv("AZURE_SEARCH_ENDPOINT", "")
AZURE_SEARCH_KEY = os.getenv("AZURE_SEARCH_KEY", "")
AZURE_SEARCH_INDEX = os.getenv("AZURE_SEARCH_INDEX", "it-ticket-knowledge")

# How many chunks knowledge_search returns per query. Every chunk is pasted
# into an agent prompt and billed as input tokens, so keep it small.
SEARCH_TOP_K = int(os.getenv("SEARCH_TOP_K", "3"))

# "hybrid" fuses BM25 keyword scoring with vector similarity (RRF).
# "vector" is pure nearest-neighbour.
SEARCH_MODE = os.getenv("SEARCH_MODE", "hybrid").lower()

# Documents per upload batch. Azure AI Search accepts up to 1000, but smaller
# batches give clearer partial-failure reporting and lower memory use.
SEARCH_UPLOAD_BATCH_SIZE = int(os.getenv("SEARCH_UPLOAD_BATCH_SIZE", "50"))

# Names used by the vector search profile in the index schema.
VECTOR_FIELD = "content_vector"
VECTOR_PROFILE_NAME = "kb-vector-profile"
VECTOR_ALGORITHM_NAME = "kb-hnsw"


# --------------------------------------------------------------------------
# AZURE BLOB STORAGE - source PDFs
# --------------------------------------------------------------------------
# The PDF lives here. Only a small JSON reference to it ever enters Durable
# orchestration history.
AZURE_STORAGE_CONNECTION_STRING = os.getenv("AZURE_STORAGE_CONNECTION_STRING", "")
KB_BLOB_CONTAINER = os.getenv("KB_BLOB_CONTAINER", "kb-documents")


# --------------------------------------------------------------------------
# DURABLE TASK SCHEDULER
# --------------------------------------------------------------------------
# The connection setting NAME must match host.json > storageProvider >
# connectionStringName. Read here only so scripts can report it; the Functions
# host resolves it itself.
DTS_CONNECTION_SETTING = "DURABLE_TASK_SCHEDULER_CONNECTION_STRING"
DURABLE_TASK_SCHEDULER_CONNECTION_STRING = os.getenv(DTS_CONNECTION_SETTING, "")
TASKHUB_NAME = os.getenv("TASKHUB_NAME", "ticketkb")


# --------------------------------------------------------------------------
# CHUNKING (KB ingestion only)
# --------------------------------------------------------------------------
CHUNK_TARGET_CHARS = int(os.getenv("CHUNK_TARGET_CHARS", "450"))
CHUNK_OVERLAP_CHARS = int(os.getenv("CHUNK_OVERLAP_CHARS", "80"))


# --------------------------------------------------------------------------
# HUMAN IN THE LOOP
# --------------------------------------------------------------------------
# Read once at import and passed into the orchestration as input. The
# orchestrator must never call os.getenv itself - that would break replay
# determinism.
APPROVAL_TIMEOUT_MINUTES = int(os.getenv("APPROVAL_TIMEOUT_MINUTES", "60"))


def require(**values: str) -> None:
    """Fail with a message naming the missing settings, not a stack trace."""
    missing = [name for name, value in values.items() if not value]
    if missing:
        raise RuntimeError(
            f"Missing required configuration: {', '.join(missing)}. "
            f"Set them in .env (for scripts) and in the Function App settings / "
            f"durable-app/local.settings.json (for the Functions host)."
        )


def describe() -> Dict[str, Any]:
    """Print-friendly view of the active configuration. Secrets are masked."""

    def mask(secret: str) -> str:
        if not secret:
            return "(MISSING)"
        return f"{secret[:4]}...{secret[-4:]}" if len(secret) > 12 else "(set)"

    def mask_conn(conn: str) -> str:
        if not conn:
            return "(MISSING)"
        # Show only the account name, never the key.
        for part in conn.split(";"):
            if part.lower().startswith("accountname="):
                return f"AccountName={part.split('=', 1)[1]};AccountKey=***"
        return "(set)"

    return {
        "azure_endpoint": AZURE_ENDPOINT or "(MISSING)",
        "azure_api_key": mask(AZURE_API_KEY),
        "api_version": AZURE_API_VERSION,
        "chat_model": CHAT_MODEL,
        "embedding_model": EMBEDDING_MODEL,
        "embedding_dimensions": EMBEDDING_DIMENSIONS,
        "search_endpoint": AZURE_SEARCH_ENDPOINT or "(MISSING)",
        "search_key": mask(AZURE_SEARCH_KEY),
        "search_index": AZURE_SEARCH_INDEX,
        "search_mode": SEARCH_MODE,
        "search_top_k": SEARCH_TOP_K,
        "storage_connection": mask_conn(AZURE_STORAGE_CONNECTION_STRING),
        "kb_blob_container": KB_BLOB_CONTAINER,
        "taskhub_name": TASKHUB_NAME,
        "approval_timeout_minutes": APPROVAL_TIMEOUT_MINUTES,
    }
