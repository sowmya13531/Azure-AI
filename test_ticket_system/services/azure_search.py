"""
services.azure_search
=====================
THE VECTOR STORE. Azure AI Search is the only one in this architecture.

    index:  it-ticket-knowledge
    vector: content_vector   1536 dims, cosine, HNSW

SCHEMA
------
    id             key, unique per chunk
    document_id    filterable - groups chunks belonging to one PDF
    chunk_id       filterable - position within the document
    title          searchable + retrievable
    content        searchable + retrievable - the chunk text
    source         filterable + retrievable - original filename
    page_number    filterable + retrievable - for citations
    content_vector searchable, NOT retrievable - the embedding

content and title are searchable so HYBRID search works: BM25 needs a text
field to score. content_vector is not retrievable because returning 1536
floats per hit wastes bandwidth and nothing downstream reads them.

AUTHENTICATION
--------------
API key today, via _credential(). To move to Managed Identity later, that one
function becomes DefaultAzureCredential() and nothing else in this module or
its callers changes. The data-plane roles needed then are
"Search Index Data Reader" (query) and "Search Index Data Contributor"
(ingestion).

ERRORS
------
Transient failures (429, 5xx, timeouts) raise SearchTransientError so a
Durable retry policy can act on them. Permanent ones (401, 403, 404, bad
schema) raise SearchPermanentError, which callers convert into a recorded
failure rather than burning retries.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from services import config

log = logging.getLogger("services.azure_search")

_search_client: Optional[Any] = None
_index_client: Optional[Any] = None


class SearchError(RuntimeError):
    """Base class for Azure AI Search failures."""


class SearchTransientError(SearchError):
    """Throttling, timeout or 5xx - retrying may succeed."""


class SearchPermanentError(SearchError):
    """Bad credentials, missing index, invalid schema - retrying will not help."""


# ---------------------------------------------------------------------------
# Clients
# ---------------------------------------------------------------------------
def _credential():
    """
    The single place authentication is decided.

    Swap the body for DefaultAzureCredential() to move to Managed Identity;
    every caller below is unaffected.
    """
    from azure.core.credentials import AzureKeyCredential

    # Missing configuration is PERMANENT. Retrying it three times burns three
    # round trips and still fails.
    try:
        config.require(
            AZURE_SEARCH_ENDPOINT=config.AZURE_SEARCH_ENDPOINT,
            AZURE_SEARCH_KEY=config.AZURE_SEARCH_KEY,
        )
    except RuntimeError as exc:
        raise SearchPermanentError(str(exc)) from exc

    return AzureKeyCredential(config.AZURE_SEARCH_KEY)


def get_search_client():
    """Data-plane client for querying and uploading documents. Cached."""
    global _search_client
    if _search_client is None:
        from azure.search.documents import SearchClient

        _search_client = SearchClient(
            endpoint=config.AZURE_SEARCH_ENDPOINT,
            index_name=config.AZURE_SEARCH_INDEX,
            credential=_credential(),
        )
        log.info("[search] data client ready index=%s", config.AZURE_SEARCH_INDEX)
    return _search_client


def get_index_client():
    """Control-plane client for index schema management. Cached."""
    global _index_client
    if _index_client is None:
        from azure.search.documents.indexes import SearchIndexClient

        _index_client = SearchIndexClient(
            endpoint=config.AZURE_SEARCH_ENDPOINT,
            credential=_credential(),
        )
        log.info("[search] index client ready endpoint=%s", config.AZURE_SEARCH_ENDPOINT)
    return _index_client


def _classify(exc: BaseException) -> SearchError:
    """Map an SDK exception onto transient vs permanent."""
    # Already classified (e.g. a config error from _credential) - never
    # re-wrap, or a permanent failure would be downgraded to transient.
    if isinstance(exc, SearchError):
        return exc

    from azure.core.exceptions import (
        ClientAuthenticationError,
        HttpResponseError,
        ResourceNotFoundError,
        ServiceRequestError,
        ServiceResponseError,
    )

    if isinstance(exc, (ClientAuthenticationError, ResourceNotFoundError)):
        return SearchPermanentError(f"{type(exc).__name__}: {exc}")

    if isinstance(exc, (ServiceRequestError, ServiceResponseError)):
        return SearchTransientError(f"{type(exc).__name__}: {exc}")

    if isinstance(exc, HttpResponseError):
        status = getattr(exc, "status_code", None)
        if status in (408, 429, 500, 502, 503, 504):
            return SearchTransientError(f"HTTP {status}: {exc}")
        return SearchPermanentError(f"HTTP {status}: {exc}")

    return SearchTransientError(f"{type(exc).__name__}: {exc}")


# ---------------------------------------------------------------------------
# Index management
# ---------------------------------------------------------------------------
def build_index_definition():
    """The index schema, as an SDK object. Pure - makes no network call."""
    from azure.search.documents.indexes.models import (
        HnswAlgorithmConfiguration,
        HnswParameters,
        SearchableField,
        SearchField,
        SearchFieldDataType,
        SearchIndex,
        SimpleField,
        VectorSearch,
        VectorSearchProfile,
    )

    fields = [
        SimpleField(name="id", type=SearchFieldDataType.String, key=True),
        SimpleField(
            name="document_id",
            type=SearchFieldDataType.String,
            filterable=True,
            retrievable=True,
        ),
        SimpleField(
            name="chunk_id",
            type=SearchFieldDataType.String,
            filterable=True,
            retrievable=True,
        ),
        SearchableField(name="title", type=SearchFieldDataType.String, retrievable=True),
        SearchableField(name="content", type=SearchFieldDataType.String, retrievable=True),
        SimpleField(
            name="source",
            type=SearchFieldDataType.String,
            filterable=True,
            facetable=True,
            retrievable=True,
        ),
        SimpleField(
            name="page_number",
            type=SearchFieldDataType.Int32,
            filterable=True,
            sortable=True,
            retrievable=True,
        ),
        SearchField(
            name=config.VECTOR_FIELD,
            type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
            searchable=True,
            retrievable=False,  # 1536 floats per hit is pure waste on the wire
            vector_search_dimensions=config.EMBEDDING_DIMENSIONS,
            vector_search_profile_name=config.VECTOR_PROFILE_NAME,
        ),
    ]

    vector_search = VectorSearch(
        algorithms=[
            HnswAlgorithmConfiguration(
                name=config.VECTOR_ALGORITHM_NAME,
                parameters=HnswParameters(
                    m=4,
                    ef_construction=400,
                    ef_search=500,
                    metric="cosine",
                ),
            )
        ],
        profiles=[
            VectorSearchProfile(
                name=config.VECTOR_PROFILE_NAME,
                algorithm_configuration_name=config.VECTOR_ALGORITHM_NAME,
            )
        ],
    )

    return SearchIndex(
        name=config.AZURE_SEARCH_INDEX,
        fields=fields,
        vector_search=vector_search,
    )


def index_exists() -> bool:
    """True if the index is already present. Never raises for 'not found'."""
    from azure.core.exceptions import ResourceNotFoundError

    try:
        get_index_client().get_index(config.AZURE_SEARCH_INDEX)
        return True
    except ResourceNotFoundError:
        return False
    except Exception as exc:  # noqa: BLE001
        raise _classify(exc) from exc


def create_or_update_index() -> Dict[str, Any]:
    """
    Create the index if absent, otherwise update it in place.

    NEVER deletes. create_or_update_index is additive for compatible changes
    and errors on incompatible ones, which is the behaviour we want: an
    accidental restart must not wipe an indexed knowledge base.

    Re-creating from scratch is a deliberate, separate act - see
    scripts/ingest_kb.py --recreate.
    """
    existed = index_exists()
    try:
        result = get_index_client().create_or_update_index(build_index_definition())
    except Exception as exc:  # noqa: BLE001
        raise _classify(exc) from exc

    log.info(
        "[search] index %s %s (%d fields, %d dims, cosine/HNSW)",
        result.name,
        "updated" if existed else "CREATED",
        len(result.fields),
        config.EMBEDDING_DIMENSIONS,
    )
    return {
        "index_name": result.name,
        "created": not existed,
        "field_count": len(result.fields),
        "dimensions": config.EMBEDDING_DIMENSIONS,
    }


def delete_index() -> bool:
    """Drop the index entirely. Only ingest_kb.py --recreate calls this."""
    from azure.core.exceptions import ResourceNotFoundError

    try:
        get_index_client().delete_index(config.AZURE_SEARCH_INDEX)
        log.warning("[search] index %s DELETED", config.AZURE_SEARCH_INDEX)
        return True
    except ResourceNotFoundError:
        return False
    except Exception as exc:  # noqa: BLE001
        raise _classify(exc) from exc


def document_count() -> int:
    """How many chunks are currently indexed."""
    try:
        return get_search_client().get_document_count()
    except Exception as exc:  # noqa: BLE001
        raise _classify(exc) from exc


# ---------------------------------------------------------------------------
# Documents
# ---------------------------------------------------------------------------
def upload_documents(documents: List[Dict[str, Any]], batch_size: int = None) -> Dict[str, Any]:
    """
    Upload chunks in batches. Returns a per-batch summary.

    Uses merge_or_upload semantics via upload_documents with stable ids, so
    re-ingesting the same document replaces its chunks instead of duplicating
    them.

    Raises SearchTransientError if any batch fails transiently, so a Durable
    retry can re-run the whole activity - safe because the operation is
    idempotent on stable ids.
    """
    if not documents:
        return {"uploaded": 0, "failed": 0, "batches": 0, "errors": []}

    size = batch_size or config.SEARCH_UPLOAD_BATCH_SIZE
    client = get_search_client()

    uploaded = 0
    failed = 0
    errors: List[str] = []
    batches = 0

    for start in range(0, len(documents), size):
        batch = documents[start : start + size]
        batches += 1
        try:
            results = client.upload_documents(documents=batch)
        except Exception as exc:  # noqa: BLE001
            raise _classify(exc) from exc

        for r in results:
            if r.succeeded:
                uploaded += 1
            else:
                failed += 1
                errors.append(f"{r.key}: {r.error_message}")

        log.info(
            "[search] batch %d/%d -> %d doc(s), running total %d uploaded / %d failed",
            batches,
            (len(documents) + size - 1) // size,
            len(batch),
            uploaded,
            failed,
        )

    if failed:
        log.error("[search] %d document(s) failed to upload: %s", failed, errors[:5])

    return {"uploaded": uploaded, "failed": failed, "batches": batches, "errors": errors[:10]}


def delete_document(document_id: str) -> Dict[str, Any]:
    """Remove every chunk belonging to one source document."""
    client = get_search_client()
    try:
        hits = client.search(
            search_text="*",
            filter=f"document_id eq '{document_id}'",
            select=["id"],
            top=1000,
        )
        keys = [{"id": h["id"]} for h in hits]
        if not keys:
            return {"document_id": document_id, "deleted": 0}
        results = client.delete_documents(documents=keys)
    except Exception as exc:  # noqa: BLE001
        raise _classify(exc) from exc

    deleted = sum(1 for r in results if r.succeeded)
    log.info("[search] deleted %d chunk(s) for document_id=%s", deleted, document_id)
    return {"document_id": document_id, "deleted": deleted}


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------
_SELECT = ["id", "document_id", "chunk_id", "title", "content", "source", "page_number"]


def _shape(results) -> List[Dict[str, Any]]:
    """Normalise SDK hits into the evidence shape the agents consume."""
    return [
        {
            "source_type": "kb",
            "id": r.get("id"),
            "document_id": r.get("document_id"),
            "chunk_id": r.get("chunk_id"),
            "title": r.get("title") or "",
            "content": r.get("content") or "",
            "source": r.get("source") or "",
            "page_number": r.get("page_number"),
            "score": round(float(r.get("@search.score", 0.0)), 5),
        }
        for r in results
    ]


def vector_search(query_vector: List[float], top_k: int = None) -> List[Dict[str, Any]]:
    """Pure nearest-neighbour search over content_vector."""
    from azure.search.documents.models import VectorizedQuery

    k = top_k or config.SEARCH_TOP_K
    try:
        results = get_search_client().search(
            search_text=None,
            vector_queries=[
                VectorizedQuery(
                    vector=query_vector,
                    k_nearest_neighbors=k,
                    fields=config.VECTOR_FIELD,
                )
            ],
            select=_SELECT,
            top=k,
        )
        hits = _shape(results)
    except Exception as exc:  # noqa: BLE001
        raise _classify(exc) from exc

    log.info("[search] vector_search -> %d hit(s)", len(hits))
    return hits


def hybrid_search(
    query_text: str, query_vector: List[float], top_k: int = None
) -> List[Dict[str, Any]]:
    """
    BM25 keyword scoring fused with vector similarity (Reciprocal Rank Fusion).

    Passing search_text alongside vector_queries is what makes it hybrid.
    Scores are RRF scores, on a different and much smaller scale than cosine -
    do not compare them against vector_search scores.
    """
    from azure.search.documents.models import VectorizedQuery

    k = top_k or config.SEARCH_TOP_K
    try:
        results = get_search_client().search(
            search_text=query_text,
            vector_queries=[
                VectorizedQuery(
                    vector=query_vector,
                    k_nearest_neighbors=k,
                    fields=config.VECTOR_FIELD,
                )
            ],
            select=_SELECT,
            top=k,
        )
        hits = _shape(results)
    except Exception as exc:  # noqa: BLE001
        raise _classify(exc) from exc

    log.info("[search] hybrid_search -> %d hit(s)", len(hits))
    return hits


def search(
    query_text: str,
    query_vector: List[float],
    top_k: int = None,
    mode: str = None,
) -> List[Dict[str, Any]]:
    """Dispatch to hybrid or vector search based on configuration."""
    chosen = (mode or config.SEARCH_MODE).lower()
    if chosen == "vector":
        return vector_search(query_vector, top_k)
    if chosen == "hybrid":
        return hybrid_search(query_text, query_vector, top_k)
    raise SearchPermanentError(f"Unknown SEARCH_MODE {chosen!r}. Use 'hybrid' or 'vector'.")


# ---------------------------------------------------------------------------
# Validation - used by the validate_kb activity. Deterministic, no LLM.
# ---------------------------------------------------------------------------
def validate_index() -> Dict[str, Any]:
    """Check the index exists and its vector field matches our configuration."""
    if not index_exists():
        return {
            "valid": False,
            "reason": f"Index {config.AZURE_SEARCH_INDEX!r} does not exist.",
        }

    try:
        index = get_index_client().get_index(config.AZURE_SEARCH_INDEX)
    except Exception as exc:  # noqa: BLE001
        raise _classify(exc) from exc

    names = {f.name for f in index.fields}
    required = {"id", "document_id", "chunk_id", "title", "content", "source",
                "page_number", config.VECTOR_FIELD}
    missing = sorted(required - names)

    vector_field = next((f for f in index.fields if f.name == config.VECTOR_FIELD), None)
    dims = getattr(vector_field, "vector_search_dimensions", None)

    return {
        "valid": not missing and dims == config.EMBEDDING_DIMENSIONS,
        "index_name": index.name,
        "fields": sorted(names),
        "missing_fields": missing,
        "vector_dimensions": dims,
        "expected_dimensions": config.EMBEDDING_DIMENSIONS,
    }


def validate_vector_search(query_vector: List[float]) -> Dict[str, Any]:
    """Run a known query and confirm the vector path returns something."""
    try:
        hits = vector_search(query_vector, top_k=1)
    except SearchError as exc:
        return {"passed": False, "reason": str(exc)}

    return {
        "passed": bool(hits),
        "hits": len(hits),
        "top_score": hits[0]["score"] if hits else None,
        "top_source": hits[0]["source"] if hits else None,
    }


def health() -> Dict[str, Any]:
    """Cheap status probe for scripts/check_setup.py. No embedding call."""
    if not config.AZURE_SEARCH_ENDPOINT or not config.AZURE_SEARCH_KEY:
        return {"available": False, "error": "AZURE_SEARCH_ENDPOINT / AZURE_SEARCH_KEY not set"}
    try:
        if not index_exists():
            return {
                "available": True,
                "index_exists": False,
                "index": config.AZURE_SEARCH_INDEX,
                "chunk_count": 0,
            }
        count = document_count()
        return {
            "available": True,
            "index_exists": True,
            "index": config.AZURE_SEARCH_INDEX,
            "chunk_count": count,
            "ingested": count > 0,
        }
    except SearchError as exc:
        return {"available": False, "error": str(exc)}
