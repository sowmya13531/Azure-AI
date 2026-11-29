"""
tools.kb_ingestion
==================
The knowledge-base ingestion capabilities. Deterministic transformations plus
the Blob / Foundry / Azure AI Search calls each step needs.

    Blob PDF -> extract -> chunk -> embed -> Azure AI Search -> validate

WHAT THIS IS NOT
----------------
Not an agent. No model reasoning happens here - the only model call is the
embedding model, which cannot talk. The Durable kb_orchestrator decides the
ORDER; these functions do the work.

WHY IT LIVES IN tools/
----------------------
Same reason knowledge_search does: it is a capability with no judgement. Give
it the same PDF twice and it produces the same chunks twice.

PAYLOAD SIZE - a real design constraint
---------------------------------------
Durable records every activity input and output in orchestration history:

    PDF bytes            never enter history - only a blob reference does
    page text            passes through once (extract -> chunk)
    chunk text           passes through once (chunk -> embed batches)
    embedding vectors    pass through per batch, bounded by EMBED_BATCH_SIZE

Vectors are by far the largest item: 1536 floats is roughly 30 KB of JSON per
chunk. Batching at EMBED_BATCH_SIZE (16 by default) keeps any single activity
payload around half a megabyte regardless of how long the document is. For a
much larger corpus the next step would be staging embedded batches in Blob
Storage and passing only references - the structure here already isolates that
change to two functions.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List

from services import azure_search, blob_storage, config
from services.azure_openai import embed

log = logging.getLogger("tools.kb_ingestion")


class InvalidDocumentError(RuntimeError):
    """The document cannot be processed. Permanent - never worth a retry."""


# ---------------------------------------------------------------------------
# 1. EXTRACT
# ---------------------------------------------------------------------------
def extract_pdf_pages(
    container: str, blob_name: str, document_id: str, filename: str
) -> Dict[str, Any]:
    """
    Download the PDF from Blob Storage and extract text page by page.

    Page numbers are preserved because they become citations: the
    investigation agent can say "IT_Policies.pdf page 2" instead of an
    unverifiable "per company policy".

    Returns page TEXT only - the PDF bytes stay in Blob Storage and never
    enter orchestration history.

    Raises InvalidDocumentError for a scanned or empty PDF, which is permanent:
    retrying an image-only PDF three times still yields no text.
    """
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    data = blob_storage.download_blob(container, blob_name)

    try:
        import io

        reader = PdfReader(io.BytesIO(data))
        raw_pages = [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]
    except PdfReadError as exc:
        raise InvalidDocumentError(f"{filename} is not a readable PDF: {exc}") from exc
    except Exception as exc:  # noqa: BLE001
        raise InvalidDocumentError(f"Could not parse {filename}: {type(exc).__name__}: {exc}") from exc

    pages = [
        {"page_number": number, "text": _normalise(text)}
        for number, text in raw_pages
        if _normalise(text)
    ]

    total_chars = sum(len(p["text"]) for p in pages)
    if total_chars < 100:
        raise InvalidDocumentError(
            f"{filename}: only {total_chars} characters extracted from "
            f"{len(raw_pages)} page(s). This is probably a scanned image PDF, "
            f"which needs OCR - out of scope for this pipeline."
        )

    log.info(
        "[extract] %s -> %d page(s) with text, %d characters",
        filename,
        len(pages),
        total_chars,
    )
    return {
        "document_id": document_id,
        "filename": filename,
        "page_count": len(raw_pages),
        "pages_with_text": len(pages),
        "total_chars": total_chars,
        "pages": pages,
    }


def _normalise(text: str) -> str:
    """
    Tidy PDF text extraction.

    A PDF stores glyphs and positions, not paragraphs, so extracted text has
    stray line breaks mid-sentence. Joining those lets the chunker split on
    real sentence boundaries.
    """
    if not text:
        return ""
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"(?<![\n.])\n(?![\n])", " ", text)
    return text.strip()


# ---------------------------------------------------------------------------
# 2. CHUNK
# ---------------------------------------------------------------------------
def derive_title(filename: str) -> str:
    """Human-readable document title, used in evidence citations."""
    stem = re.sub(r"\.[A-Za-z0-9]+$", "", filename or "document")
    return stem.replace("_", " ").replace("-", " ").strip().title()


def chunk_pages(
    document_id: str,
    filename: str,
    pages: List[Dict[str, Any]],
    target: int = None,
    overlap: int = None,
) -> List[Dict[str, Any]]:
    """
    Split page text into overlapping, sentence-aware chunks.

    Chunks NEVER span pages: page_number must stay accurate for citations, and
    a chunk covering pages 3 and 4 could not carry an honest one.

    WHY CHUNK
      One vector for a whole document averages every idea into a single blurry
      point. Chunks give each policy its own precise vector, and only the
      relevant ones are pasted into the agent prompt.

    WHY OVERLAP
      A hard cut can split "restart the VPN client, then verify DNS" in two,
      leaving neither half complete. Carrying the last ~80 characters forward
      keeps sentences whole across the boundary.
    """
    target = target or config.CHUNK_TARGET_CHARS
    overlap = overlap if overlap is not None else config.CHUNK_OVERLAP_CHARS
    title = derive_title(filename)

    chunks: List[Dict[str, Any]] = []
    index = 0

    for page in pages:
        for piece in _split_text(page["text"], target, overlap):
            chunks.append(
                {
                    # Stable id: re-ingesting the same document replaces its
                    # chunks instead of duplicating them.
                    "id": f"{document_id}-{index:04d}",
                    "document_id": document_id,
                    "chunk_id": f"chunk_{index:04d}",
                    "title": title,
                    "content": piece,
                    "source": filename,
                    "page_number": int(page["page_number"]),
                }
            )
            index += 1

    log.info(
        "[chunk] %s -> %d chunk(s) across %d page(s) (~%d chars, %d overlap)",
        filename,
        len(chunks),
        len(pages),
        target,
        overlap,
    )
    return chunks


def _split_text(text: str, target: int, overlap: int) -> List[str]:
    """Greedy sentence packing up to `target` characters, with a carried tail."""
    sentences = re.split(r"(?<=[.!?])\s+", text)
    pieces: List[str] = []
    current = ""

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        if len(current) + len(sentence) + 1 <= target:
            current = f"{current} {sentence}".strip()
        else:
            if current:
                pieces.append(current)
            tail = current[-overlap:] if overlap and current else ""
            if tail and " " in tail:
                tail = tail[tail.find(" ") + 1 :]  # never cut mid-word
            current = f"{tail} {sentence}".strip()

    if current:
        pieces.append(current)

    return [p for p in pieces if len(p) > 40]


# ---------------------------------------------------------------------------
# 3. EMBED
# ---------------------------------------------------------------------------
def embed_chunks(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Attach a content_vector to each chunk.

    One API call for the whole batch - the orchestrator has already split the
    document into EMBED_BATCH_SIZE groups, so this stays bounded.

    Dimension validation happens inside services.azure_openai.embed and raises
    ModelPermanentError on a mismatch, because Azure AI Search would otherwise
    reject the upload with a much less obvious error.
    """
    if not chunks:
        return []

    vectors = embed([c["content"] for c in chunks])

    embedded = []
    for chunk, vector in zip(chunks, vectors):
        item = dict(chunk)
        item[config.VECTOR_FIELD] = vector
        embedded.append(item)

    log.info(
        "[embed] %d chunk(s) embedded, %d dimensions each",
        len(embedded),
        len(vectors[0]) if vectors else 0,
    )
    return embedded


# ---------------------------------------------------------------------------
# 4. STORE
# ---------------------------------------------------------------------------
def store_chunks(document_id: str, chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Ensure the index exists, then upload the embedded chunks.

    create_or_update_index is safe to call repeatedly: it creates on first use
    and is a no-op afterwards. It never deletes, so a restart cannot wipe an
    indexed knowledge base.
    """
    azure_search.create_or_update_index()
    result = azure_search.upload_documents(chunks)

    log.info(
        "[store] document_id=%s uploaded=%d failed=%d batches=%d index=%s",
        document_id,
        result["uploaded"],
        result["failed"],
        result["batches"],
        config.AZURE_SEARCH_INDEX,
    )
    return {
        "document_id": document_id,
        "indexed_chunks": result["uploaded"],
        "failed_chunks": result["failed"],
        "batches": result["batches"],
        "index_name": config.AZURE_SEARCH_INDEX,
        "status": "success" if result["failed"] == 0 else "partial",
        "errors": result["errors"],
    }


# ---------------------------------------------------------------------------
# 5. VALIDATE
# ---------------------------------------------------------------------------
def validate_ingestion(
    document_id: str, expected_chunks: int, probe_query: str = None
) -> Dict[str, Any]:
    """
    Confirm the KB is actually usable. Deterministic - no LLM involved.

    Checks, in order:
      1. the index exists and its schema matches our configuration
      2. the expected number of chunks for this document is retrievable
      3. those chunks have content and correct citation metadata
      4. a real query returns results through the vector path

    Step 4 embeds one short probe string; that is the only model call, and it
    is what proves the vectors were stored correctly rather than merely that
    rows exist.
    """
    checks: List[Dict[str, Any]] = []

    schema = azure_search.validate_index()
    checks.append({"check": "index_schema", "passed": schema.get("valid"), "detail": schema})
    if not schema.get("valid"):
        return _validation_result(document_id, 0, checks, "failed")

    client = azure_search.get_search_client()
    hits = list(
        client.search(
            search_text="*",
            filter=f"document_id eq '{document_id}'",
            select=["id", "chunk_id", "content", "source", "page_number"],
            top=1000,
        )
    )
    indexed = len(hits)
    checks.append(
        {
            "check": "chunk_count",
            "passed": indexed == expected_chunks,
            "detail": {"expected": expected_chunks, "found": indexed},
        }
    )

    empty = [h["id"] for h in hits if not (h.get("content") or "").strip()]
    checks.append(
        {"check": "content_present", "passed": not empty, "detail": {"empty_chunks": empty[:5]}}
    )

    missing_meta = [
        h["id"] for h in hits if not h.get("source") or h.get("page_number") is None
    ]
    checks.append(
        {
            "check": "citation_metadata",
            "passed": not missing_meta,
            "detail": {"missing": missing_meta[:5]},
        }
    )

    # Vectors are not retrievable, so the only honest way to prove they were
    # stored is to search with one.
    probe = probe_query or (hits[0]["content"][:200] if hits else "password reset policy")
    try:
        probe_vector = embed([probe])[0]
        vector_check = azure_search.validate_vector_search(probe_vector)
    except Exception as exc:  # noqa: BLE001
        vector_check = {"passed": False, "reason": f"{type(exc).__name__}: {exc}"}

    checks.append({"check": "vector_search", "passed": vector_check.get("passed"), "detail": vector_check})

    status = "ready" if all(c["passed"] for c in checks) else "failed"
    return _validation_result(document_id, indexed, checks, status)


def _validation_result(
    document_id: str, indexed: int, checks: List[Dict[str, Any]], status: str
) -> Dict[str, Any]:
    failed = [c["check"] for c in checks if not c["passed"]]
    log.info(
        "[validate] document_id=%s status=%s indexed=%d failed_checks=%s",
        document_id,
        status,
        indexed,
        failed or "none",
    )
    return {
        "status": status,
        "document_id": document_id,
        "indexed_chunks": indexed,
        "index_name": config.AZURE_SEARCH_INDEX,
        "search_test": "passed" if not failed and status == "ready" else "failed",
        "failed_checks": failed,
        "checks": checks,
    }
