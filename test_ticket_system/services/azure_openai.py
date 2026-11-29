"""
services.azure_openai
=====================
THE ONLY AZURE DEPENDENCY IN THE PROJECT. Model inference, nothing else.

Two capabilities, two very different models, ONE deployment of each shared by
everything:

    chat_json()  -> gpt-4.1-mini. Used by all three agents.
    embed()      -> text-embedding-3-small. Used by ingestion and by search.

Sharing one deployment per model is deliberate: separate deployments per agent
would multiply quota management and cost for no benefit.

ENDPOINT FORMATS - why there is normalisation below
---------------------------------------------------
Microsoft Foundry and Azure OpenAI expose the same API at different hostnames,
and people paste them in inconsistent shapes:

    https://my-resource.openai.azure.com/          classic Azure OpenAI
    https://my-project.services.ai.azure.com/      Foundry AI Services
    https://my-project.services.ai.azure.com/openai        (already suffixed)
    https://my-project.services.ai.azure.com/openai/v1/    (v1 preview path)

The openai SDK appends `/openai/deployments/{deployment}/...` to whatever
azure_endpoint it is given. So a URL that ALREADY ends in /openai produces
.../openai/openai/deployments/... and a confusing 404. We strip that here so
any of the four forms above works.

TRANSIENT VS PERMANENT ERRORS
-----------------------------
classify_error() exists for the Durable retry policy. Retrying a 401 three
times just burns three round trips and still fails; retrying a 429 is exactly
the right thing to do. Activities use this to decide whether to raise (retry)
or return a structured failure (do not retry).
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional

from services import config

log = logging.getLogger("services.azure_openai")

_client: Optional[Any] = None


class ModelPermanentError(RuntimeError):
    """
    A failure that will NEVER succeed on retry.

    Bad key, missing deployment, malformed request. Raised so callers can
    distinguish it from a transient blip and avoid a pointless retry storm.
    """


class ModelTransientError(RuntimeError):
    """A failure that MIGHT succeed on retry - throttling, timeout, 5xx."""


def normalize_endpoint(endpoint: str) -> str:
    """
    Trim any /openai or /openai/v1 suffix and the trailing slash.

    The SDK adds the /openai path itself. Leaving it on produces a doubled
    path and a 404 that looks like a missing deployment.
    """
    cleaned = (endpoint or "").strip().rstrip("/")
    for suffix in ("/openai/v1", "/openai"):
        if cleaned.lower().endswith(suffix):
            cleaned = cleaned[: -len(suffix)]
            log.info("[azure_openai] trimmed %r from endpoint", suffix)
    return cleaned


def get_client():
    """
    Build the Azure OpenAI client once per process and reuse it.

    Lazy on purpose: building it at import time would turn a missing key into
    an unhelpful "worker failed to start" instead of a clear error at the step
    that needed it.
    """
    global _client
    if _client is None:
        from openai import AzureOpenAI

        config.require(
            AZURE_ENDPOINT=config.AZURE_ENDPOINT,
            AZURE_API_KEY=config.AZURE_API_KEY,
        )
        endpoint = normalize_endpoint(config.AZURE_ENDPOINT)
        _client = AzureOpenAI(
            azure_endpoint=endpoint,
            api_key=config.AZURE_API_KEY,
            api_version=config.AZURE_API_VERSION,
        )
        log.info(
            "[azure_openai] client ready | endpoint=%s chat=%s embed=%s",
            endpoint,
            config.CHAT_MODEL,
            config.EMBEDDING_MODEL,
        )
    return _client


def classify_error(exc: BaseException) -> str:
    """
    Decide whether an exception is worth retrying.

    Returns "transient" or "permanent".

    PERMANENT - retrying cannot help:
        401 invalid credentials      403 authorization failure
        400 malformed request        404 deployment/model not found
    TRANSIENT - retrying probably helps:
        408 timeout   429 throttled   500/502/503/504 upstream trouble
        connection errors

    Anything unrecognised is treated as transient: a spurious retry is cheaper
    than a workflow that dies on a blip.
    """
    import openai

    if isinstance(
        exc,
        (
            openai.AuthenticationError,
            openai.PermissionDeniedError,
            openai.NotFoundError,
            openai.BadRequestError,
            openai.UnprocessableEntityError,
        ),
    ):
        return "permanent"

    if isinstance(
        exc,
        (
            openai.RateLimitError,
            openai.APITimeoutError,
            openai.APIConnectionError,
            openai.InternalServerError,
        ),
    ):
        return "transient"

    status = getattr(exc, "status_code", None) or getattr(exc, "http_status", None)
    if status in (400, 401, 403, 404, 422):
        return "permanent"
    if status in (408, 409, 429, 500, 502, 503, 504):
        return "transient"

    return "transient"


def _wrap(exc: BaseException, what: str) -> RuntimeError:
    """Turn an SDK exception into our own transient/permanent type."""
    kind = classify_error(exc)
    message = f"{what} failed ({type(exc).__name__}): {exc}"
    if kind == "permanent":
        log.error("[azure_openai] PERMANENT %s", message)
        return ModelPermanentError(message)
    log.warning("[azure_openai] transient %s", message)
    return ModelTransientError(message)


def chat_json(
    system_prompt: str,
    user_prompt: str,
    max_tokens: int = 900,
    temperature: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Call the chat model and parse the reply as JSON.

    response_format={"type": "json_object"} tells the model its ENTIRE reply
    must be one valid JSON object. That is what makes json.loads() safe here,
    instead of fragile string parsing around prose.

    Raises ModelPermanentError or ModelTransientError so the caller can decide
    whether a Durable retry is worth attempting.
    """
    client = get_client()

    try:
        response = client.chat.completions.create(
            model=config.CHAT_MODEL,  # in Azure this is the DEPLOYMENT name
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=config.CHAT_TEMPERATURE if temperature is None else temperature,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
        )
    except Exception as exc:  # noqa: BLE001 - re-raised as our own types
        raise _wrap(exc, f"Chat completion ({config.CHAT_MODEL})") from exc

    if response.usage:
        log.info(
            "[chat] model=%s prompt=%d completion=%d total=%d",
            config.CHAT_MODEL,
            response.usage.prompt_tokens,
            response.usage.completion_tokens,
            response.usage.total_tokens,
        )

    raw = response.choices[0].message.content or "{}"
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        # The model broke its own contract. Retrying MIGHT help (it is
        # sampling), so this is transient rather than permanent.
        raise ModelTransientError(
            f"Model returned invalid JSON: {exc}. First 200 chars: {raw[:200]!r}"
        ) from exc


def embed(texts: List[str], validate_dimensions: bool = True) -> List[List[float]]:
    """
    Turn a list of strings into vectors, in ONE API call.

    The response preserves order, so vectors[i] belongs to texts[i] - both KB
    ingestion and query-time search depend on that.

    Every vector is checked against EMBEDDING_DIMENSIONS. A mismatch is a
    PERMANENT configuration error: Azure AI Search declares the dimension on
    content_vector and will reject wrongly-sized vectors, so failing here with
    a clear message beats a confusing 400 from the search service later.

    CRITICAL: the model used at query time must be the SAME one used at
    ingestion time. Vectors from two different models are coordinates in two
    different spaces, and the distance between them is arithmetic noise.
    """
    if not texts:
        return []

    client = get_client()

    try:
        response = client.embeddings.create(model=config.EMBEDDING_MODEL, input=texts)
    except Exception as exc:  # noqa: BLE001
        raise _wrap(exc, f"Embedding ({config.EMBEDDING_MODEL})") from exc

    vectors = [item.embedding for item in response.data]

    if len(vectors) != len(texts):
        raise ModelPermanentError(
            f"Embedding returned {len(vectors)} vectors for {len(texts)} inputs - "
            f"order cannot be trusted."
        )

    if validate_dimensions:
        for i, vector in enumerate(vectors):
            if len(vector) != config.EMBEDDING_DIMENSIONS:
                raise ModelPermanentError(
                    f"Embedding {i} has {len(vector)} dimensions but "
                    f"EMBEDDING_DIMENSIONS={config.EMBEDDING_DIMENSIONS}. "
                    f"Model {config.EMBEDDING_MODEL!r} does not match the Azure AI "
                    f"Search index schema. Fix the setting and re-create the index."
                )

    if response.usage:
        log.info(
            "[embed] %d text(s) -> %d vector(s) of %d dims, %d tokens",
            len(texts),
            len(vectors),
            len(vectors[0]) if vectors else 0,
            response.usage.total_tokens,
        )
    return vectors


def embed_batched(texts: List[str], batch_size: int = None) -> List[List[float]]:
    """
    Embed an arbitrary number of texts, in bounded batches.

    Used by KB ingestion. Order across batches is preserved, so vectors[i]
    still belongs to texts[i].
    """
    size = batch_size or config.EMBED_BATCH_SIZE
    vectors: List[List[float]] = []
    for start in range(0, len(texts), size):
        vectors.extend(embed(texts[start : start + size]))
    return vectors


def embed_one(text: str) -> List[float]:
    """Embed a single string."""
    return embed([text])[0]
