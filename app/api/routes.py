import logging
import math
import time

from fastapi import APIRouter, HTTPException

from app.cache.base import make_key
from app.cache.memory import InMemoryCache
from app.config import settings
from app.logging_config import REQUEST_LOGGER_NAME
from app.models.registry import build_registry
from app.schemas import (
    CompareRequest,
    CompareResponse,
    EmbedRequest,
    EmbedResponse,
    HealthResponse,
    ModelInfo,
)

router = APIRouter()
registry = build_registry()
cache = InMemoryCache(maxsize=settings.cache_maxsize)
request_logger = logging.getLogger(REQUEST_LOGGER_NAME)


def _cosine_similarity(vector_a: list[float], vector_b: list[float]) -> float:
    dot = sum(a * b for a, b in zip(vector_a, vector_b))
    norm_a = math.sqrt(sum(a * a for a in vector_a))
    norm_b = math.sqrt(sum(b * b for b in vector_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


@router.post("/embed", response_model=EmbedResponse)
def embed(payload: EmbedRequest) -> EmbedResponse:
    model = registry.get(payload.model_name)
    if model is None:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown model_name '{payload.model_name}'. "
            f"Available: {[m.name for m in registry.list()]}.",
        )

    key = make_key(model.name, payload.text, payload.input_type)

    start = time.perf_counter()
    vector = cache.get(key)
    cache_hit = vector is not None
    if vector is None:
        vector = model.embed(payload.text, payload.input_type)
        cache.set(key, vector)
    latency_ms = (time.perf_counter() - start) * 1000

    request_logger.info(
        "embed",
        extra={
            "request_log": {
                "model_name": model.name,
                "text_len": len(payload.text),
                "latency_ms": round(latency_ms, 3),
                "cache_hit": cache_hit,
            }
        },
    )

    return EmbedResponse(
        vector=vector,
        model_name=model.name,
        dims=model.dims,
        cached=cache_hit,
    )


@router.post("/compare", response_model=CompareResponse)
def compare(payload: CompareRequest) -> CompareResponse:
    model = registry.get(payload.model_name)
    if model is None:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown model_name '{payload.model_name}'. "
            f"Available: {[m.name for m in registry.list()]}.",
        )

    key_a = make_key(model.name, payload.text_a)
    key_b = make_key(model.name, payload.text_b)

    start = time.perf_counter()

    vector_a = cache.get(key_a)
    cached_a = vector_a is not None
    if vector_a is None:
        vector_a = model.embed(payload.text_a)
        cache.set(key_a, vector_a)

    vector_b = cache.get(key_b)
    cached_b = vector_b is not None
    if vector_b is None:
        vector_b = model.embed(payload.text_b)
        cache.set(key_b, vector_b)

    cosine_similarity = _cosine_similarity(vector_a, vector_b)
    cosine_distance = 1.0 - cosine_similarity
    latency_ms = (time.perf_counter() - start) * 1000

    request_logger.info(
        "compare",
        extra={
            "request_log": {
                "model_name": model.name,
                "text_len": len(payload.text_a) + len(payload.text_b),
                "latency_ms": round(latency_ms, 3),
                "cache_hit": cached_a and cached_b,
            }
        },
    )

    return CompareResponse(
        cosine_similarity=cosine_similarity,
        cosine_distance=cosine_distance,
        model_name=model.name,
        dims=model.dims,
        cached_a=cached_a,
        cached_b=cached_b,
    )


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    # Liveness only: reports readiness without running any inference.
    return HealthResponse(status="ok", models_loaded=len(registry.list()))


@router.get("/models", response_model=list[ModelInfo])
def list_models() -> list[ModelInfo]:
    return [
        ModelInfo(
            name=m.name,
            dims=m.dims,
            description=m.description,
            query_prefix=m.query_prefix,
            passage_prefix=m.passage_prefix,
        )
        for m in registry.list()
    ]
