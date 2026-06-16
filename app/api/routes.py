import logging
import time

from fastapi import APIRouter, HTTPException

from app.cache.base import make_key
from app.cache.memory import InMemoryCache
from app.config import settings
from app.logging_config import REQUEST_LOGGER_NAME
from app.models.registry import build_registry
from app.schemas import EmbedRequest, EmbedResponse, HealthResponse, ModelInfo

router = APIRouter()
registry = build_registry()
cache = InMemoryCache(maxsize=settings.cache_maxsize)
request_logger = logging.getLogger(REQUEST_LOGGER_NAME)


@router.post("/embed", response_model=EmbedResponse)
def embed(payload: EmbedRequest) -> EmbedResponse:
    model = registry.get(payload.model_name)
    if model is None:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown model_name '{payload.model_name}'. "
            f"Available: {[m.name for m in registry.list()]}.",
        )

    key = make_key(model.name, payload.text)

    start = time.perf_counter()
    vector = cache.get(key)
    cache_hit = vector is not None
    if vector is None:
        vector = model.embed(payload.text)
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


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    # Liveness only: reports readiness without running any inference.
    return HealthResponse(status="ok", models_loaded=len(registry.list()))


@router.get("/models", response_model=list[ModelInfo])
def list_models() -> list[ModelInfo]:
    return [
        ModelInfo(name=m.name, dims=m.dims, description=m.description)
        for m in registry.list()
    ]
