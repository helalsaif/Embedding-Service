from fastapi import APIRouter, HTTPException

from app.models.registry import build_registry
from app.schemas import EmbedRequest, EmbedResponse, ModelInfo

router = APIRouter()
registry = build_registry()


@router.post("/embed", response_model=EmbedResponse)
def embed(payload: EmbedRequest) -> EmbedResponse:
    model = registry.get(payload.model_name)
    if model is None:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown model_name '{payload.model_name}'. "
            f"Available: {[m.name for m in registry.list()]}.",
        )
    vector = model.embed(payload.text)
    return EmbedResponse(
        vector=vector,
        model_name=model.name,
        dims=model.dims,
        cached=False,
    )


@router.get("/models", response_model=list[ModelInfo])
def list_models() -> list[ModelInfo]:
    return [
        ModelInfo(name=m.name, dims=m.dims, description=m.description)
        for m in registry.list()
    ]
