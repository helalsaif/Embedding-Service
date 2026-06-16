from pydantic import BaseModel


class EmbedRequest(BaseModel):
    text: str
    model_name: str


class EmbedResponse(BaseModel):
    vector: list[float]
    model_name: str
    dims: int
    cached: bool


class ModelInfo(BaseModel):
    name: str
    dims: int
    description: str


class HealthResponse(BaseModel):
    status: str
    models_loaded: int
