from pydantic import BaseModel


class EmbedRequest(BaseModel):
    text: str
    model_name: str


class EmbedResponse(BaseModel):
    vector: list[float]
    model_name: str
    dims: int
    cached: bool


class CompareRequest(BaseModel):
    text_a: str
    text_b: str
    model_name: str


class CompareResponse(BaseModel):
    cosine_similarity: float
    cosine_distance: float
    model_name: str
    dims: int
    cached_a: bool
    cached_b: bool


class ModelInfo(BaseModel):
    name: str
    dims: int
    description: str


class HealthResponse(BaseModel):
    status: str
    models_loaded: int
