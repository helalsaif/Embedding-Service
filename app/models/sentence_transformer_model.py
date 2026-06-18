from sentence_transformers import SentenceTransformer

from app.models.base import EmbeddingModel


class SentenceTransformerModel(EmbeddingModel):
    def __init__(
        self,
        name: str,
        hf_model_id: str,
        description: str,
    ) -> None:
        self._name = name
        self._description = description
        self._model = SentenceTransformer(hf_model_id)
        self._dims = int(self._model.get_embedding_dimension())

    @property
    def name(self) -> str:
        return self._name

    @property
    def dims(self) -> int:
        return self._dims

    @property
    def description(self) -> str:
        return self._description

    def embed(self, text: str) -> list[float]:
        # Disable tqdm progress output during request handling. Under concurrent
        # load this avoids progress-bar races that can surface as server errors
        # and lets perf tests measure model throughput itself.
        vector = self._model.encode(
            text,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return vector.tolist()
