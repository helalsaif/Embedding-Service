from sentence_transformers import SentenceTransformer

from app.models.base import EmbeddingModel, InputType


class SentenceTransformerModel(EmbeddingModel):
    def __init__(
        self,
        name: str,
        hf_model_id: str,
        description: str,
        query_prefix: str = "",
        passage_prefix: str = "",
    ) -> None:
        self._name = name
        self._description = description
        self._query_prefix = query_prefix
        self._passage_prefix = passage_prefix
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

    @property
    def query_prefix(self) -> str:
        return self._query_prefix

    @property
    def passage_prefix(self) -> str:
        return self._passage_prefix

    def embed(self, text: str, input_type: InputType | None = None) -> list[float]:
        # Disable tqdm progress output during request handling. Under concurrent
        # load this avoids progress-bar races that can surface as server errors
        # and lets perf tests measure model throughput itself.
        vector = self._model.encode(
            self.prepare(text, input_type),
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return vector.tolist()
