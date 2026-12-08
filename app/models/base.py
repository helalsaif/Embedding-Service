from abc import ABC, abstractmethod
from typing import Literal

InputType = Literal["query", "passage"]


class EmbeddingModel(ABC):
    @property
    @abstractmethod
    def name(self) -> str:
        raise NotImplementedError

    @property
    @abstractmethod
    def dims(self) -> int:
        raise NotImplementedError

    @property
    @abstractmethod
    def description(self) -> str:
        raise NotImplementedError

    @property
    def query_prefix(self) -> str:
        return ""

    @property
    def passage_prefix(self) -> str:
        return ""

    def prepare(self, text: str, input_type: InputType | None) -> str:
        """Apply the model's configured prefix for the declared input type."""
        if input_type == "query":
            return self.query_prefix + text
        if input_type == "passage":
            return self.passage_prefix + text
        return text

    @abstractmethod
    def embed(self, text: str, input_type: InputType | None = None) -> list[float]:
        raise NotImplementedError
