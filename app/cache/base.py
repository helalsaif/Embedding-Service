import hashlib
from abc import ABC, abstractmethod


class Cache(ABC):
    @abstractmethod
    def get(self, key: str) -> list[float] | None:
        raise NotImplementedError

    @abstractmethod
    def set(self, key: str, vector: list[float]) -> None:
        raise NotImplementedError


def make_key(model_name: str, text: str, input_type: str | None = None) -> str:
    digest = hashlib.sha256()
    digest.update(model_name.encode("utf-8"))
    # Separator that cannot appear inside a UTF-8 model_name/text boundary,
    # so ("a", "bc") and ("ab", "c") never collide.
    digest.update(b"\x00")
    # The same text embeds differently as a query vs a passage for models with
    # prefixes, so the input type is part of the key.
    digest.update((input_type or "").encode("utf-8"))
    digest.update(b"\x00")
    digest.update(text.encode("utf-8"))
    return digest.hexdigest()
