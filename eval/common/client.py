from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


@dataclass(frozen=True)
class ModelInfo:
    name: str
    dims: int
    description: str
    query_prefix: str = ""
    passage_prefix: str = ""


@dataclass(frozen=True)
class EmbedResult:
    vector: list[float]
    model_name: str
    dims: int
    cached: bool


class EmbeddingClient:
    """Thin HTTP client wrapper around /health, /models, and /embed."""

    def __init__(
        self,
        base_url: str,
        connect_timeout: float = 5.0,
        read_timeout: float = 120.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = (connect_timeout, read_timeout)
        self.session = requests.Session()

        retries = Retry(
            total=3,
            connect=3,
            backoff_factor=0.2,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=frozenset({"GET", "POST"}),
        )
        adapter = HTTPAdapter(max_retries=retries, pool_connections=50, pool_maxsize=50)
        self.session.mount("http://", adapter)
        self.session.mount("https://", adapter)

    def close(self) -> None:
        self.session.close()

    def health(self) -> dict[str, Any]:
        response = self.session.get(f"{self.base_url}/health", timeout=self.timeout)
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict):
            raise ValueError("Unexpected /health response type.")
        return payload

    def models(self) -> list[ModelInfo]:
        response = self.session.get(f"{self.base_url}/models", timeout=self.timeout)
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, list):
            raise ValueError("Unexpected /models response type.")
        models: list[ModelInfo] = []
        for item in payload:
            if not isinstance(item, dict):
                raise ValueError("Unexpected /models item type.")
            models.append(
                ModelInfo(
                    name=str(item["name"]),
                    dims=int(item["dims"]),
                    description=str(item.get("description", "")),
                    query_prefix=str(item.get("query_prefix", "")),
                    passage_prefix=str(item.get("passage_prefix", "")),
                )
            )
        return models

    def validate_models(self, expected_models: list[str]) -> dict[str, int]:
        available = {m.name: m.dims for m in self.models()}
        missing = [name for name in expected_models if name not in available]
        if missing:
            raise ValueError(f"Missing expected models from /models: {missing}")
        return {name: available[name] for name in expected_models}

    def embed(self, model_name: str, text: str, input_type: str | None = None) -> EmbedResult:
        body: dict[str, Any] = {"model_name": model_name, "text": text}
        if input_type is not None:
            body["input_type"] = input_type
        response = self.session.post(
            f"{self.base_url}/embed",
            json=body,
            timeout=self.timeout,
        )
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict):
            raise ValueError("Unexpected /embed response type.")
        vector = payload.get("vector")
        if not isinstance(vector, list):
            raise ValueError("Unexpected /embed vector type.")
        return EmbedResult(
            vector=[float(x) for x in vector],
            model_name=str(payload["model_name"]),
            dims=int(payload["dims"]),
            cached=bool(payload["cached"]),
        )
