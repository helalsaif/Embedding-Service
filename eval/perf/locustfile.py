from __future__ import annotations

import itertools
import os
import random
from dataclasses import dataclass

from locust import HttpUser, task


def _read_env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    return int(value)


@dataclass(frozen=True)
class LocustConfig:
    model_name: str
    cache_mode: str
    text_length: int
    warm_pool_size: int
    seed: int


def load_config() -> LocustConfig:
    cache_mode = os.getenv("EVAL_CACHE_MODE", "cold").strip().lower()
    if cache_mode not in {"cold", "warm"}:
        raise ValueError("EVAL_CACHE_MODE must be 'cold' or 'warm'.")
    model_name = os.getenv("EVAL_MODEL", "minilm").strip()
    if not model_name:
        raise ValueError("EVAL_MODEL must not be empty.")
    return LocustConfig(
        model_name=model_name,
        cache_mode=cache_mode,
        text_length=_read_env_int("EVAL_TEXT_LENGTH", 256),
        warm_pool_size=_read_env_int("EVAL_WARM_POOL_SIZE", 64),
        seed=_read_env_int("EVAL_SEED", 20260618),
    )


CONFIG = load_config()
COUNTER = itertools.count()


def _truncate_or_pad(text: str, text_length: int) -> str:
    if len(text) == text_length:
        return text
    if len(text) > text_length:
        return text[:text_length]
    return (text + " " * text_length)[:text_length]


def _build_warm_texts(pool_size: int, text_length: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    texts: list[str] = []
    for idx in range(pool_size):
        noise = "".join(rng.choice("abcdefghijklmnopqrstuvwxyz0123456789") for _ in range(16))
        text = (
            f"warm-cache sample text id={idx} noise={noise} "
            "for deterministic repeated embedding benchmark."
        )
        texts.append(_truncate_or_pad(text, text_length))
    return texts


WARM_TEXTS = _build_warm_texts(CONFIG.warm_pool_size, CONFIG.text_length, CONFIG.seed)


class EmbedUser(HttpUser):
    wait_time = lambda self: 0.0

    def on_start(self) -> None:
        # Seed each user stream to keep warm text selection deterministic enough
        # for repeated runs while still varying the pool access pattern.
        self._rng = random.Random(CONFIG.seed + id(self))

    def _build_payload(self) -> dict[str, str]:
        if CONFIG.cache_mode == "warm":
            text = self._rng.choice(WARM_TEXTS)
        else:
            req_id = next(COUNTER)
            text = _truncate_or_pad(
                (
                    f"cold-cache unique text request_id={req_id} "
                    f"user={id(self)} model={CONFIG.model_name}"
                ),
                CONFIG.text_length,
            )
        return {"model_name": CONFIG.model_name, "text": text}

    @task
    def post_embed(self) -> None:
        payload = self._build_payload()
        with self.client.post(
            "/embed",
            json=payload,
            name="/embed",
            catch_response=True,
        ) as response:
            if response.status_code != 200:
                response.failure(f"Unexpected HTTP {response.status_code}")
