from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REQUEST_COLUMNS = (
    "timestamp",
    "model_name",
    "text_len",
    "latency_ms",
    "cache_hit",
)


# `docker compose logs` prefixes every line with the container name and a pipe,
# e.g. "embedding-service-1  | {...}". Logs captured before run_perf.sh passed
# --no-log-prefix carry this prefix, so strip it before JSON decoding.
_COMPOSE_PREFIX = re.compile(r"^\S+\s*\|\s?")


def _strip_compose_prefix(line: str) -> str:
    if line.lstrip().startswith("{"):
        return line
    return _COMPOSE_PREFIX.sub("", line, count=1)


def _coerce_request_row(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "timestamp": str(payload["timestamp"]),
        "model_name": str(payload["model_name"]),
        "text_len": int(payload["text_len"]),
        "latency_ms": float(payload["latency_ms"]),
        "cache_hit": bool(payload["cache_hit"]),
    }


def parse_request_logs(log_path: str | Path) -> pd.DataFrame:
    """
    Parse JSON-lines service logs and return request rows with the fixed schema:
    {timestamp, model_name, text_len, latency_ms, cache_hit}.
    """

    rows: list[dict[str, Any]] = []
    path = Path(log_path)
    if not path.exists():
        return pd.DataFrame(columns=REQUEST_COLUMNS)

    for line in path.read_text(encoding="utf-8").splitlines():
        line = _strip_compose_prefix(line)
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(payload, dict):
            continue
        if not all(column in payload for column in REQUEST_COLUMNS):
            continue
        rows.append(_coerce_request_row(payload))

    df = pd.DataFrame(rows, columns=REQUEST_COLUMNS)
    if not df.empty:
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
        df = df.dropna(subset=["timestamp"])
    return df


def summarize_server_latency(df: pd.DataFrame) -> dict[str, float]:
    if df.empty:
        return {
            "server_latency_ms_p50": float("nan"),
            "server_latency_ms_p95": float("nan"),
            "cache_hit_rate": float("nan"),
            "server_request_count": 0.0,
        }
    latency = df["latency_ms"].to_numpy(dtype=float)
    cache_hit = df["cache_hit"].astype(float).to_numpy(dtype=float)
    return {
        "server_latency_ms_p50": float(np.percentile(latency, 50)),
        "server_latency_ms_p95": float(np.percentile(latency, 95)),
        "cache_hit_rate": float(np.mean(cache_hit)),
        "server_request_count": float(len(df)),
    }
