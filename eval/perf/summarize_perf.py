from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from eval.common.logparse import parse_request_logs, summarize_server_latency


def _read_metric(row: pd.Series, key: str) -> float:
    value = row.get(key, np.nan)
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _locust_embed_row(stats_path: Path) -> pd.Series:
    if not stats_path.exists():
        raise FileNotFoundError(f"Locust stats file does not exist: {stats_path}")
    df = pd.read_csv(stats_path)
    if "Name" not in df.columns:
        raise ValueError(f"Unexpected Locust stats schema in {stats_path}")
    candidates = df[df["Name"] == "/embed"]
    if candidates.empty:
        raise ValueError(f"Could not find /embed row in {stats_path}")
    return candidates.iloc[0]


def summarize_perf(index_file: Path, output_csv: Path) -> pd.DataFrame:
    runs = pd.read_csv(index_file)
    rows: list[dict[str, Any]] = []

    for run in runs.to_dict(orient="records"):
        prefix = Path(str(run["locust_prefix"]))
        stats_path = Path(f"{prefix}_stats.csv")
        warmup_exit_code = int(run.get("warmup_exit_code", 0))
        measured_exit_code = int(run.get("measured_exit_code", 0))
        stats_status = "ok"
        locust_row: pd.Series | None = None
        if stats_path.exists():
            try:
                locust_row = _locust_embed_row(stats_path)
            except Exception as exc:
                stats_status = f"stats_parse_error:{exc.__class__.__name__}"
        else:
            stats_status = "stats_missing"

        if locust_row is not None:
            request_count = _read_metric(locust_row, "Request Count")
            failure_count = _read_metric(locust_row, "Failure Count")
            failure_rate = float(failure_count / request_count) if request_count > 0 else float("nan")
            p50 = _read_metric(locust_row, "50%")
            p90 = _read_metric(locust_row, "90%")
            p95 = _read_metric(locust_row, "95%")
            p99 = _read_metric(locust_row, "99%")
            rps = _read_metric(locust_row, "Requests/s")
        else:
            request_count = float("nan")
            failure_count = float("nan")
            failure_rate = float("nan")
            p50 = float("nan")
            p90 = float("nan")
            p95 = float("nan")
            p99 = float("nan")
            rps = float("nan")

        server_df = parse_request_logs(str(run["log_file"]))
        server_df = server_df[server_df["model_name"] == str(run["model"])]
        server_stats = summarize_server_latency(server_df)

        rows.append(
            {
                "run_id": run["run_id"],
                "model": run["model"],
                "cache_mode": run["cache_mode"],
                "users": int(run["users"]),
                "run_seconds": int(run["run_seconds"]),
                "warmup_exit_code": warmup_exit_code,
                "measured_exit_code": measured_exit_code,
                "stats_status": stats_status,
                "client_request_count": request_count,
                "client_failure_count": failure_count,
                "client_latency_ms_p50": p50,
                "client_latency_ms_p90": p90,
                "client_latency_ms_p95": p95,
                "client_latency_ms_p99": p99,
                "client_rps": rps,
                "failure_rate": failure_rate,
                "server_latency_ms_p50": server_stats["server_latency_ms_p50"],
                "server_latency_ms_p95": server_stats["server_latency_ms_p95"],
                "cache_hit_rate": server_stats["cache_hit_rate"],
                "server_request_count": server_stats["server_request_count"],
                "start_ts": run["start_ts"],
                "end_ts": run["end_ts"],
            }
        )

    result = pd.DataFrame(rows).sort_values(["model", "cache_mode", "users"]).reset_index(drop=True)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_csv, index=False)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize performance sweep outputs.")
    parser.add_argument("--index-file", required=True, type=Path)
    parser.add_argument("--output-csv", required=True, type=Path)
    args = parser.parse_args()
    summarize_perf(index_file=args.index_file, output_csv=args.output_csv)
    print(f"Wrote performance summary to {args.output_csv}")


if __name__ == "__main__":
    main()
