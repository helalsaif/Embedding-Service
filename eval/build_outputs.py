from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from eval.common.client import EmbeddingClient
from eval.common.config import load_config
from eval.quality.build_dataset import sha256_of_file


def _pkg_version(import_name: str) -> str:
    try:
        module = __import__(import_name)
        return str(getattr(module, "__version__", "unknown"))
    except Exception:
        return "unavailable"


def _git_sha() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "HEAD"], text=True)
            .strip()
        )
    except Exception:
        return "unknown"


def _service_image_id(service_name: str) -> str:
    try:
        output = subprocess.check_output(
            ["docker", "compose", "images", service_name, "--quiet"], text=True
        ).strip()
        return output or "unknown"
    except Exception:
        return "unknown"


def _render_markdown_table(df: pd.DataFrame, columns: list[str]) -> str:
    if df.empty:
        return "_No rows._"
    subset = df[columns].copy()
    for col in subset.columns:
        if subset[col].dtype.kind in {"f"}:
            subset[col] = subset[col].map(lambda x: f"{x:.4f}" if pd.notna(x) else "")
    try:
        return subset.to_markdown(index=False)
    except ImportError:
        # Fallback when optional 'tabulate' is unavailable.
        headers = [str(col) for col in subset.columns]
        rows = subset.astype("string").fillna("").values.tolist()
        sep = "| " + " | ".join(["---"] * len(headers)) + " |"
        out = [
            "| " + " | ".join(headers) + " |",
            sep,
        ]
        for row in rows:
            out.append("| " + " | ".join(str(cell) for cell in row) + " |")
        return "\n".join(out)


def _load_baselines(path: Path) -> pd.DataFrame:
    """Flatten eval/baselines.yaml into one row per (model, dataset, metric, source)."""
    if not path.exists():
        return pd.DataFrame()
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    rows: list[dict[str, Any]] = []
    for entry in payload.get("baselines", []):
        source = entry.get("source", {})
        rows.append(
            {
                "model": str(entry["model"]),
                "dataset": str(entry["dataset"]),
                "metric": str(entry["metric"]),
                "published": float(entry["value"]),
                "source_name": str(source.get("name", "unknown")),
                "table_ref": str(source.get("table_ref", "")),
                "citation": str(source.get("citation", "")),
                "url": str(source.get("url", "")),
                "retrieved": str(source.get("retrieved", "")),
            }
        )
    return pd.DataFrame(rows)


def _build_published_section(
    quality_df: pd.DataFrame,
    baselines_df: pd.DataFrame,
    primary_dataset: str,
) -> list[str]:
    header = "## Measured vs published (SciFact benchmark)"
    if baselines_df.empty or quality_df.empty or "nDCG@10" not in quality_df.columns:
        return [header, "_No baselines or quality results available._", ""]

    published = baselines_df[
        (baselines_df["dataset"] == primary_dataset) & (baselines_df["metric"] == "nDCG@10")
    ]
    measured = quality_df[quality_df["dataset"] == primary_dataset][["model", "nDCG@10"]].rename(
        columns={"nDCG@10": "measured"}
    )
    merged = published.merge(measured, on="model", how="left")
    if merged.empty:
        return [header, "_No baselines match the primary dataset._", ""]
    merged["delta"] = merged["measured"] - merged["published"]
    merged = merged.rename(columns={"source_name": "source"}).sort_values(["model", "source"])

    citation_lines: list[str] = []
    cited = merged[["citation", "url"]].drop_duplicates()
    for _, row in cited.iterrows():
        if not row["citation"]:
            continue
        line = f"- {row['citation']}"
        if row["url"]:
            line += f" {row['url']}"
        citation_lines.append(line)
    if citation_lines:
        citation_lines = ["Sources:", *citation_lines, ""]

    methodology = (
        "Methodology: corpus documents are embedded as `(title + \" \" + text).strip()` per the "
        "BEIR/MTEB convention, retrieved by cosine similarity, and scored with metrics "
        "cross-validated against pytrec_eval (see `quality/validation_report.json`). "
        "Published values come from the cited sources at the recorded retrieval dates and were "
        "produced by the reference implementations, so small deltas (typically < ±0.02 nDCG) from "
        "library-version and tie-breaking differences are expected. "
        "Recall@k is reported for internal comparison only and is not benchmarked against the "
        "literature because recall definitions (capped vs uncapped) vary across sources."
    )
    return [
        header,
        _render_markdown_table(
            merged,
            ["model", "metric", "measured", "published", "delta", "source", "table_ref", "retrieved"],
        ),
        "",
        *citation_lines,
        methodology,
        "",
    ]


def _build_comparison_md(
    perf_df: pd.DataFrame,
    quality_df: pd.DataFrame,
    primary_dataset: str,
    baselines_df: pd.DataFrame,
) -> str:
    quality_cols = ["dataset", "model", "dims", "recall@1", "recall@5", "recall@10", "nDCG@10"]
    for col in quality_cols:
        if col not in quality_df.columns:
            quality_df[col] = pd.NA

    perf_cold = perf_df[perf_df["cache_mode"] == "cold"].copy()
    if not perf_cold.empty:
        perf_cold = perf_cold.sort_values(["model", "client_rps", "client_latency_ms_p95"], ascending=[True, False, True])
        perf_highlight = perf_cold.groupby("model", as_index=False).head(1)
    else:
        perf_highlight = perf_cold

    perf_cols = [
        "model",
        "users",
        "client_rps",
        "client_latency_ms_p95",
        "server_latency_ms_p95",
        "failure_rate",
        "cache_hit_rate",
    ]
    for col in perf_cols:
        if col not in perf_highlight.columns:
            perf_highlight[col] = pd.NA

    run_health_cols = [
        "model",
        "cache_mode",
        "users",
        "measured_exit_code",
        "failure_rate",
        "stats_status",
    ]
    for col in run_health_cols:
        if col not in perf_df.columns:
            perf_df[col] = pd.NA

    run_health = perf_df.copy()
    if "measured_exit_code" in run_health.columns:
        measured_nonzero = pd.to_numeric(run_health["measured_exit_code"], errors="coerce").fillna(0) != 0
    else:
        measured_nonzero = pd.Series(False, index=run_health.index)
    if "failure_rate" in run_health.columns:
        failure_nonzero = pd.to_numeric(run_health["failure_rate"], errors="coerce").fillna(0.0) > 0.0
    else:
        failure_nonzero = pd.Series(False, index=run_health.index)
    run_health = run_health[measured_nonzero | failure_nonzero].sort_values(
        ["model", "cache_mode", "users"]
    )

    primary_quality = quality_df[quality_df["dataset"] == primary_dataset].copy()

    lines = [
        "# Evaluation Comparison",
        "",
        "## Quality (primary dataset)",
        _render_markdown_table(primary_quality, quality_cols),
        "",
        *_build_published_section(quality_df, baselines_df, primary_dataset),
        "## Performance highlights (cold path ceiling proxy)",
        _render_markdown_table(perf_highlight, perf_cols),
        "",
        "## Run health (non-zero exits or request failures)",
        _render_markdown_table(run_health, run_health_cols),
        "",
        "Client-side latency and throughput are measured by Locust. "
        "Server-side `latency_ms` comes from service request logs and captures cache lookup + encode only. "
        "These are reported side by side and are never merged into a single latency figure.",
        "",
        "Cost note: out of scope in this harness; models run locally on CPU and do not incur external API billing.",
    ]
    return "\n".join(lines) + "\n"


def build_outputs(
    config_path: Path,
    perf_csv: Path,
    quality_csv: Path,
    comparison_md: Path,
    manifest_json: Path,
    baselines_yaml: Path,
) -> None:
    config = load_config(config_path)
    perf_df = pd.read_csv(perf_csv) if perf_csv.exists() else pd.DataFrame()
    quality_df = pd.read_csv(quality_csv) if quality_csv.exists() else pd.DataFrame()
    baselines_df = _load_baselines(baselines_yaml)

    base_url = os.getenv("EVAL_BASE_URL", str(config.get("base_url", "http://localhost:8000")))
    timeout_cfg = config["timeouts"]
    client = EmbeddingClient(
        base_url=base_url,
        connect_timeout=float(timeout_cfg["connect_seconds"]),
        read_timeout=float(timeout_cfg["read_seconds"]),
    )
    try:
        models = client.models()
    finally:
        client.close()

    comparison_md.parent.mkdir(parents=True, exist_ok=True)
    comparison_md.write_text(
        _build_comparison_md(
            perf_df=perf_df,
            quality_df=quality_df,
            primary_dataset=str(config["quality"]["primary_dataset"]),
            baselines_df=baselines_df,
        ),
        encoding="utf-8",
    )

    dataset_records: list[dict[str, Any]] = []
    if not quality_df.empty:
        for dataset_name, subset in quality_df.groupby("dataset"):
            sha = str(subset["dataset_sha256"].iloc[0]) if "dataset_sha256" in subset.columns else "unknown"
            dataset_records.append(
                {
                    "name": str(dataset_name),
                    "sha256": sha,
                    "queries": int(subset["queries"].iloc[0]) if "queries" in subset.columns else None,
                    "corpus": int(subset["corpus"].iloc[0]) if "corpus" in subset.columns else None,
                }
            )

    text_protocol = "unknown"
    if not quality_df.empty and "text_protocol" in quality_df.columns:
        text_protocol = str(quality_df["text_protocol"].iloc[0])

    service_name = str(config["perf"]["service_name"])
    manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "base_url": base_url,
        "text_protocol": text_protocol,
        "baselines_file": {
            "path": str(baselines_yaml),
            "sha256": sha256_of_file(baselines_yaml) if baselines_yaml.exists() else "missing",
        },
        "models": [{"name": m.name, "dims": m.dims, "description": m.description} for m in models],
        "config": {
            "k_values": config["quality"]["k_values"],
            "concurrency_levels": config["perf"]["concurrency_levels"],
            "run_seconds": config["perf"]["run_seconds"],
            "warmup_seconds": config["perf"]["warmup_seconds"],
            "seed": config["seed"],
        },
        "datasets": dataset_records,
        "runtime": {
            "git_sha": _git_sha(),
            "service_name": service_name,
            "service_image_id": _service_image_id(service_name),
            "python": platform.python_version(),
            "numpy": _pkg_version("numpy"),
            "pandas": _pkg_version("pandas"),
            "torch": _pkg_version("torch"),
            "sentence_transformers": _pkg_version("sentence_transformers"),
            "locust": _pkg_version("locust"),
        },
    }

    manifest_json.parent.mkdir(parents=True, exist_ok=True)
    manifest_json.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {comparison_md}")
    print(f"Wrote {manifest_json}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build final evaluation outputs.")
    parser.add_argument("--config", default="eval/config.yaml", type=Path)
    parser.add_argument("--perf-csv", default="eval/results/perf/perf_summary.csv", type=Path)
    parser.add_argument("--quality-csv", default="eval/results/quality/quality_summary.csv", type=Path)
    parser.add_argument("--comparison-md", default="eval/results/comparison.md", type=Path)
    parser.add_argument("--manifest-json", default="eval/results/run_manifest.json", type=Path)
    parser.add_argument("--baselines", default="eval/baselines.yaml", type=Path)
    args = parser.parse_args()

    build_outputs(
        config_path=args.config,
        perf_csv=args.perf_csv,
        quality_csv=args.quality_csv,
        comparison_md=args.comparison_md,
        manifest_json=args.manifest_json,
        baselines_yaml=args.baselines,
    )


if __name__ == "__main__":
    main()
