#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG_PATH="${1:-$ROOT_DIR/eval/config.yaml}"
cd "$ROOT_DIR"

eval "$(
  uv run python - "$CONFIG_PATH" <<'PY'
import shlex
import sys
from pathlib import Path

import yaml

cfg = yaml.safe_load(Path(sys.argv[1]).read_text(encoding="utf-8"))
pairs = {
    "BASE_URL": str(cfg["base_url"]),
    "MODELS": " ".join(str(x) for x in cfg["models"]),
    "PERF_RESULTS_DIR": str(cfg["perf"]["results_dir"]),
    "QUALITY_RESULTS_DIR": str(cfg["quality"]["results_dir"]),
    "ENABLE_PLOTS": "1" if bool(cfg["quality"].get("enable_plots", False)) else "0",
}
for k, v in pairs.items():
    print(f"{k}={shlex.quote(v)}")
PY
)"

if [[ -n "${EVAL_BASE_URL:-}" ]]; then
  BASE_URL="$EVAL_BASE_URL"
fi

mkdir -p "$PERF_RESULTS_DIR" "$QUALITY_RESULTS_DIR"

echo "Building datasets..."
uv run python eval/quality/build_dataset.py --config "$CONFIG_PATH"

echo "Running readiness checks against $BASE_URL..."
EVAL_BASE_URL="$BASE_URL" uv run python - "$CONFIG_PATH" <<'PY'
import os
import sys

from eval.common.client import EmbeddingClient
from eval.common.config import load_config

cfg = load_config(sys.argv[1])
client = EmbeddingClient(
    base_url=os.environ["EVAL_BASE_URL"],
    connect_timeout=float(cfg["timeouts"]["connect_seconds"]),
    read_timeout=float(cfg["timeouts"]["read_seconds"]),
)
try:
    health = client.health()
    if health.get("status") != "ok":
        raise RuntimeError(f"Healthcheck failed: {health}")
    model_dims = client.validate_models([str(x) for x in cfg["models"]])
finally:
    client.close()
print(f"Health ok. Models: {model_dims}")
PY

echo "Running performance sweep..."
bash eval/perf/run_perf.sh "$CONFIG_PATH"

echo "Summarizing performance..."
uv run python eval/perf/summarize_perf.py \
  --index-file "$PERF_RESULTS_DIR/run_index.csv" \
  --output-csv "$PERF_RESULTS_DIR/perf_summary.csv"

echo "Running quality evaluation..."
QUALITY_ARGS=(--config "$CONFIG_PATH" --output-csv "$QUALITY_RESULTS_DIR/quality_summary.csv")
if [[ "$ENABLE_PLOTS" == "1" ]]; then
  QUALITY_ARGS+=(--plots)
fi
EVAL_BASE_URL="$BASE_URL" uv run python eval/quality/run_quality.py "${QUALITY_ARGS[@]}"

echo "Building comparison + manifest..."
EVAL_BASE_URL="$BASE_URL" uv run python eval/build_outputs.py \
  --config "$CONFIG_PATH" \
  --perf-csv "$PERF_RESULTS_DIR/perf_summary.csv" \
  --quality-csv "$QUALITY_RESULTS_DIR/quality_summary.csv" \
  --comparison-md "eval/results/comparison.md" \
  --manifest-json "eval/results/run_manifest.json" \
  --baselines "eval/baselines.yaml"

echo "Done."
echo "Perf summary: $PERF_RESULTS_DIR/perf_summary.csv"
echo "Quality summary: $QUALITY_RESULTS_DIR/quality_summary.csv"
echo "Comparison: eval/results/comparison.md"
echo "Manifest: eval/results/run_manifest.json"
