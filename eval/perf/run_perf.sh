#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CONFIG_PATH="${1:-$ROOT_DIR/eval/config.yaml}"
cd "$ROOT_DIR"

eval "$(
  uv run python - "$CONFIG_PATH" <<'PY'
import json
import shlex
import sys
from pathlib import Path

import yaml

config_path = Path(sys.argv[1])
cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))

perf = cfg["perf"]
base_url = cfg["base_url"]
models = cfg["models"]
cache_modes = perf["cache_modes"]
levels = perf["concurrency_levels"]

pairs = {
    "BASE_URL": base_url,
    "MODELS": " ".join(models),
    "CACHE_MODES": " ".join(cache_modes),
    "CONCURRENCY_LEVELS": " ".join(str(x) for x in levels),
    "RUN_SECONDS": str(perf["run_seconds"]),
    "WARMUP_SECONDS": str(perf["warmup_seconds"]),
    "TEXT_LENGTH": str(perf["text_length"]),
    "WARM_POOL_SIZE": str(perf["warm_pool_size"]),
    "SERVICE_NAME": str(perf["service_name"]),
    "RESULTS_DIR": str(perf["results_dir"]),
    "SEED": str(cfg["seed"]),
}
for key, value in pairs.items():
    print(f"{key}={shlex.quote(value)}")
PY
)"

if [[ -n "${EVAL_BASE_URL:-}" ]]; then
  BASE_URL="$EVAL_BASE_URL"
fi

mkdir -p "$RESULTS_DIR/locust" "$RESULTS_DIR/logs"
INDEX_FILE="$RESULTS_DIR/run_index.csv"
echo "run_id,model,cache_mode,users,run_seconds,start_ts,end_ts,locust_prefix,log_file" > "$INDEX_FILE"

echo "Starting performance sweep against $BASE_URL"
echo "Models: $MODELS"
echo "Cache modes: $CACHE_MODES"
echo "Concurrency levels: $CONCURRENCY_LEVELS"

for model in $MODELS; do
  for cache_mode in $CACHE_MODES; do
    for users in $CONCURRENCY_LEVELS; do
      run_id="${model}_${cache_mode}_u${users}"
      prefix="$RESULTS_DIR/locust/${run_id}"
      log_file="$RESULTS_DIR/logs/${run_id}.log"
      spawn_rate="$users"
      if [[ "$spawn_rate" -lt 1 ]]; then
        spawn_rate=1
      fi

      echo "Running $run_id (warmup=${WARMUP_SECONDS}s, measure=${RUN_SECONDS}s)"

      if [[ "$WARMUP_SECONDS" -gt 0 ]]; then
        EVAL_MODEL="$model" \
        EVAL_CACHE_MODE="$cache_mode" \
        EVAL_TEXT_LENGTH="$TEXT_LENGTH" \
        EVAL_WARM_POOL_SIZE="$WARM_POOL_SIZE" \
        EVAL_SEED="$SEED" \
        uv run locust \
          -f eval/perf/locustfile.py \
          --headless \
          --host "$BASE_URL" \
          --users "$users" \
          --spawn-rate "$spawn_rate" \
          --run-time "${WARMUP_SECONDS}s" \
          --only-summary \
          > /dev/null 2>&1
      fi

      start_ts="$(date -u +"%Y-%m-%dT%H:%M:%SZ")"
      EVAL_MODEL="$model" \
      EVAL_CACHE_MODE="$cache_mode" \
      EVAL_TEXT_LENGTH="$TEXT_LENGTH" \
      EVAL_WARM_POOL_SIZE="$WARM_POOL_SIZE" \
      EVAL_SEED="$SEED" \
      uv run locust \
        -f eval/perf/locustfile.py \
        --headless \
        --host "$BASE_URL" \
        --users "$users" \
        --spawn-rate "$spawn_rate" \
        --run-time "${RUN_SECONDS}s" \
        --only-summary \
        --csv "$prefix"
      end_ts="$(date -u +"%Y-%m-%dT%H:%M:%SZ")"

      docker compose logs "$SERVICE_NAME" \
        --since "$start_ts" \
        --until "$end_ts" \
        --no-color \
        > "$log_file"

      echo "${run_id},${model},${cache_mode},${users},${RUN_SECONDS},${start_ts},${end_ts},${prefix},${log_file}" >> "$INDEX_FILE"
    done
  done
done

echo "Performance sweep complete. Index written to $INDEX_FILE"
