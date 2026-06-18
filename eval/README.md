# Evaluation Harness

This harness is a read-only client of the embedding service.
It evaluates:

- Performance via Locust (`client` metrics and `server` log metrics side by side)
- Retrieval quality via recall@k and nDCG@10

It does **not** modify `app/`, `models.yaml`, log schema, or container configuration.

## Prerequisites

- Service is running (`docker compose up -d`)
- Python deps installed with `uv`

Install dev dependencies:

```bash
uv sync --group dev
```

## One-command run

```bash
export EVAL_BASE_URL=http://localhost:8000
./eval/run_all.sh
```

This performs:

1. readiness checks (`/health`, `/models`)
2. perf sweep across models x cache modes x concurrency levels
3. quality evaluation on configured datasets
4. output synthesis (`perf_summary.csv`, `quality_summary.csv`, `comparison.md`, `run_manifest.json`)

## Outputs

Generated under `eval/results/`:

- `perf/perf_summary.csv`
- `quality/quality_summary.csv`
- `comparison.md`
- `run_manifest.json`
- optional plot artifacts when enabled

## Notes

- Client latency (Locust) and server `latency_ms` (service logs) are intentionally reported separately.
- For warm-mode perf runs, a warm-up run is executed before measurement so cache-hit behavior is representative.
