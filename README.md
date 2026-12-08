# Embedding Microservice with a Validated Evaluation Harness

A CPU-only text-embedding microservice, plus an evaluation harness that measures the
service's retrieval quality and performance — and proves those measurements are correct by
reproducing published benchmark results exactly.

The project answers a practical engineering question: **which embedding model should a
production service use, given a quality budget and a latency budget?** To answer it credibly,
the same served models are evaluated on a public benchmark (BEIR SciFact) where the correct
answers are known from the literature, on a small domain-specific dataset, and under load.

## What the service does

A FastAPI application (served by uvicorn) that turns text into embedding vectors using
sentence-transformers models running on CPU.

| Endpoint | Purpose |
| --- | --- |
| `POST /embed` | Embed a single text with a chosen model; returns the vector, dimensions, and whether it was a cache hit. Optional `input_type` (`query` or `passage`) applies the model's configured prefix |
| `POST /compare` | Embed two texts and return their cosine similarity/distance |
| `GET /models` | List the available models |
| `GET /health` | Liveness check (no inference) |
| `/` | Minimal browser UI for trying the service |

`models.yaml` is the catalog of known models (adding a model is a config change, not a code
change). `ENABLED_MODELS` (comma-separated, default in Docker: the original three) selects which
of them a process loads, so memory stays bounded as the catalog grows. Models trained with input
prefixes (e5's `query: `/`passage: `, bge's query instruction) declare them as `query_prefix` /
`passage_prefix`; the service applies them when the caller sends `input_type`, and the harness
always does. The original three models:

| Name | Checkpoint | Dims | Intended use |
| --- | --- | --- | --- |
| `minilm` | `all-MiniLM-L6-v2` | 384 | Fast general-purpose English |
| `mpnet` | `all-mpnet-base-v2` | 768 | Higher-quality English, slower |
| `multilingual` | `paraphrase-multilingual-MiniLM-L12-v2` | 384 | 50+ languages |

Design decisions that matter for the thesis:

- **Stateless service.** The only shared state is a thread-safe in-memory LRU cache of
  computed vectors, keyed by (model, text). Replicas can be added with no code change; the
  cache class is swappable (e.g. for Redis) without touching route code.
- **Structured logging.** Exactly one JSON log line per request with a fixed schema
  (`timestamp`, `model_name`, `text_len`, `latency_ms`, `cache_hit`). The evaluation harness
  parses these lines, so server-side latency comes from the service's own telemetry rather
  than being inferred by the client.
- **CPU-only, reproducible builds.** Dependencies are pinned with `uv` (`uv.lock`); the
  Docker image resolves torch from the CPU wheel index.

## How it is evaluated

The harness (`eval/`) is a strictly read-only HTTP client of the service — it never touches
service code or configuration. It measures three things:

**1. Retrieval quality.** For each model and dataset, every corpus document and query is
embedded through the service, queries retrieve documents by cosine similarity, and rankings
are scored with recall@{1,5,10} and nDCG@10. Datasets: **BEIR SciFact** (300 queries, 5,183
scientific documents — the public benchmark) and **construction-mini** (a small illustrative
domain dataset with a documented labeling protocol).

**2. Performance.** A Locust load sweep across models × cache modes (cold/warm) ×
concurrency levels. Client-side latency/throughput (Locust) and server-side latency (from the
service's JSON logs) are reported side by side, never merged, because they measure different
things.

**3. Correctness of the harness itself.** This is the part that makes the numbers
defensible:

- Metric implementations are cross-validated against **`pytrec_eval`** (the official TREC
  scorer that BEIR and MTEB delegate to) on the real retrieval runs — zero per-query
  disagreement.
- Vectors obtained through the HTTP service are compared with running
  `SentenceTransformer.encode` directly — cosine ≥ 0.9999, proving the serving layer adds no
  quality loss.
- Corpus documents are embedded as `(title + " " + text).strip()`, the exact convention
  behind published BEIR/MTEB numbers; the protocol is tagged (`title-sp-text-v1`) and baked
  into vector-cache keys so it can never silently drift.
- Published baseline scores live in `eval/baselines.yaml` with full citations, table
  references, and retrieval dates.

### Headline result

Measured nDCG@10 on SciFact reproduces the published values from the MTEB paper
(Muennighoff et al., EACL 2023, Table 11) exactly, within the paper's rounding:

| Model | Measured | Published | Delta |
| --- | --- | --- | --- |
| minilm | 0.64508 | 0.6451 | −0.00002 |
| mpnet | 0.65570 | 0.6557 | −0.00000 |
| multilingual | 0.48367 | 0.4837 | −0.00003 |

The match is not the contribution — it is the calibration that certifies the whole pipeline
(service, protocol, retrieval, metrics), which is what makes the domain-specific and
performance results trustworthy. The full write-up is in
[`eval/results/evaluation_vs_published.md`](eval/results/evaluation_vs_published.md);
per-check details are in `eval/results/quality/validation_report.json`.

## Running the project

Requires Docker and [uv](https://docs.astral.sh/uv/).

```bash
# 1. Start the service (first start downloads model weights into a persistent volume)
docker compose up -d

# 2. Verify it works
curl -s http://localhost:8000/health
curl -s -X POST http://localhost:8000/embed \
  -H 'Content-Type: application/json' \
  -d '{"model_name": "minilm", "text": "concrete curing takes seven days"}'
```

Run the full evaluation (perf sweep + quality + report synthesis):

```bash
uv sync --group dev
export EVAL_BASE_URL=http://localhost:8000
./eval/run_all.sh
```

Outputs land in `eval/results/`: `perf/perf_summary.csv`, `quality/quality_summary.csv`,
`comparison.md` (including the measured-vs-published section), and `run_manifest.json`
(git SHA, dataset checksums, library versions, seeds — everything needed to reproduce a run).

Systems that are not served over HTTP — the BM25 lexical baseline and large reference models —
are evaluated offline with the same loader, text protocol, metrics and per-query output.
Running a served model offline reproduces its service score exactly (verified for `minilm` on
SciFact), so the two paths are directly comparable:

```bash
uv run python -m eval.quality.offline --system bm25
uv run python -m eval.quality.offline --system dense --model minilm
```

Every run writes per-query scores to `eval/results/quality/per_query/`. Paired significance
tests (randomization test, bootstrap confidence intervals, Holm correction) compare all systems
on a dataset:

```bash
uv run python -m eval.quality.stats --dataset scifact --metric nDCG@10
```

Validate the harness against the official scorer, and run the unit tests:

```bash
uv sync --group eval-validate
uv run --group eval-validate python -m eval.quality.validate_against_official

uv run pytest
```

## Repository layout

```
app/                  The microservice
  api/routes.py         /embed, /compare, /models, /health
  cache/                Cache interface + thread-safe in-memory LRU implementation
  models/               Model interface, registry, sentence-transformers wrapper
  logging_config.py     One JSON log line per request (fixed schema)
models.yaml           Served models (name, checkpoint, description)
eval/                 Read-only evaluation harness
  perf/                 Locust load tests + summarization
  quality/              Dataset loading, metrics, quality runs, official-scorer validation
  baselines.yaml        Published scores with citations and retrieval dates
  datasets/             SciFact (BEIR) and construction-mini
  results/              Generated reports, incl. evaluation_vs_published.md
tests/                Unit tests (metric math, text-composition protocol, cache keys)
Dockerfile, docker-compose.yml
```
