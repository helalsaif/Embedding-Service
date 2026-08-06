# Reproduction of Published SciFact Retrieval Results


## Purpose of this comparison

This comparison validates the measurement instrument, not the models. The evaluated results are
produced by a custom pipeline — the embedding microservice (HTTP serving, caching), dataset
loading, corpus text composition, retrieval, and metric implementations — any part of which could
be subtly wrong while still producing plausible-looking numbers. Reproducing published scores on
a benchmark where the correct answer is known provides end-to-end proof that the pipeline is
sound, and specifically that the serving layer introduces no quality loss relative to invoking
the models directly. This calibration is what makes the harness's other results — on the
domain-specific dataset and in the quality-vs-latency trade-off analysis, where no published
reference values exist — defensible.

## Summary

Three sentence-transformers checkpoints served by the embedding service were evaluated on the
BEIR SciFact retrieval benchmark and compared against the published nDCG@10 scores for the same
checkpoints in the MTEB paper (Muennighoff et al., EACL 2023, Table 11). All three measured
scores reproduce the published values exactly, within the paper's two-decimal rounding
(|delta| ≤ 0.00004).

## Measured vs published nDCG@10 (SciFact, test split)

| Model | Checkpoint | Measured | Published | Delta |
| --- | --- | --- | --- | --- |
| minilm | `sentence-transformers/all-MiniLM-L6-v2` | 0.64508 | 0.6451 | −0.00002 |
| mpnet | `sentence-transformers/all-mpnet-base-v2` | 0.65570 | 0.6557 | −0.00000 |
| multilingual | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | 0.48367 | 0.4837 | −0.00003 |

Published values are transcribed from Table 11 of the MTEB paper Checkpoint identity was confirmed via the paper's Table 10 column-to-checkpoint mapping.

## Why the comparison is valid

Two independent checks (both **pass**, full details in `quality/validation_report.json`):

1. **Metric math.** The harness's recall@k and nDCG@10 implementations were cross-validated
   against `pytrec_eval` (the official TREC scorer that BEIR and MTEB delegate to) on the actual
   SciFact retrieval runs: aggregate and per-query agreement to within 1e-6 (observed delta: 0.0)
   for every model and metric.
2. **Embedding parity.** Vectors obtained through the HTTP service were compared against
   `SentenceTransformer.encode` run directly on the same checkpoints (seeded 50-document sample
   per model): minimum cosine similarity ≥ 0.99999988 (threshold 0.9999), confirming the service
   does not alter embeddings.

**Protocol.** Corpus documents are embedded as `(title + " " + text).strip()`, matching the
BEIR/MTEB convention assumed by the published numbers (protocol tag `title-sp-text-v1`, recorded
in the run manifest and vector-cache keys). Queries are embedded as-is. Retrieval is exact
(brute-force) cosine similarity over the full corpus.

**Scope.** Only nDCG@10 is benchmarked against the literature. Recall@k is measured for internal
comparison but deliberately not compared to published tables, because recall definitions (capped
vs uncapped) vary across sources.

## Reference

Muennighoff, N., Tazi, N., Magne, L., Reimers, N. (2023). *MTEB: Massive Text Embedding
Benchmark.* Proceedings of EACL 2023, pp. 2014–2037. Table 11.
<https://aclanthology.org/2023.eacl-main.148/>
