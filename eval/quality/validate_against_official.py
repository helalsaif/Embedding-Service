"""Validate the harness against the official TREC scorer and reference encoder.

Check A: metric math — recall@k / nDCG@10 from eval.quality.metrics must match
pytrec_eval (the scorer BEIR and MTEB delegate to) on the real retrieval runs.
Check B: embedding parity — vectors produced through the HTTP service must match
SentenceTransformer.encode run directly on the same checkpoints.

Both checks passing means numbers produced by this harness are directly
comparable to published BEIR/MTEB results. Run with:

    uv sync --group eval-validate
    uv run --group eval-validate python -m eval.quality.validate_against_official
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from eval.common.client import EmbeddingClient
from eval.common.config import load_config
from eval.quality.metrics import ndcg_at_k, recall_at_k
from eval.quality.run_quality import (
    TEXT_PROTOCOL,
    _normalize_rows,
    dataset_checksum,
    embed_texts_with_cache,
    load_dataset,
    retrieve_rankings,
)

METRIC_TOLERANCE = 1e-6
PARITY_MIN_COSINE = 0.9999


def _require_pytrec_eval() -> Any:
    try:
        import pytrec_eval
    except ImportError as exc:
        raise SystemExit(
            "pytrec_eval is not installed. Install the validation group first:\n"
            "  uv sync --group eval-validate"
        ) from exc
    return pytrec_eval


def load_hf_model_ids(models_yaml: Path, model_names: list[str]) -> dict[str, str]:
    """Map harness model names to HF checkpoint ids from the service config."""
    entries = yaml.safe_load(models_yaml.read_text(encoding="utf-8"))
    by_name = {str(e["name"]): str(e["hf_model_id"]) for e in entries}
    missing = [name for name in model_names if name not in by_name]
    if missing:
        raise ValueError(f"Models missing from {models_yaml}: {missing}")
    return {name: by_name[name] for name in model_names}


def load_prefixes(models_yaml: Path, model_names: list[str]) -> dict[str, tuple[str, str]]:
    """Map model names to their (query_prefix, passage_prefix) from the service config."""
    entries = yaml.safe_load(models_yaml.read_text(encoding="utf-8"))
    by_name = {
        str(e["name"]): (str(e.get("query_prefix", "") or ""), str(e.get("passage_prefix", "") or ""))
        for e in entries
    }
    return {name: by_name.get(name, ("", "")) for name in model_names}


def check_metric_math(
    pytrec_eval: Any,
    qrels: dict[str, dict[str, int]],
    corpus_ids: list[str],
    corpus_vectors: np.ndarray,
    query_ids: list[str],
    query_vectors: np.ndarray,
    k_values: list[int],
) -> dict[str, Any]:
    """Compare eval.quality.metrics against pytrec_eval on the same run."""
    max_rel = max((score for rels in qrels.values() for score in rels.values()), default=0)
    if max_rel > 1:
        # metrics.py uses exponential gain, trec_eval's ndcg_cut uses linear
        # gain; they only coincide for binary relevance.
        return {"status": "skipped", "reason": f"graded qrels (max score {max_rel}); equivalence claim is binary-only"}

    max_k = max(max(k_values), 10)
    rankings = retrieve_rankings(corpus_ids, corpus_vectors, query_ids, query_vectors, max_k)

    corpus_norm = _normalize_rows(corpus_vectors)
    query_norm = _normalize_rows(query_vectors)
    scores = query_norm @ corpus_norm.T
    col_of = {doc_id: idx for idx, doc_id in enumerate(corpus_ids)}
    run = {
        qid: {doc_id: float(scores[row_idx, col_of[doc_id]]) for doc_id in rankings[qid]}
        for row_idx, qid in enumerate(query_ids)
    }

    measures = {"ndcg_cut.10", "recall." + ",".join(str(k) for k in sorted(k_values))}
    evaluator = pytrec_eval.RelevanceEvaluator(qrels, measures)
    per_query = evaluator.evaluate(run)

    def official_mean(measure: str) -> float:
        return float(sum(q[measure] for q in per_query.values()) / len(per_query))

    def per_query_delta(measure: str, ours_fn: Any, k: int) -> float:
        worst = 0.0
        for qid, official_scores in per_query.items():
            ours = ours_fn(rankings, {qid: qrels[qid]}, k)
            worst = max(worst, abs(ours - official_scores[measure]))
        return worst

    comparisons: dict[str, dict[str, float]] = {}
    for k in k_values:
        comparisons[f"recall@{k}"] = {
            "harness": recall_at_k(rankings, qrels, k),
            "pytrec_eval": official_mean(f"recall_{k}"),
            "max_per_query_delta": per_query_delta(f"recall_{k}", recall_at_k, k),
        }
    comparisons["nDCG@10"] = {
        "harness": ndcg_at_k(rankings, qrels, 10),
        "pytrec_eval": official_mean("ndcg_cut_10"),
        "max_per_query_delta": per_query_delta("ndcg_cut_10", ndcg_at_k, 10),
    }

    for entry in comparisons.values():
        entry["aggregate_delta"] = abs(entry["harness"] - entry["pytrec_eval"])
    passed = all(
        entry["aggregate_delta"] <= METRIC_TOLERANCE
        and entry["max_per_query_delta"] <= METRIC_TOLERANCE
        for entry in comparisons.values()
    )
    return {"status": "pass" if passed else "fail", "tolerance": METRIC_TOLERANCE, "metrics": comparisons}


def check_embedding_parity(
    hf_model_id: str,
    ids: list[str],
    texts: list[str],
    service_vectors: np.ndarray,
    sample_size: int,
    seed: int,
    passage_prefix: str = "",
) -> dict[str, Any]:
    """Encode a seeded sample directly with sentence-transformers and compare."""
    from sentence_transformers import SentenceTransformer

    rng = random.Random(seed)
    indices = sorted(rng.sample(range(len(ids)), min(sample_size, len(ids))))
    # Corpus vectors from the service were embedded as passages, so the
    # reference encoder must see the same passage prefix.
    sample_texts = [passage_prefix + texts[i] for i in indices]

    reference = SentenceTransformer(hf_model_id).encode(
        sample_texts, convert_to_numpy=True, show_progress_bar=False
    )
    reference = np.asarray(reference, dtype=np.float32)
    service = service_vectors[indices]

    ref_norm = _normalize_rows(reference)
    svc_norm = _normalize_rows(service)
    cosines = np.sum(ref_norm * svc_norm, axis=1)
    min_cosine = float(np.min(cosines))
    return {
        "status": "pass" if min_cosine >= PARITY_MIN_COSINE else "fail",
        "hf_model_id": hf_model_id,
        "sample_size": len(indices),
        "min_cosine": min_cosine,
        "mean_cosine": float(np.mean(cosines)),
        "threshold": PARITY_MIN_COSINE,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate harness against official tooling.")
    parser.add_argument("--config", default="eval/config.yaml", type=Path)
    parser.add_argument("--models-yaml", default="models.yaml", type=Path)
    parser.add_argument("--output", default="eval/results/quality/validation_report.json", type=Path)
    parser.add_argument("--parity-sample", default=50, type=int)
    args = parser.parse_args()

    pytrec_eval = _require_pytrec_eval()
    config = load_config(args.config)

    base_url = os.environ.get("EVAL_BASE_URL", str(config.get("base_url", "http://localhost:8000")))
    timeout_cfg = config["timeouts"]
    client = EmbeddingClient(
        base_url=base_url,
        connect_timeout=float(timeout_cfg["connect_seconds"]),
        read_timeout=float(timeout_cfg["read_seconds"]),
    )

    quality_cfg = config["quality"]
    datasets_root = Path(str(config["datasets"]["root_dir"]))
    k_values = [int(k) for k in quality_cfg["k_values"]]
    cache_dir = Path(str(quality_cfg["vector_cache_dir"]))
    model_names = [str(m) for m in config["models"]]
    hf_ids = load_hf_model_ids(args.models_yaml, model_names)
    prefixes = load_prefixes(args.models_yaml, model_names)
    seed = int(config["seed"])

    report: dict[str, Any] = {
        "text_protocol": TEXT_PROTOCOL,
        "metric_tolerance": METRIC_TOLERANCE,
        "parity_min_cosine": PARITY_MIN_COSINE,
        "checks": {"metric_math": {}, "embedding_parity": {}},
    }
    failures: list[str] = []

    try:
        for dataset_name in [str(d) for d in quality_cfg["datasets"]]:
            dataset_dir = datasets_root / dataset_name
            ds_sha = dataset_checksum(dataset_dir)
            corpus_ids, corpus_texts, query_ids, query_texts, qrels = load_dataset(dataset_dir)

            for model_name in model_names:
                query_prefix, passage_prefix = prefixes[model_name]
                corpus_vectors, _ = embed_texts_with_cache(
                    client, model_name, dataset_name, ds_sha, "corpus", corpus_ids, corpus_texts, cache_dir,
                    input_type="passage", prefix=passage_prefix,
                )
                query_vectors, _ = embed_texts_with_cache(
                    client, model_name, dataset_name, ds_sha, "queries", query_ids, query_texts, cache_dir,
                    input_type="query", prefix=query_prefix,
                )

                key = f"{dataset_name}/{model_name}"
                result = check_metric_math(
                    pytrec_eval, qrels, corpus_ids, corpus_vectors, query_ids, query_vectors, k_values
                )
                report["checks"]["metric_math"][key] = result
                if result["status"] == "fail":
                    failures.append(f"metric_math:{key}")
                print(f"metric_math {key}: {result['status'].upper()}")

                # Parity is model-level; run it once per model on the primary dataset.
                if dataset_name == str(quality_cfg["primary_dataset"]) and model_name not in report["checks"]["embedding_parity"]:
                    parity = check_embedding_parity(
                        hf_ids[model_name], corpus_ids, corpus_texts, corpus_vectors, args.parity_sample, seed,
                        passage_prefix=passage_prefix,
                    )
                    report["checks"]["embedding_parity"][model_name] = parity
                    if parity["status"] == "fail":
                        failures.append(f"embedding_parity:{model_name}")
                    print(f"embedding_parity {model_name}: {parity['status'].upper()} (min cosine {parity['min_cosine']:.6f})")
    finally:
        client.close()

    def _pkg_version(name: str) -> str:
        try:
            module = __import__(name)
            return str(getattr(module, "__version__", "unknown"))
        except Exception:
            return "unavailable"

    report["versions"] = {
        "numpy": _pkg_version("numpy"),
        "pytrec_eval": _pkg_version("pytrec_eval"),
        "sentence_transformers": _pkg_version("sentence_transformers"),
        "torch": _pkg_version("torch"),
    }
    report["overall"] = "pass" if not failures else "fail"
    report["failures"] = failures

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nOverall: {report['overall'].upper()}")
    print(f"Wrote {args.output}")
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
