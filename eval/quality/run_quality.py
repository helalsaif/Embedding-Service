from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
import pandas as pd

from eval.common.client import EmbeddingClient
from eval.common.config import load_config
from eval.common.seeds import set_all_seeds
from eval.quality.metrics import per_query_ndcg_at_k, per_query_recall_at_k

# Corpus text composition protocol. BEIR and MTEB embed corpus documents as
# (title + " " + text).strip(); published SciFact numbers assume this. The tag
# is part of the vector-cache key so changing the composition can never
# silently reuse vectors produced under an older protocol.
TEXT_PROTOCOL = "title-sp-text-v1"


def compose_corpus_text(row: Mapping[str, Any]) -> str:
    title = str(row.get("title", "") or "").strip()
    text = str(row.get("text", "") or "")
    return f"{title} {text}".strip()


def dataset_checksum(dataset_dir: Path) -> str:
    digest = hashlib.sha256()
    for name in ("corpus.jsonl", "queries.jsonl", "qrels.tsv"):
        path = dataset_dir / name
        digest.update(path.read_bytes())
    return digest.hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        payload = json.loads(line)
        if not isinstance(payload, dict):
            raise ValueError(f"Invalid JSONL row in {path}")
        rows.append(payload)
    return rows


def load_qrels(path: Path) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        for row in reader:
            if len(row) != 3:
                continue
            qid, cid, score_text = row
            score = int(score_text)
            qrels.setdefault(qid, {})[cid] = score
    return qrels


def load_dataset(dataset_dir: Path) -> tuple[list[str], list[str], list[str], list[str], dict[str, dict[str, int]]]:
    corpus_rows = load_jsonl(dataset_dir / "corpus.jsonl")
    query_rows = load_jsonl(dataset_dir / "queries.jsonl")
    qrels = load_qrels(dataset_dir / "qrels.tsv")

    corpus_ids = [str(row["_id"]) for row in corpus_rows]
    corpus_texts = [compose_corpus_text(row) for row in corpus_rows]
    query_ids = [str(row["_id"]) for row in query_rows]
    query_texts = [str(row.get("text", "")) for row in query_rows]
    return corpus_ids, corpus_texts, query_ids, query_texts, qrels


def _cache_path(
    cache_dir: Path,
    dataset_name: str,
    dataset_sha: str,
    model: str,
    split: str,
    prefix: str = "",
    source: str = "",
) -> Path:
    """Vector-cache file for one (dataset, model, split).

    `prefix` is the model's input prefix for this split and `source` names the
    embedding path ("" = the HTTP service, "offline" = direct encoder). Both are
    folded into the name only when non-empty, so caches for unprefixed service
    models keep their original names and stay valid.
    """
    safe_dataset = dataset_name.replace("/", "_")
    safe_model = model.replace("/", "_")
    name = f"{safe_dataset}_{dataset_sha[:12]}_{TEXT_PROTOCOL}_{safe_model}_{split}"
    if prefix:
        name += f"_pfx-{hashlib.sha256(prefix.encode('utf-8')).hexdigest()[:8]}"
    if source:
        name += f"_{source}"
    return cache_dir / f"{name}.npz"


def embed_with_cache(
    embed_batch: Callable[[list[str]], np.ndarray],
    cache_path: Path,
    ids: list[str],
    texts: list[str],
) -> tuple[np.ndarray, int]:
    """Return vectors for `texts`, reusing `cache_path` when its ids match."""
    if cache_path.exists():
        data = np.load(cache_path, allow_pickle=False)
        cached_ids = [str(x) for x in data["ids"].tolist()]
        if cached_ids == ids:
            vectors = data["vectors"].astype(np.float32)
            dims = int(vectors.shape[1]) if vectors.ndim == 2 else 0
            return vectors, dims

    matrix = np.asarray(embed_batch(texts), dtype=np.float32)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, ids=np.asarray(ids), vectors=matrix)
    dims = int(matrix.shape[1]) if matrix.ndim == 2 else 0
    return matrix, dims


def embed_texts_with_cache(
    client: EmbeddingClient,
    model_name: str,
    dataset_name: str,
    dataset_sha: str,
    split: str,
    ids: list[str],
    texts: list[str],
    cache_dir: Path,
    input_type: str | None = None,
    prefix: str = "",
) -> tuple[np.ndarray, int]:
    """Embed through the HTTP service, declaring `input_type` so the service
    applies the model's configured prefix (`prefix` is only used for the cache key)."""
    cache_path = _cache_path(cache_dir, dataset_name, dataset_sha, model_name, split, prefix=prefix)

    def _embed_batch(batch: list[str]) -> np.ndarray:
        vectors: list[list[float]] = []
        total = len(batch)
        for idx, text in enumerate(batch, start=1):
            vectors.append(client.embed(model_name=model_name, text=text, input_type=input_type).vector)
            if idx % 100 == 0 or idx == total:
                print(f"{dataset_name}/{model_name}/{split}: embedded {idx}/{total}")
        return np.asarray(vectors, dtype=np.float32)

    return embed_with_cache(_embed_batch, cache_path, ids, texts)


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return matrix / norms


def retrieve_rankings(
    corpus_ids: list[str],
    corpus_vectors: np.ndarray,
    query_ids: list[str],
    query_vectors: np.ndarray,
    max_k: int,
) -> dict[str, list[str]]:
    if max_k <= 0:
        raise ValueError("max_k must be positive")
    if len(corpus_ids) == 0:
        return {qid: [] for qid in query_ids}

    corpus_norm = _normalize_rows(corpus_vectors)
    query_norm = _normalize_rows(query_vectors)
    scores = query_norm @ corpus_norm.T

    k = min(max_k, len(corpus_ids))
    rankings: dict[str, list[str]] = {}
    for row_idx, qid in enumerate(query_ids):
        row_scores = scores[row_idx]
        top_unsorted = np.argpartition(-row_scores, k - 1)[:k]
        top_sorted = top_unsorted[np.argsort(-row_scores[top_unsorted])]
        rankings[qid] = [corpus_ids[int(i)] for i in top_sorted.tolist()]
    return rankings


def score_rankings(
    rankings: Mapping[str, list[str]],
    qrels: Mapping[str, Mapping[str, int]],
    k_values: list[int],
    include_ndcg: bool = True,
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    """Mean metrics plus per-query values (metric -> {query_id: value})."""
    per_query: dict[str, dict[str, float]] = {}
    for k in k_values:
        per_query[f"recall@{k}"] = per_query_recall_at_k(rankings, qrels, k)
    if include_ndcg:
        per_query["nDCG@10"] = per_query_ndcg_at_k(rankings, qrels, 10)
    means = {
        metric: (float(sum(values.values()) / len(values)) if values else 0.0)
        for metric, values in per_query.items()
    }
    return means, per_query


def write_per_query(
    per_query_dir: Path,
    dataset_name: str,
    system: str,
    per_query: Mapping[str, Mapping[str, float]],
) -> Path:
    """Write one CSV of per-query metric values; the input to significance tests."""
    per_query_dir.mkdir(parents=True, exist_ok=True)
    metrics = list(per_query)
    query_ids = sorted({qid for values in per_query.values() for qid in values})
    frame = pd.DataFrame(
        {"query_id": query_ids, **{m: [per_query[m].get(q, np.nan) for q in query_ids] for m in metrics}}
    )
    path = per_query_dir / f"{dataset_name.replace('/', '_')}__{system.replace('/', '_')}.csv"
    frame.to_csv(path, index=False)
    return path


def run_quality(config_path: Path, output_csv: Path, plots: bool = False) -> pd.DataFrame:
    config = load_config(config_path)
    set_all_seeds(int(config["seed"]))

    base_url = str(config.get("base_url", "http://localhost:8000"))
    if "EVAL_BASE_URL" in os.environ:
        base_url = os.environ["EVAL_BASE_URL"]

    timeout_cfg = config["timeouts"]
    client = EmbeddingClient(
        base_url=base_url,
        connect_timeout=float(timeout_cfg["connect_seconds"]),
        read_timeout=float(timeout_cfg["read_seconds"]),
    )
    model_dims = client.validate_models(list(config["models"]))
    model_info = {m.name: m for m in client.models()}

    datasets_root = Path(str(config["datasets"]["root_dir"]))
    quality_cfg = config["quality"]
    selected_datasets = [str(x) for x in quality_cfg["datasets"]]
    k_values = [int(k) for k in quality_cfg["k_values"]]
    max_k = max(k_values)
    include_ndcg = bool(quality_cfg.get("include_ndcg_at_10", True))
    vector_cache_dir = Path(str(quality_cfg["vector_cache_dir"]))
    per_query_dir = output_csv.parent / "per_query"

    rows: list[dict[str, Any]] = []
    try:
        for dataset_name in selected_datasets:
            dataset_dir = datasets_root / dataset_name
            if not dataset_dir.exists():
                raise FileNotFoundError(f"Dataset directory does not exist: {dataset_dir}")

            ds_sha = dataset_checksum(dataset_dir)
            corpus_ids, corpus_texts, query_ids, query_texts, qrels = load_dataset(dataset_dir)

            for model_name in config["models"]:
                model_name = str(model_name)
                info = model_info[model_name]
                corpus_vectors, dims_corpus = embed_texts_with_cache(
                    client=client,
                    model_name=model_name,
                    dataset_name=dataset_name,
                    dataset_sha=ds_sha,
                    split="corpus",
                    ids=corpus_ids,
                    texts=corpus_texts,
                    cache_dir=vector_cache_dir,
                    input_type="passage",
                    prefix=info.passage_prefix,
                )
                query_vectors, dims_queries = embed_texts_with_cache(
                    client=client,
                    model_name=model_name,
                    dataset_name=dataset_name,
                    dataset_sha=ds_sha,
                    split="queries",
                    ids=query_ids,
                    texts=query_texts,
                    cache_dir=vector_cache_dir,
                    input_type="query",
                    prefix=info.query_prefix,
                )

                if dims_corpus != dims_queries:
                    raise ValueError(
                        f"Dim mismatch for model {model_name} on {dataset_name}: "
                        f"corpus={dims_corpus} queries={dims_queries}"
                    )
                if model_dims[model_name] != dims_corpus:
                    raise ValueError(
                        f"/models dims mismatch for {model_name}: expected {model_dims[model_name]} got {dims_corpus}"
                    )

                rankings = retrieve_rankings(
                    corpus_ids=corpus_ids,
                    corpus_vectors=corpus_vectors,
                    query_ids=query_ids,
                    query_vectors=query_vectors,
                    max_k=max_k,
                )

                row: dict[str, Any] = {
                    "dataset": dataset_name,
                    "dataset_sha256": ds_sha,
                    "text_protocol": TEXT_PROTOCOL,
                    "model": model_name,
                    "dims": dims_corpus,
                    "queries": len(query_ids),
                    "corpus": len(corpus_ids),
                    "path": "service",
                    "query_prefix": info.query_prefix,
                    "passage_prefix": info.passage_prefix,
                }
                means, per_query = score_rankings(rankings, qrels, k_values, include_ndcg)
                row.update(means)
                rows.append(row)
                write_per_query(per_query_dir, dataset_name, model_name, per_query)
    finally:
        client.close()

    result = pd.DataFrame(rows).sort_values(["dataset", "model"]).reset_index(drop=True)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_csv, index=False)
    print(f"Wrote quality summary to {output_csv}")

    if plots and not result.empty:
        import matplotlib.pyplot as plt

        plot_dir = output_csv.parent / "plots"
        plot_dir.mkdir(parents=True, exist_ok=True)
        for dataset_name in result["dataset"].unique().tolist():
            subset = result[result["dataset"] == dataset_name]
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.bar(subset["model"], subset["recall@10"])
            ax.set_title(f"Recall@10 ({dataset_name})")
            ax.set_ylabel("Recall@10")
            ax.set_ylim(0.0, 1.0)
            fig.tight_layout()
            fig.savefig(plot_dir / f"recall10_{dataset_name}.png", dpi=150)
            plt.close(fig)

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run retrieval quality evaluation.")
    parser.add_argument("--config", default="eval/config.yaml", type=Path)
    parser.add_argument("--output-csv", default="eval/results/quality/quality_summary.csv", type=Path)
    parser.add_argument("--plots", action="store_true")
    args = parser.parse_args()

    run_quality(config_path=args.config, output_csv=args.output_csv, plots=args.plots)


if __name__ == "__main__":
    main()
