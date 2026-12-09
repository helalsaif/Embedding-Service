"""Offline evaluation path for systems that are not served over HTTP.

Two kinds of system cannot (or should not) go through the embedding service:

- **BM25**, the lexical baseline: it is not an embedding model at all.
- **Large reference models**: they define the quality ceiling but are too slow
  to serve on CPU, which is exactly the point of the study.

Both are evaluated here with the same dataset loader, corpus text protocol,
ranking cut-off, metric code and per-query output as the service path
(`run_quality.py`), so their numbers are directly comparable and feed the same
significance tests. The dense offline path can be checked against the service
path on any served model: identical checkpoints must give identical scores.

Usage:
    python -m eval.quality.offline --system bm25
    python -m eval.quality.offline --system dense --model minilm
"""

from __future__ import annotations

import argparse
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from scipy import sparse
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from eval.common.config import load_config
from eval.common.seeds import set_all_seeds
from eval.quality.run_quality import (
    TEXT_PROTOCOL,
    _cache_path,
    dataset_checksum,
    embed_with_cache,
    load_dataset,
    retrieve_rankings,
    score_rankings,
    write_per_query,
)

# Tokenization protocol for BM25. Part of every BM25 result row so a change to
# tokenization can never be mistaken for a change in retrieval quality.
BM25_TOKENIZER = "lower-alnum-sklearnstop-nostem-v1"
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens with English stop words removed (no stemming)."""
    return [tok for tok in _TOKEN_RE.findall(text.lower()) if tok not in ENGLISH_STOP_WORDS]


class BM25Index:
    """Okapi BM25 with Lucene's idf, precomputed as a sparse doc-term weight matrix.

    score(q, d) = sum over query terms t of
        idf(t) * tf(t, d) * (k1 + 1) / (tf(t, d) + k1 * (1 - b + b * |d| / avgdl))
    with idf(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5)).
    Repeated query terms contribute once per occurrence, as in a Lucene
    boolean query. Defaults k1=1.2, b=0.75 match Lucene/Elasticsearch.
    """

    def __init__(self, corpus_texts: list[str], k1: float = 1.2, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        docs = [tokenize(text) for text in corpus_texts]
        self.vocab: dict[str, int] = {}
        rows: list[int] = []
        cols: list[int] = []
        tfs: list[float] = []
        lengths = np.zeros(len(docs), dtype=np.float64)
        for doc_idx, tokens in enumerate(docs):
            lengths[doc_idx] = len(tokens)
            for term, count in Counter(tokens).items():
                term_idx = self.vocab.setdefault(term, len(self.vocab))
                rows.append(doc_idx)
                cols.append(term_idx)
                tfs.append(float(count))

        n_docs = len(docs)
        avgdl = float(lengths.mean()) if n_docs else 0.0
        tf = np.asarray(tfs, dtype=np.float64)
        row_idx = np.asarray(rows, dtype=np.int64)
        col_idx = np.asarray(cols, dtype=np.int64)

        df = np.bincount(col_idx, minlength=len(self.vocab)).astype(np.float64)
        self.idf = np.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))

        norm = k1 * (1.0 - b + b * lengths[row_idx] / avgdl) if avgdl > 0 else np.full_like(tf, k1)
        weights = self.idf[col_idx] * tf * (k1 + 1.0) / (tf + norm)
        self.matrix = sparse.csr_matrix(
            (weights, (row_idx, col_idx)), shape=(n_docs, len(self.vocab))
        )

    def scores(self, query_text: str) -> np.ndarray:
        counts = Counter(t for t in tokenize(query_text) if t in self.vocab)
        if not counts:
            return np.zeros(self.matrix.shape[0], dtype=np.float64)
        q = np.zeros(len(self.vocab), dtype=np.float64)
        for term, count in counts.items():
            q[self.vocab[term]] = count
        return np.asarray(self.matrix @ q).ravel()


def bm25_rankings(
    corpus_ids: list[str],
    corpus_texts: list[str],
    query_ids: list[str],
    query_texts: list[str],
    max_k: int,
    k1: float = 1.2,
    b: float = 0.75,
) -> dict[str, list[str]]:
    index = BM25Index(corpus_texts, k1=k1, b=b)
    k = min(max_k, len(corpus_ids))
    rankings: dict[str, list[str]] = {}
    for qid, text in zip(query_ids, query_texts):
        scores = index.scores(text)
        # Deterministic order: score descending, then corpus position.
        order = np.lexsort((np.arange(len(scores)), -scores))[:k]
        rankings[qid] = [corpus_ids[int(i)] for i in order]
    return rankings


def load_model_entry(models_yaml: Path, name: str) -> dict[str, str]:
    entries = yaml.safe_load(models_yaml.read_text(encoding="utf-8")) or []
    for entry in entries:
        if str(entry.get("name")) == name:
            return {
                "hf_model_id": str(entry["hf_model_id"]),
                "query_prefix": str(entry.get("query_prefix", "") or ""),
                "passage_prefix": str(entry.get("passage_prefix", "") or ""),
            }
    raise ValueError(f"Model '{name}' not found in {models_yaml}")


def dense_encoder(hf_model_id: str, batch_size: int):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(hf_model_id)

    def _encode(texts: list[str]) -> np.ndarray:
        return np.asarray(
            model.encode(texts, batch_size=batch_size, convert_to_numpy=True, show_progress_bar=True),
            dtype=np.float32,
        )

    return _encode


def upsert_summary(summary_csv: Path, rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Replace rows with the same (dataset, system) and keep the rest."""
    new = pd.DataFrame(rows)
    if summary_csv.exists():
        old = pd.read_csv(summary_csv, keep_default_na=False)
        keys = set(zip(new["dataset"], new["model"]))
        old = old[[(d, m) not in keys for d, m in zip(old["dataset"], old["model"])]]
        new = pd.concat([old, new], ignore_index=True)
    new = new.sort_values(["dataset", "model"]).reset_index(drop=True)
    summary_csv.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(summary_csv, index=False)
    return new


def run_offline(args: argparse.Namespace) -> pd.DataFrame:
    config = load_config(args.config)
    set_all_seeds(int(config["seed"]))
    quality_cfg = config["quality"]
    datasets_root = Path(str(config["datasets"]["root_dir"]))
    k_values = [int(k) for k in quality_cfg["k_values"]]
    max_k = max(k_values)
    include_ndcg = bool(quality_cfg.get("include_ndcg_at_10", True))
    results_dir = Path(str(quality_cfg["results_dir"]))
    cache_dir = Path(str(quality_cfg["vector_cache_dir"]))
    datasets = args.dataset or [str(d) for d in quality_cfg["datasets"]]

    if args.system == "bm25":
        system_name = "bm25"
        encode = None
        entry = {"hf_model_id": "", "query_prefix": "", "passage_prefix": ""}
    else:
        if not args.model:
            raise SystemExit("--model is required for --system dense")
        entry = load_model_entry(args.models_yaml, args.model)
        system_name = f"offline-{args.model}"
        encode = dense_encoder(entry["hf_model_id"], args.batch_size)

    rows: list[dict[str, Any]] = []
    for dataset_name in datasets:
        dataset_dir = datasets_root / dataset_name
        ds_sha = dataset_checksum(dataset_dir)
        corpus_ids, corpus_texts, query_ids, query_texts, qrels = load_dataset(dataset_dir)

        if encode is None:
            rankings = bm25_rankings(
                corpus_ids, corpus_texts, query_ids, query_texts, max_k, k1=args.k1, b=args.b
            )
            dims: int | str = ""
            protocol_note = f"{BM25_TOKENIZER};k1={args.k1};b={args.b}"
        else:
            qp, pp = entry["query_prefix"], entry["passage_prefix"]
            corpus_vectors, dims = embed_with_cache(
                encode,
                _cache_path(cache_dir, dataset_name, ds_sha, args.model, "corpus", prefix=pp, source="offline"),
                corpus_ids,
                [pp + text for text in corpus_texts],
            )
            query_vectors, _ = embed_with_cache(
                encode,
                _cache_path(cache_dir, dataset_name, ds_sha, args.model, "queries", prefix=qp, source="offline"),
                query_ids,
                [qp + text for text in query_texts],
            )
            rankings = retrieve_rankings(corpus_ids, corpus_vectors, query_ids, query_vectors, max_k)
            protocol_note = entry["hf_model_id"]

        means, per_query = score_rankings(rankings, qrels, k_values, include_ndcg)
        write_per_query(results_dir / "per_query", dataset_name, system_name, per_query)
        row: dict[str, Any] = {
            "dataset": dataset_name,
            "dataset_sha256": ds_sha,
            "text_protocol": TEXT_PROTOCOL,
            "model": system_name,
            "dims": dims,
            "queries": len(query_ids),
            "corpus": len(corpus_ids),
            "path": "offline",
            "query_prefix": entry["query_prefix"],
            "passage_prefix": entry["passage_prefix"],
            "system_detail": protocol_note,
            **means,
        }
        rows.append(row)
        ndcg = means.get("nDCG@10", math.nan)
        print(f"{dataset_name}/{system_name}: nDCG@10={ndcg:.5f}")

    summary_csv = results_dir / "offline_quality_summary.csv"
    result = upsert_summary(summary_csv, rows)
    print(f"Wrote offline quality summary to {summary_csv}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline (non-HTTP) retrieval evaluation.")
    parser.add_argument("--system", choices=["bm25", "dense"], required=True)
    parser.add_argument("--model", help="models.yaml entry name (dense only)")
    parser.add_argument("--dataset", action="append", help="Dataset name; repeatable. Default: config list.")
    parser.add_argument("--config", default="eval/config.yaml", type=Path)
    parser.add_argument("--models-yaml", default="models.yaml", type=Path)
    parser.add_argument("--batch-size", default=32, type=int)
    parser.add_argument("--k1", default=1.2, type=float)
    parser.add_argument("--b", default=0.75, type=float)
    run_offline(parser.parse_args())


if __name__ == "__main__":
    main()
