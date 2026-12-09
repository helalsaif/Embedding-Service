from __future__ import annotations

import math
from typing import Mapping, Sequence


def _mean(values: Mapping[str, float]) -> float:
    if not values:
        return 0.0
    return float(sum(values.values()) / len(values))


def per_query_recall_at_k(
    ranked_doc_ids: Mapping[str, Sequence[str]],
    qrels: Mapping[str, Mapping[str, int]],
    k: int,
) -> dict[str, float]:
    """Recall@k per query, for queries with at least one relevant document."""
    if k <= 0:
        raise ValueError("k must be positive")

    recalls: dict[str, float] = {}
    for query_id, rel_docs in qrels.items():
        positives = {doc_id for doc_id, score in rel_docs.items() if score >= 1}
        if not positives:
            continue
        top_k = list(ranked_doc_ids.get(query_id, []))[:k]
        hits = len(set(top_k) & positives)
        recalls[query_id] = hits / len(positives)
    return recalls


def recall_at_k(
    ranked_doc_ids: Mapping[str, Sequence[str]],
    qrels: Mapping[str, Mapping[str, int]],
    k: int,
) -> float:
    """Mean Recall@k over queries with at least one relevant document."""
    return _mean(per_query_recall_at_k(ranked_doc_ids, qrels, k))


def ndcg_at_k(
    ranked_doc_ids: Mapping[str, Sequence[str]],
    qrels: Mapping[str, Mapping[str, int]],
    k: int,
) -> float:
    """Mean nDCG@k over queries with at least one relevant document."""
    return _mean(per_query_ndcg_at_k(ranked_doc_ids, qrels, k))


def per_query_ndcg_at_k(
    ranked_doc_ids: Mapping[str, Sequence[str]],
    qrels: Mapping[str, Mapping[str, int]],
    k: int,
) -> dict[str, float]:
    """nDCG@k per query, for queries with at least one relevant document."""
    if k <= 0:
        raise ValueError("k must be positive")

    scores: dict[str, float] = {}
    for query_id, rel_docs in qrels.items():
        if not rel_docs:
            continue
        ranked = list(ranked_doc_ids.get(query_id, []))[:k]

        dcg = 0.0
        for rank, doc_id in enumerate(ranked, start=1):
            rel = max(0, int(rel_docs.get(doc_id, 0)))
            if rel <= 0:
                continue
            dcg += (2**rel - 1) / math.log2(rank + 1)

        ideal_rels = sorted((max(0, int(v)) for v in rel_docs.values()), reverse=True)[:k]
        if not any(ideal_rels):
            continue
        idcg = 0.0
        for rank, rel in enumerate(ideal_rels, start=1):
            idcg += (2**rel - 1) / math.log2(rank + 1)
        if idcg > 0:
            scores[query_id] = dcg / idcg

    return scores
