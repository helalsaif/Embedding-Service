from __future__ import annotations

import math
from typing import Mapping, Sequence


def recall_at_k(
    ranked_doc_ids: Mapping[str, Sequence[str]],
    qrels: Mapping[str, Mapping[str, int]],
    k: int,
) -> float:
    """Mean Recall@k over queries with at least one relevant document."""
    if k <= 0:
        raise ValueError("k must be positive")

    recalls: list[float] = []
    for query_id, rel_docs in qrels.items():
        positives = {doc_id for doc_id, score in rel_docs.items() if score >= 1}
        if not positives:
            continue
        top_k = list(ranked_doc_ids.get(query_id, []))[:k]
        hits = len(set(top_k) & positives)
        recalls.append(hits / len(positives))
    if not recalls:
        return 0.0
    return float(sum(recalls) / len(recalls))


def ndcg_at_k(
    ranked_doc_ids: Mapping[str, Sequence[str]],
    qrels: Mapping[str, Mapping[str, int]],
    k: int,
) -> float:
    """Mean nDCG@k over queries with at least one relevant document."""
    if k <= 0:
        raise ValueError("k must be positive")

    scores: list[float] = []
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
            scores.append(dcg / idcg)

    if not scores:
        return 0.0
    return float(sum(scores) / len(scores))
