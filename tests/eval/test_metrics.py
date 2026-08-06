from __future__ import annotations

import math

import pytest

from eval.quality.metrics import ndcg_at_k, recall_at_k

# Hand-checked fixture: two queries, three docs, binary relevance.
QRELS_BINARY = {
    "q1": {"d1": 1, "d3": 1},
    "q2": {"d2": 1},
}
RANKINGS = {
    "q1": ["d1", "d2", "d3"],
    "q2": ["d3", "d2", "d1"],
}


def test_recall_at_1() -> None:
    # q1: d1 in top-1, 1 of 2 positives -> 0.5; q2: d3 not relevant -> 0.0
    assert recall_at_k(RANKINGS, QRELS_BINARY, 1) == pytest.approx(0.25)


def test_recall_at_3() -> None:
    # Both queries find all their positives within the top 3.
    assert recall_at_k(RANKINGS, QRELS_BINARY, 3) == pytest.approx(1.0)


def test_ndcg_at_3_binary() -> None:
    # q1: gains at ranks 1 and 3 -> dcg = 1/log2(2) + 1/log2(4) = 1.5,
    #     idcg (two positives) = 1/log2(2) + 1/log2(3)
    # q2: gain at rank 2 -> dcg = 1/log2(3), idcg = 1
    ndcg_q1 = 1.5 / (1.0 + 1.0 / math.log2(3))
    ndcg_q2 = 1.0 / math.log2(3)
    expected = (ndcg_q1 + ndcg_q2) / 2
    assert ndcg_at_k(RANKINGS, QRELS_BINARY, 3) == pytest.approx(expected)


def test_query_without_positives_is_skipped() -> None:
    qrels = {"q1": {"d1": 1}, "q_no_pos": {"d1": 0}}
    rankings = {"q1": ["d1"], "q_no_pos": ["d1"]}
    assert recall_at_k(rankings, qrels, 1) == pytest.approx(1.0)


def test_graded_exponential_vs_linear_gain_diverge() -> None:
    # metrics.ndcg_at_k uses exponential gain (2^rel - 1). trec_eval's ndcg_cut
    # uses linear gain (rel). For binary qrels these coincide (2^1 - 1 = 1); for
    # graded qrels they do NOT. This test pins that divergence so the
    # "equivalent to pytrec_eval" claim stays scoped to binary relevance.
    qrels = {"q1": {"d1": 3, "d2": 1}}
    rankings = {"q1": ["d2", "d1"]}

    exp_dcg = 1.0 + 7.0 / math.log2(3)
    exp_idcg = 7.0 + 1.0 / math.log2(3)
    assert ndcg_at_k(rankings, qrels, 2) == pytest.approx(exp_dcg / exp_idcg)

    lin_dcg = 1.0 + 3.0 / math.log2(3)
    lin_idcg = 3.0 + 1.0 / math.log2(3)
    assert abs(exp_dcg / exp_idcg - lin_dcg / lin_idcg) > 0.01


def test_matches_pytrec_eval_on_binary_qrels() -> None:
    pytrec_eval = pytest.importorskip("pytrec_eval")

    # Strictly decreasing scores reproduce RANKINGS exactly, so pytrec_eval
    # sees the identical ordering with no ties.
    run = {
        qid: {doc_id: 1.0 / (rank + 1) for rank, doc_id in enumerate(ranked)}
        for qid, ranked in RANKINGS.items()
    }
    evaluator = pytrec_eval.RelevanceEvaluator(QRELS_BINARY, {"ndcg_cut.3", "recall.1,3"})
    per_query = evaluator.evaluate(run)

    def mean(measure: str) -> float:
        return sum(scores[measure] for scores in per_query.values()) / len(per_query)

    assert recall_at_k(RANKINGS, QRELS_BINARY, 1) == pytest.approx(mean("recall_1"), abs=1e-9)
    assert recall_at_k(RANKINGS, QRELS_BINARY, 3) == pytest.approx(mean("recall_3"), abs=1e-9)
    assert ndcg_at_k(RANKINGS, QRELS_BINARY, 3) == pytest.approx(mean("ndcg_cut_3"), abs=1e-9)
