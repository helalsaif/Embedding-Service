from __future__ import annotations

from pathlib import Path

import pytest

from app.cache.base import make_key
from app.config import ModelConfig, select_enabled
from app.models.base import EmbeddingModel, InputType
from eval.quality.metrics import ndcg_at_k, per_query_ndcg_at_k, per_query_recall_at_k, recall_at_k
from eval.quality.offline import BM25Index, bm25_rankings, tokenize
from eval.quality.run_quality import TEXT_PROTOCOL, _cache_path


class _FakeModel(EmbeddingModel):
    name = "fake"
    dims = 1
    description = ""
    query_prefix = "query: "
    passage_prefix = "passage: "

    def embed(self, text: str, input_type: InputType | None = None) -> list[float]:
        return [float(len(self.prepare(text, input_type)))]


def test_prefix_applied_by_input_type() -> None:
    model = _FakeModel()
    assert model.prepare("x", "query") == "query: x"
    assert model.prepare("x", "passage") == "passage: x"
    assert model.prepare("x", None) == "x"


def test_cache_key_distinguishes_input_type() -> None:
    keys = {make_key("m", "text"), make_key("m", "text", "query"), make_key("m", "text", "passage")}
    assert len(keys) == 3
    assert make_key("m", "text") == make_key("m", "text", None)


def _cfg(name: str) -> ModelConfig:
    return ModelConfig(name=name, hf_model_id=f"org/{name}", description="")


def test_select_enabled_subset_and_order() -> None:
    catalog = [_cfg("a"), _cfg("b"), _cfg("c")]
    assert [c.name for c in select_enabled(catalog, "")] == ["a", "b", "c"]
    assert [c.name for c in select_enabled(catalog, " c, a ")] == ["c", "a"]
    with pytest.raises(ValueError, match="unknown models"):
        select_enabled(catalog, "a,nope")


def test_cache_path_unchanged_for_unprefixed_service_models() -> None:
    # Existing vector caches must stay valid for models without prefixes.
    plain = _cache_path(Path("c"), "scifact", "a" * 64, "minilm", "corpus")
    assert plain.name == f"scifact_{'a' * 12}_{TEXT_PROTOCOL}_minilm_corpus.npz"
    prefixed = _cache_path(Path("c"), "scifact", "a" * 64, "e5", "corpus", prefix="passage: ")
    offline = _cache_path(Path("c"), "scifact", "a" * 64, "minilm", "corpus", source="offline")
    assert len({plain, prefixed, offline}) == 3


def test_per_query_means_equal_aggregate_metrics() -> None:
    rankings = {"q1": ["d1", "d2", "d3"], "q2": ["d3", "d1"], "q3": ["d2"]}
    qrels = {"q1": {"d2": 1}, "q2": {"d1": 1, "d3": 1}, "q3": {"d9": 1}, "q4": {}}
    for k in (1, 2, 10):
        values = per_query_recall_at_k(rankings, qrels, k)
        assert recall_at_k(rankings, qrels, k) == pytest.approx(sum(values.values()) / len(values))
    values = per_query_ndcg_at_k(rankings, qrels, 10)
    assert set(values) == {"q1", "q2", "q3"}
    assert ndcg_at_k(rankings, qrels, 10) == pytest.approx(sum(values.values()) / len(values))


def test_tokenize_lowercases_and_drops_stop_words() -> None:
    assert tokenize("The Guardrail height, at 42 inches!") == ["guardrail", "height", "42", "inches"]


def test_bm25_ranks_matching_document_first() -> None:
    corpus_ids = ["d1", "d2", "d3"]
    corpus = [
        "guardrail height requirements for scaffolds",
        "concrete curing temperature and moisture",
        "excavation trench protective systems",
    ]
    rankings = bm25_rankings(corpus_ids, corpus, ["q"], ["concrete curing"], max_k=3)
    assert rankings["q"][0] == "d2"


def test_bm25_matches_hand_computed_score() -> None:
    import math

    index = BM25Index(["pipe beam", "pipe pipe crane"], k1=1.2, b=0.75)
    # term "crane": df=1, N=2 -> idf = ln(1 + 1.5/1.5) = ln 2; doc 2 has tf=1, |d|=3, avgdl=2.5
    idf = math.log(2.0)
    norm = 1.2 * (1 - 0.75 + 0.75 * 3 / 2.5)
    expected = idf * 1 * 2.2 / (1 + norm)
    scores = index.scores("crane")
    assert scores[0] == 0.0
    assert scores[1] == pytest.approx(expected)
