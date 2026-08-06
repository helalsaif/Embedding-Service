from __future__ import annotations

from pathlib import Path

from eval.quality.run_quality import TEXT_PROTOCOL, _cache_path, compose_corpus_text


def test_compose_joins_title_and_text_with_single_space() -> None:
    row = {"title": "Concrete Curing", "text": "Keep moist for 7 days."}
    assert compose_corpus_text(row) == "Concrete Curing Keep moist for 7 days."


def test_compose_without_title_degrades_to_text() -> None:
    assert compose_corpus_text({"text": "Body only."}) == "Body only."
    assert compose_corpus_text({"title": "", "text": "Body only."}) == "Body only."
    assert compose_corpus_text({"title": None, "text": "Body only."}) == "Body only."


def test_compose_strips_whitespace() -> None:
    row = {"title": "  Padded Title  ", "text": "Body."}
    assert compose_corpus_text(row) == "Padded Title Body."
    assert compose_corpus_text({"title": "Title Only", "text": ""}) == "Title Only"
    assert compose_corpus_text({}) == ""


def test_cache_path_includes_text_protocol() -> None:
    # Guard against silent stale-cache reuse: the dataset checksum only covers
    # the dataset files, so the composition protocol must appear in the key.
    path = _cache_path(Path("cache"), "scifact", "a" * 64, "minilm", "corpus")
    assert TEXT_PROTOCOL in path.name


def test_cache_path_sanitizes_slashes() -> None:
    path = _cache_path(Path("cache"), "org/dataset", "b" * 64, "org/model", "queries")
    assert "/" not in path.name
