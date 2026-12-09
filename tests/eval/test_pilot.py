from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from eval.quality.construction import pilot
from eval.quality.construction.pilot import (
    PilotPaths,
    Query,
    build_sheet,
    init_pilot,
    load_queries,
    read_run,
    sheet_to_qrels,
    write_run,
)

CORPUS = [
    {"_id": "d1", "title": "Trenches", "text": "Trenches deeper than 5 feet need protective systems."},
    {"_id": "d2", "title": "Ladders", "text": "Ladders must extend 3 feet above the landing.\n\nSecond paragraph."},
    {"_id": "d3", "title": "Concrete", "text": "Concrete cylinders are tested at 28 days."},
    {"_id": "d4", "title": "Scaffolds", "text": "Scaffold planks must be fully planked."},
]


def _write_queries(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding=pilot.CSV_ENCODING, newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=pilot.QUERY_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({c: row.get(c, "") for c in pilot.QUERY_COLUMNS})


@pytest.fixture()
def paths(tmp_path: Path) -> PilotPaths:
    draft = tmp_path / "draft.jsonl"
    draft.write_text("\n".join(json.dumps(r) for r in CORPUS) + "\n", encoding="utf-8")
    p = PilotPaths(dataset_dir=tmp_path / "pilot", results_dir=tmp_path / "results")
    init_pilot(p, draft_corpus=draft)
    return p


def test_init_creates_dataset_files(paths: PilotPaths) -> None:
    for path in (paths.corpus, paths.queries_csv, paths.qrels, paths.queries_jsonl, paths.meta):
        assert path.exists()
    assert json.loads(paths.meta.read_text())["corpus_passages"] == 4


def test_load_queries_reports_every_problem(paths: PilotPaths) -> None:
    _write_queries(
        paths.queries_csv,
        [
            {"query_id": "q1", "origin": "author", "text": "How deep before shoring?"},
            {"query_id": "q1", "origin": "made-up", "text": ""},
            {"query_id": "q 3", "origin": "osha-loi", "text": "how deep before shoring?"},
        ],
    )
    with pytest.raises(SystemExit) as error:
        load_queries(paths.queries_csv)
    message = str(error.value)
    assert "duplicate query_id 'q1'" in message
    assert "origin 'made-up'" in message
    assert "empty text" in message
    assert "query_id 'q 3'" in message
    assert "same text as query 'q1'" in message


def test_sheet_is_blind_deterministic_and_deduplicated() -> None:
    queries = [Query("q1", "author", "trench depth", "", "")]
    runs = {"bm25": {"q1": ["d1", "d2", "d3"]}, "minilm": {"q1": ["d3", "d1", "d4"]}}

    rows, pool_map, stats = build_sheet(queries, CORPUS, runs, depth=10)
    again, _, _ = build_sheet(queries, CORPUS, runs, depth=10)

    assert sorted(r["doc_id"] for r in rows) == ["d1", "d2", "d3", "d4"]
    assert [r["doc_id"] for r in rows] == [r["doc_id"] for r in again]
    assert stats["pairs"] == 4
    assert pool_map["q1"]["d1"] == {"bm25": 1, "minilm": 2}
    flat = json.dumps(rows)
    assert "bm25" not in flat and "minilm" not in flat
    assert all("\n" not in r["passage"] for r in rows)
    assert "¶" in next(r for r in rows if r["doc_id"] == "d2")["passage"]


def test_sheet_respects_depth() -> None:
    queries = [Query("q1", "author", "trench depth", "", "")]
    rows, _, _ = build_sheet(queries, CORPUS, {"bm25": {"q1": ["d1", "d2", "d3"]}}, depth=2)
    assert sorted(r["doc_id"] for r in rows) == ["d1", "d2"]


def test_repooling_keeps_grades_unless_query_text_changed() -> None:
    runs = {"bm25": {"q1": ["d1", "d2"], "q2": ["d3"]}}
    queries = [Query("q1", "author", "trench depth", "", ""), Query("q2", "author", "concrete age", "", "")]
    rows, _, _ = build_sheet(queries, CORPUS, runs, depth=10)
    for row in rows:
        row["relevant"] = "1" if row["doc_id"] in ("d1", "d3") else "0"

    edited = [queries[0], Query("q2", "author", "concrete strength test age", "", "")]
    runs["minilm"] = {"q1": ["d4"], "q2": ["d3"]}
    new_rows, _, stats = build_sheet(edited, CORPUS, runs, depth=10, existing=rows)

    grades = {(r["query_id"], r["doc_id"]): r["relevant"] for r in new_rows}
    assert grades[("q1", "d1")] == "1"
    assert grades[("q1", "d2")] == "0"
    assert grades[("q1", "d4")] == ""
    assert grades[("q2", "d3")] == ""
    assert stats["grades_kept"] == 2
    assert stats["grades_dropped"] == 1


def test_sheet_to_qrels_validates_grades() -> None:
    rows = [
        {"row": "1", "query_id": "q1", "doc_id": "d1", "relevant": "1"},
        {"row": "2", "query_id": "q1", "doc_id": "d2", "relevant": "0"},
        {"row": "3", "query_id": "q2", "doc_id": "d3", "relevant": "0"},
    ]
    judgments, report = sheet_to_qrels(rows)
    assert judgments == [("q1", "d1", 1), ("q1", "d2", 0), ("q2", "d3", 0)]
    assert report["queries_without_relevant"] == ["q2"]

    with pytest.raises(SystemExit, match="1 or 0"):
        sheet_to_qrels([{"row": "1", "query_id": "q1", "doc_id": "d1", "relevant": "yes"}])
    with pytest.raises(SystemExit, match="not graded"):
        sheet_to_qrels([{"row": "1", "query_id": "q1", "doc_id": "d1", "relevant": ""}])
    judgments, report = sheet_to_qrels(
        [{"row": "1", "query_id": "q1", "doc_id": "d1", "relevant": ""}], allow_partial=True
    )
    assert judgments == [] and report["ungraded"] == 1


def test_run_file_round_trip(tmp_path: Path) -> None:
    rankings = {"q2": ["d3", "d1"], "q1": ["d2", "d4", "d1"]}
    path = tmp_path / "run.tsv"
    write_run(path, rankings)
    assert read_run(path) == rankings


def test_end_to_end_with_bm25(paths: PilotPaths) -> None:
    from eval.quality.offline import bm25_rankings

    _write_queries(
        paths.queries_csv,
        [
            {"query_id": "q1", "origin": "author", "text": "how deep can a trench be without protection"},
            {"query_id": "q2", "origin": "osha-loi", "text": "ladder height above landing"},
        ],
    )
    rankers = {"bm25": lambda c, ct, q, qt, k: bm25_rankings(c, ct, q, qt, k)}
    pilot.pool(paths, ["bm25"], depth=2, models_yaml=Path("models.yaml"), cache_dir=paths.results_dir, rankers=rankers)

    rows = pilot.read_sheet(paths.sheet)
    for row in rows:
        row["relevant"] = "1" if row["doc_id"] in ("d1", "d2") else "0"
    pilot.write_sheet(paths.sheet, rows)
    pilot.write_qrels(paths)
    pilot.score(paths)

    summary = (paths.results_dir / f"{pilot.DATASET_NAME}_summary.csv").read_text()
    assert "bm25" in summary
    assert (paths.results_dir / "stats" / f"{pilot.DATASET_NAME}__nDCGat10__systems.csv").exists()
    assert json.loads(paths.meta.read_text())["queries_by_origin"] == {"osha-loi": 1, "author": 1, "llm-draft": 0}
