from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from eval.quality.construction.freeze_gate1 import freeze
from eval.quality.construction.segment_passages import (
    Passage,
    chunk_paragraphs,
    extract_cfr_sections,
    limit_passages_by_section,
    token_count,
)


def test_chunk_paragraphs_respects_maximum_and_keeps_content() -> None:
    paragraphs = tuple(
        f"Sentence {index} contains enough repeated construction safety words to test chunking."
        for index in range(80)
    )

    chunks = chunk_paragraphs(paragraphs, minimum=100, maximum=140)

    assert len(chunks) > 1
    assert all(token_count(chunk) <= 140 for chunk in chunks)
    assert "Sentence 0" in chunks[0]
    assert "Sentence 79" in chunks[-1]


def test_extract_cfr_sections_keeps_only_part_1926(tmp_path: Path) -> None:
    xml_path = tmp_path / "title29.xml"
    xml_path.write_text(
        """
        <ECFR>
          <DIV8 TYPE="SECTION">
            <SECTNO>§ 1926.1</SECTNO>
            <SUBJECT>Purpose and scope.</SUBJECT>
            <P>Construction safety requirements apply.</P>
          </DIV8>
          <DIV8 TYPE="SECTION">
            <SECTNO>§ 1910.1</SECTNO>
            <SUBJECT>General industry.</SUBJECT>
            <P>This is outside the construction part.</P>
          </DIV8>
        </ECFR>
        """,
        encoding="utf-8",
    )

    sections = list(extract_cfr_sections(xml_path))

    assert len(sections) == 1
    assert sections[0].section_id == "§ 1926.1"
    assert sections[0].title == "§ 1926.1 Purpose and scope."
    assert sections[0].paragraphs == ("Construction safety requirements apply.",)


def test_passage_limit_keeps_complete_sections() -> None:
    passages = [
        Passage(f"doc-{index}", "source", section, "Title", "Text", 1)
        for index, section in enumerate(("a", "a", "b", "b", "c", "c"))
    ]

    limited = limit_passages_by_section(passages, maximum=4)

    selected_sections = {passage.section_id for passage in limited}
    assert len(limited) == 4
    assert all(
        sum(passage.section_id == section for passage in limited) == 2
        for section in selected_sections
    )


def _write_review(path: Path, id_column: str, row_id: str, decision: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[id_column, "decision"], delimiter="\t")
        writer.writeheader()
        writer.writerow({id_column: row_id, "decision": decision})


def test_freeze_requires_completed_human_reviews(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "construction"
    annotation_dir = dataset_dir / "annotation"
    dataset_dir.mkdir()
    (dataset_dir / "corpus.draft.jsonl").write_text(
        json.dumps({"_id": "doc-1", "title": "Title", "text": "Body"}) + "\n",
        encoding="utf-8",
    )
    (dataset_dir / "provenance.draft.tsv").write_text(
        "doc_id\tsource\n" "doc-1\tSource\n",
        encoding="utf-8",
    )
    _write_review(annotation_dir / "gate1_spot_check.tsv", "doc_id", "doc-1", "")
    _write_review(annotation_dir / "gate1_sources.tsv", "source_id", "source-1", "accept")

    with pytest.raises(ValueError, match="blank or invalid"):
        freeze(dataset_dir, reviewer="Human", approve=True)


def test_freeze_promotes_approved_drafts(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "construction"
    annotation_dir = dataset_dir / "annotation"
    dataset_dir.mkdir()
    (dataset_dir / "corpus.draft.jsonl").write_text(
        json.dumps({"_id": "doc-1", "title": "Title", "text": "Body"}) + "\n",
        encoding="utf-8",
    )
    (dataset_dir / "provenance.draft.tsv").write_text(
        "doc_id\tsource\n" "doc-1\tSource\n",
        encoding="utf-8",
    )
    _write_review(annotation_dir / "gate1_spot_check.tsv", "doc_id", "doc-1", "accept")
    _write_review(annotation_dir / "gate1_sources.tsv", "source_id", "source-1", "accept")

    record = freeze(dataset_dir, reviewer="Human Reviewer", approve=True)

    assert record["status"] == "frozen"
    assert record["corpus_count"] == 1
    assert (dataset_dir / "corpus.jsonl").exists()
    assert (dataset_dir / "provenance.tsv").exists()
    assert json.loads((dataset_dir / "gate1_freeze.json").read_text())["reviewer"] == "Human Reviewer"
