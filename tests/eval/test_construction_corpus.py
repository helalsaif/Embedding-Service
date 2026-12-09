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


@pytest.mark.parametrize(
    ("file_name", "expected"),
    [
        (
            "CSV-All-Semi-Filtered-Sentences-Text-Approved_Document_L_Volume_1_Content",
            "Approved Document L: Conservation of fuel and power — Volume 1: Dwellings "
            "(England Building Regulations)",
        ),
        (
            "CSV-All-Semi-Filtered-Sentences-Text-Approved_Document_ M_V2_Content",
            "Approved Document M: Access to and use of buildings — Volume 2: "
            "Buildings other than dwellings (England Building Regulations)",
        ),
        (
            "CSV-All-Semi-Filtered-Sentences-Text-Approved_Doc_G-Content",
            "Approved Document G: Sanitation, hot water safety and water efficiency "
            "(England Building Regulations)",
        ),
        (
            "CSV-All-Semi-Filtered-Sentences-Text-Doc_A",
            "Approved Document A: Structure (England Building Regulations)",
        ),
        (
            "CSV-All-Semi-Filtered-Sentences-Text-Approved_Document_R_vol_2-Content.txt",
            "Approved Document R: Infrastructure for electronic communications — Volume 2 "
            "(England Building Regulations)",
        ),
        (
            "CSV-All-Semi-Filtered-Sentences-Text-Something_Else-Content.txt",
            "England Building Regulations — Something Else",
        ),
    ],
)
def test_code_accord_title_is_readable(file_name: str, expected: str) -> None:
    from eval.quality.construction.segment_passages import code_accord_title

    assert code_accord_title(file_name) == expected


@pytest.mark.parametrize(
    ("line", "is_heading"),
    [
        ("120-2 Classifications Of Excavation.", True),
        ("SECTION 120 EXCAVATION AND EMBANKMENT", True),
        ("462-8.2.1.2 Tendons For Which Vacuum Assisted Filler Injection Will", True),
        ("120 VAC, supply the appropriate voltage converter.", False),
        ("431 Pipe Li", False),
        ("931 Metal Accessory Materials For Concrete Pavement ... 1071", False),
        ("105-8 Contractor Quality Control ......... 105-3", False),
    ],
)
def test_match_dot_heading(line: str, is_heading: bool) -> None:
    from eval.quality.construction.segment_passages import match_dot_heading

    assert (match_dot_heading(line) is not None) is is_heading


def test_split_dot_heading_moves_first_sentence_to_body() -> None:
    from eval.quality.construction.segment_passages import split_dot_heading

    assert split_dot_heading("Description. Furnish and install a device server") == (
        "Description.",
        "Furnish and install a device server",
    )
    assert split_dot_heading("Classifications Of Excavation.") == ("Classifications Of Excavation.", "")
