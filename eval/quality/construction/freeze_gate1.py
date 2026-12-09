from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from eval.quality.construction.ingest_sources import file_digest


DEFAULT_DATASET_DIR = Path("eval/datasets/construction")
ACCEPTED_DECISIONS = {"accept", "accepted", "yes", "y"}
REJECTED_DECISIONS = {"reject", "rejected", "no", "n"}


def _read_tsv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing Gate 1 review file: {path}")
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def _validate_review(path: Path, id_column: str) -> list[dict[str, str]]:
    rows = _read_tsv(path)
    if not rows:
        raise ValueError(f"Gate 1 review has no rows: {path}")

    incomplete: list[str] = []
    rejected: list[str] = []
    for row in rows:
        row_id = row.get(id_column, "<missing id>")
        decision = row.get("decision", "").strip().lower()
        if decision in REJECTED_DECISIONS:
            rejected.append(row_id)
        elif decision not in ACCEPTED_DECISIONS:
            incomplete.append(row_id)
    if rejected:
        raise ValueError(
            f"Gate 1 has rejected rows in {path}: {', '.join(rejected)}. "
            "Remove or exclude them, regenerate the draft, and review the replacement sample."
        )
    if incomplete:
        raise ValueError(
            f"Gate 1 has blank or invalid decisions in {path}: {', '.join(incomplete)}. "
            "Use 'accept' or 'reject' only."
        )
    return rows


def _load_corpus_ids(path: Path) -> list[str]:
    ids: list[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            try:
                item = json.loads(line)
                doc_id = str(item["_id"])
            except (json.JSONDecodeError, KeyError) as exc:
                raise ValueError(f"Invalid corpus row {path}:{line_number}") from exc
            ids.append(doc_id)
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate document ids in {path}")
    return ids


def _load_provenance_ids(path: Path) -> list[str]:
    rows = _read_tsv(path)
    ids = [row.get("doc_id", "") for row in rows]
    if any(not doc_id for doc_id in ids):
        raise ValueError(f"Missing doc_id in {path}")
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate document ids in {path}")
    return ids


def _id_checksum(ids: list[str]) -> str:
    digest = hashlib.sha256()
    for doc_id in sorted(ids):
        digest.update(doc_id.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def freeze(dataset_dir: Path, *, reviewer: str, approve: bool) -> dict[str, Any]:
    if not approve:
        raise ValueError(
            "Freezing requires the human reviewer to pass --approve after completing Gate 1."
        )
    reviewer = reviewer.strip()
    if not reviewer:
        raise ValueError("A non-empty human reviewer name is required.")

    annotation_dir = dataset_dir / "annotation"
    spot_check_path = annotation_dir / "gate1_spot_check.tsv"
    source_review_path = annotation_dir / "gate1_sources.tsv"
    draft_corpus = dataset_dir / "corpus.draft.jsonl"
    draft_provenance = dataset_dir / "provenance.draft.tsv"
    if not draft_corpus.exists() or not draft_provenance.exists():
        raise FileNotFoundError("Draft corpus/provenance missing; run segment_passages.py first.")

    spot_check = _validate_review(spot_check_path, "doc_id")
    source_review = _validate_review(source_review_path, "source_id")
    corpus_ids = _load_corpus_ids(draft_corpus)
    provenance_ids = _load_provenance_ids(draft_provenance)
    if corpus_ids != provenance_ids:
        raise ValueError("Draft corpus and provenance document ids are not identical and ordered.")

    corpus_path = dataset_dir / "corpus.jsonl"
    provenance_path = dataset_dir / "provenance.tsv"
    shutil.copyfile(draft_corpus, corpus_path)
    shutil.copyfile(draft_provenance, provenance_path)
    frozen_at = datetime.now(UTC).replace(microsecond=0).isoformat()
    freeze_record: dict[str, Any] = {
        "schema_version": 1,
        "gate": "HITL Gate 1",
        "status": "frozen",
        "reviewer": reviewer,
        "frozen_at": frozen_at,
        "corpus_count": len(corpus_ids),
        "corpus_ids_sha256": _id_checksum(corpus_ids),
        "corpus_sha256": file_digest(corpus_path),
        "provenance_sha256": file_digest(provenance_path),
        "spot_check_rows": len(spot_check),
        "spot_check_sha256": file_digest(spot_check_path),
        "source_review_rows": len(source_review),
        "source_review_sha256": file_digest(source_review_path),
    }
    (dataset_dir / "gate1_freeze.json").write_text(
        json.dumps(freeze_record, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"Gate 1 frozen by {reviewer}: {len(corpus_ids)} corpus ids "
        f"({freeze_record['corpus_ids_sha256']})"
    )
    return freeze_record


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate human Gate 1 reviews and freeze the construction corpus id list."
    )
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--reviewer", required=True, help="Name of the human Gate 1 reviewer.")
    parser.add_argument(
        "--approve",
        action="store_true",
        help="Explicitly attest that the human reviewer completed and approved Gate 1.",
    )
    args = parser.parse_args()
    freeze(args.dataset_dir, reviewer=args.reviewer, approve=args.approve)


if __name__ == "__main__":
    main()
