from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

from eval.common.config import load_config


def sha256_of_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _find_scifact_root(extracted_root: Path) -> Path:
    candidates = [
        extracted_root / "scifact",
        extracted_root,
    ]
    for candidate in candidates:
        if (candidate / "corpus.jsonl").exists():
            return candidate
    for nested in extracted_root.rglob("corpus.jsonl"):
        return nested.parent
    raise FileNotFoundError("Could not locate SciFact corpus.jsonl inside extracted archive.")


def build_scifact_dataset(datasets_root: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    ds_cfg = cfg["datasets"]["scifact"]
    source_url = str(ds_cfg["source_url"])
    expected_sha = str(ds_cfg.get("expected_zip_sha256", "")).strip()

    out_dir = datasets_root / "scifact"
    raw_dir = out_dir / "raw"
    extracted_dir = raw_dir / "extracted"
    zip_path = raw_dir / "scifact.zip"

    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    if not zip_path.exists():
        print(f"Downloading SciFact from {source_url}")
        urllib.request.urlretrieve(source_url, zip_path)

    actual_sha = sha256_of_file(zip_path)
    if expected_sha and actual_sha != expected_sha:
        raise ValueError(
            f"SciFact zip checksum mismatch. expected={expected_sha} actual={actual_sha}"
        )

    if extracted_dir.exists():
        shutil.rmtree(extracted_dir)
    extracted_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as archive:
        archive.extractall(extracted_dir)

    src_root = _find_scifact_root(extracted_dir)
    src_corpus = src_root / "corpus.jsonl"
    src_queries = src_root / "queries.jsonl"
    src_qrels_test = src_root / "qrels" / "test.tsv"

    if not src_qrels_test.exists():
        raise FileNotFoundError(f"Missing expected qrels file: {src_qrels_test}")

    qrels_rows: list[tuple[str, str, int]] = []
    query_ids_in_test: set[str] = set()
    with src_qrels_test.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        required = {"query-id", "corpus-id", "score"}
        if not required.issubset(reader.fieldnames or set()):
            raise ValueError(f"Unexpected qrels header in {src_qrels_test}: {reader.fieldnames}")
        for row in reader:
            qid = str(row["query-id"])
            cid = str(row["corpus-id"])
            score = int(row["score"])
            qrels_rows.append((qid, cid, score))
            query_ids_in_test.add(qid)

    out_corpus = out_dir / "corpus.jsonl"
    out_queries = out_dir / "queries.jsonl"
    out_qrels = out_dir / "qrels.tsv"
    out_meta = out_dir / "metadata.json"

    shutil.copyfile(src_corpus, out_corpus)

    query_count = 0
    with src_queries.open("r", encoding="utf-8") as in_handle, out_queries.open(
        "w", encoding="utf-8"
    ) as out_handle:
        for line in in_handle:
            item = json.loads(line)
            if str(item["_id"]) in query_ids_in_test:
                out_handle.write(json.dumps(item, ensure_ascii=True) + "\n")
                query_count += 1

    with out_qrels.open("w", encoding="utf-8") as handle:
        for qid, cid, score in qrels_rows:
            handle.write(f"{qid}\t{cid}\t{score}\n")

    corpus_count = sum(1 for _ in out_corpus.open("r", encoding="utf-8"))
    metadata = {
        "name": "scifact",
        "source_url": source_url,
        "zip_sha256": actual_sha,
        "counts": {
            "corpus": corpus_count,
            "queries": query_count,
            "qrels": len(qrels_rows),
        },
        "notes": "SciFact test split from BEIR archive; queries filtered to qrels/test.tsv.",
    }
    out_meta.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def build_construction_dataset(datasets_root: Path) -> dict[str, Any]:
    out_dir = datasets_root / "construction-mini"
    out_dir.mkdir(parents=True, exist_ok=True)

    corpus = [
        {"_id": "doc-001", "title": "Concrete Curing", "text": "Concrete should be kept moist for at least 7 days to improve strength gain."},
        {"_id": "doc-002", "title": "Rebar Placement", "text": "Rebar must be tied securely and maintain the specified concrete cover."},
        {"_id": "doc-003", "title": "Site Safety PPE", "text": "Workers on site wear hard hats, high visibility vests, gloves, and protective boots."},
        {"_id": "doc-004", "title": "RFI Workflow", "text": "A request for information is submitted, reviewed by the architect, and answered before field execution."},
        {"_id": "doc-005", "title": "Submittal Review", "text": "Submittals include product data and shop drawings and require approval before procurement."},
        {"_id": "doc-006", "title": "Change Orders", "text": "Change orders document scope, schedule impact, and cost adjustments after approval."},
        {"_id": "doc-007", "title": "Schedule Float", "text": "Float is the amount of time a task can slip without delaying the project completion date."},
        {"_id": "doc-008", "title": "Daily Log", "text": "Daily logs capture manpower, weather, deliveries, and notable events at the jobsite."},
        {"_id": "doc-009", "title": "Punch List", "text": "Punch list items are deficiencies to correct before substantial completion and handover."},
        {"_id": "doc-010", "title": "Permit Inspections", "text": "Inspection milestones must be passed before work can continue to the next phase."},
    ]
    queries = [
        {"_id": "q-001", "text": "How long should concrete be cured?"},
        {"_id": "q-002", "text": "What information is included in a change order?"},
        {"_id": "q-003", "text": "What is required in PPE on site?"},
        {"_id": "q-004", "text": "When can procurement start for materials?"},
        {"_id": "q-005", "text": "What does float mean in a schedule?"},
        {"_id": "q-006", "text": "What needs to be done before handover?"},
    ]
    qrels = [
        ("q-001", "doc-001", 1),
        ("q-002", "doc-006", 1),
        ("q-003", "doc-003", 1),
        ("q-004", "doc-005", 1),
        ("q-005", "doc-007", 1),
        ("q-006", "doc-009", 1),
    ]

    (out_dir / "corpus.jsonl").write_text(
        "".join(json.dumps(item, ensure_ascii=True) + "\n" for item in corpus),
        encoding="utf-8",
    )
    (out_dir / "queries.jsonl").write_text(
        "".join(json.dumps(item, ensure_ascii=True) + "\n" for item in queries),
        encoding="utf-8",
    )
    (out_dir / "qrels.tsv").write_text(
        "".join(f"{qid}\t{cid}\t{score}\n" for qid, cid, score in qrels),
        encoding="utf-8",
    )

    protocol = (
        "Labeling protocol:\n"
        "1) Drafted queries from realistic PM/superintendent information needs.\n"
        "2) Assigned one primary relevant passage per query from the mini corpus.\n"
        "3) Marked relevance as binary (1 = relevant) for transparency and repeatability.\n"
        "4) Dataset is illustrative only and not used as the primary thesis benchmark.\n"
        "5) Documents are embedded as (title + ' ' + text).strip(), matching the BEIR/MTEB corpus convention.\n"
    )
    (out_dir / "README.md").write_text(protocol, encoding="utf-8")

    metadata = {
        "name": "construction-mini",
        "counts": {"corpus": len(corpus), "queries": len(queries), "qrels": len(qrels)},
        "notes": "Tiny domain-flavored illustrative set with documented binary labeling protocol.",
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Build evaluation datasets.")
    parser.add_argument("--config", default="eval/config.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    datasets_root = Path(str(config["datasets"]["root_dir"]))
    datasets_root.mkdir(parents=True, exist_ok=True)

    scifact_meta = build_scifact_dataset(datasets_root, config)
    construction_meta = build_construction_dataset(datasets_root)

    print("Datasets ready:")
    print(json.dumps({"scifact": scifact_meta, "construction-mini": construction_meta}, indent=2))


if __name__ == "__main__":
    main()
