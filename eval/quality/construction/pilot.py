"""Construction retrieval pilot: build the dataset, pool candidates, grade, score.

The pilot is a small, single-annotator rehearsal of the WP1/WP2 pipeline on the
*draft* construction corpus. Its numbers are a trend check, not thesis results.

Workflow (each step is one command):

    init    copy the draft corpus into eval/datasets/construction-pilot/ and
            create an empty queries.csv for the human-written queries
    pool    run every pool system, save each system's ranked list, and write a
            blind grading sheet (passages shuffled per query, system names hidden)
    qrels   validate the graded sheet and write qrels.tsv (the answer key)
    score   score every pool system against qrels.tsv, then run the paired
            significance tests and an origin breakdown

Re-running `pool` after grading (for example with new queries or an extra
system) keeps every grade whose (query text, passage) pair is unchanged, so
grading work is never lost.

Usage:
    python -m eval.quality.construction.pilot init
    python -m eval.quality.construction.pilot pool --systems bm25 minilm mpnet multilingual
    python -m eval.quality.construction.pilot qrels
    python -m eval.quality.construction.pilot score
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

DATASET_NAME = "construction-pilot"
DATASETS_ROOT = Path("eval/datasets")
DRAFT_CORPUS = DATASETS_ROOT / "construction" / "corpus.draft.jsonl"
RESULTS_DIR = Path("eval/results/quality")
POOL_SEED = 20261208
DEFAULT_DEPTH = 10
DEFAULT_SYSTEMS = ("bm25", "minilm", "mpnet", "multilingual")

# Where each query came from. Reported separately by `score` so a subset that
# was not written by a person can be shown apart from (or excluded from) the rest.
ALLOWED_ORIGINS = ("osha-loi", "author", "llm-draft")
QUERY_COLUMNS = ("query_id", "origin", "text", "url", "notes")
SHEET_COLUMNS = ("row", "query_id", "query", "doc_id", "title", "passage", "relevant", "note")
_QUERY_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")

# Spreadsheet apps (Excel in particular) only read UTF-8 correctly with a BOM.
CSV_ENCODING = "utf-8-sig"


@dataclass(frozen=True)
class PilotPaths:
    dataset_dir: Path
    results_dir: Path

    @property
    def corpus(self) -> Path:
        return self.dataset_dir / "corpus.jsonl"

    @property
    def queries_csv(self) -> Path:
        return self.dataset_dir / "queries.csv"

    @property
    def queries_jsonl(self) -> Path:
        return self.dataset_dir / "queries.jsonl"

    @property
    def qrels(self) -> Path:
        return self.dataset_dir / "qrels.tsv"

    @property
    def meta(self) -> Path:
        return self.dataset_dir / "pilot_meta.json"

    @property
    def sheet(self) -> Path:
        return self.dataset_dir / "annotation" / "grading_sheet.csv"

    @property
    def pool_map(self) -> Path:
        # Which systems retrieved which passage. Kept out of the sheet so
        # grading stays blind; used afterwards for pool analysis.
        return self.dataset_dir / "annotation" / "pool_map.json"

    @property
    def runs_dir(self) -> Path:
        return self.results_dir / "runs" / DATASET_NAME


def default_paths() -> PilotPaths:
    return PilotPaths(dataset_dir=DATASETS_ROOT / DATASET_NAME, results_dir=RESULTS_DIR)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_meta(paths: PilotPaths) -> dict:
    if not paths.meta.exists():
        raise SystemExit(f"{paths.meta} not found. Run `init` first.")
    return json.loads(paths.meta.read_text(encoding="utf-8"))


def write_meta(paths: PilotPaths, meta: Mapping) -> None:
    paths.meta.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- init


def init_pilot(paths: PilotPaths, draft_corpus: Path = DRAFT_CORPUS, force: bool = False) -> None:
    if not draft_corpus.exists():
        raise SystemExit(f"Draft corpus not found: {draft_corpus}. Run segmentation first.")
    paths.dataset_dir.mkdir(parents=True, exist_ok=True)
    (paths.dataset_dir / "annotation").mkdir(exist_ok=True)

    if paths.corpus.exists() and not force:
        if sha256_file(paths.corpus) != sha256_file(draft_corpus):
            raise SystemExit(
                f"{paths.corpus} differs from the draft corpus. Grades may refer to old passages; "
                "re-run with --force only if you accept that."
            )
    shutil.copyfile(draft_corpus, paths.corpus)

    if not paths.queries_csv.exists():
        with paths.queries_csv.open("w", encoding=CSV_ENCODING, newline="") as handle:
            csv.writer(handle).writerow(QUERY_COLUMNS)
    if not paths.qrels.exists():
        paths.qrels.write_text("", encoding="utf-8")
    if not paths.queries_jsonl.exists():
        paths.queries_jsonl.write_text("", encoding="utf-8")

    meta = json.loads(paths.meta.read_text(encoding="utf-8")) if paths.meta.exists() else {}
    meta.update(
        {
            "dataset": DATASET_NAME,
            "status": "pilot: draft corpus (Gate 1 not frozen), single annotator",
            "corpus_source": str(draft_corpus),
            "corpus_sha256": sha256_file(paths.corpus),
            "corpus_passages": sum(1 for line in paths.corpus.open(encoding="utf-8") if line.strip()),
        }
    )
    write_meta(paths, meta)
    print(f"Pilot dataset ready in {paths.dataset_dir} ({meta['corpus_passages']} passages).")
    print(f"Next: add queries to {paths.queries_csv}, then run `pool`.")


# ------------------------------------------------------------------------ queries


@dataclass(frozen=True)
class Query:
    query_id: str
    origin: str
    text: str
    url: str
    notes: str


def load_queries(queries_csv: Path) -> list[Query]:
    """Read and validate the human-edited query list. Raises with every problem found."""
    if not queries_csv.exists():
        raise SystemExit(f"{queries_csv} not found. Run `init` first.")
    with queries_csv.open("r", encoding=CSV_ENCODING, newline="") as handle:
        reader = csv.DictReader(handle)
        missing = [c for c in QUERY_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise SystemExit(f"{queries_csv} is missing columns: {missing}")
        rows = [row for row in reader if any((v or "").strip() for v in row.values())]

    problems: list[str] = []
    queries: list[Query] = []
    seen_ids: set[str] = set()
    seen_texts: dict[str, str] = {}
    for line_no, row in enumerate(rows, start=2):
        qid = (row.get("query_id") or "").strip()
        origin = (row.get("origin") or "").strip()
        text = " ".join((row.get("text") or "").split())
        if not qid or not _QUERY_ID_RE.match(qid):
            problems.append(f"line {line_no}: query_id '{qid}' must be letters, digits, '-' or '_'")
        elif qid in seen_ids:
            problems.append(f"line {line_no}: duplicate query_id '{qid}'")
        if origin not in ALLOWED_ORIGINS:
            problems.append(f"line {line_no}: origin '{origin}' must be one of {list(ALLOWED_ORIGINS)}")
        if not text:
            problems.append(f"line {line_no}: empty text")
        elif text.lower() in seen_texts:
            problems.append(f"line {line_no}: same text as query '{seen_texts[text.lower()]}'")
        seen_ids.add(qid)
        seen_texts.setdefault(text.lower(), qid)
        queries.append(
            Query(qid, origin, text, (row.get("url") or "").strip(), (row.get("notes") or "").strip())
        )

    if problems:
        raise SystemExit("Problems in queries.csv:\n  " + "\n  ".join(problems))
    if not queries:
        raise SystemExit(f"No queries in {queries_csv}. Add some, then re-run.")
    return queries


def write_queries_jsonl(queries: Sequence[Query], path: Path) -> None:
    lines = [
        json.dumps(
            {"_id": q.query_id, "text": q.text, "metadata": {"origin": q.origin, "url": q.url}},
            ensure_ascii=False,
        )
        for q in queries
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ------------------------------------------------------------------------ corpus


def load_corpus(corpus_path: Path) -> list[dict]:
    rows = [json.loads(line) for line in corpus_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise SystemExit(f"Corpus is empty: {corpus_path}")
    return rows


# --------------------------------------------------------------------------- runs

Rankings = dict[str, list[str]]
RankFn = Callable[[list[str], list[str], list[str], list[str], int], Rankings]


def write_run(path: Path, rankings: Mapping[str, Sequence[str]]) -> None:
    """One ranked list per query: TSV with query_id, rank (1-based), doc_id."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(("query_id", "rank", "doc_id"))
        for qid in sorted(rankings):
            for rank, doc_id in enumerate(rankings[qid], start=1):
                writer.writerow((qid, rank, doc_id))


def system_ranker(system: str, models_yaml: Path, cache_dir: Path, corpus_sha: str, batch_size: int) -> RankFn:
    """Return a function producing top-k rankings for one pool system.

    Uses the offline path (same protocol, ranking and tie-breaking as the
    service path). The corpus vector cache is keyed on the corpus checksum
    only, so editing queries does not re-encode the corpus.
    """
    from eval.quality.offline import bm25_rankings, dense_encoder, load_model_entry
    from eval.quality.run_quality import _cache_path, embed_with_cache, retrieve_rankings

    if system == "bm25":
        return lambda cids, ctexts, qids, qtexts, k: bm25_rankings(cids, ctexts, qids, qtexts, k)

    entry = load_model_entry(models_yaml, system)
    encode = dense_encoder(entry["hf_model_id"], batch_size)
    qp, pp = entry["query_prefix"], entry["passage_prefix"]

    def _rank(cids: list[str], ctexts: list[str], qids: list[str], qtexts: list[str], k: int) -> Rankings:
        corpus_vectors, _ = embed_with_cache(
            encode,
            _cache_path(cache_dir, f"{DATASET_NAME}-corpus", corpus_sha, system, "corpus", prefix=pp, source="pool"),
            cids,
            [pp + t for t in ctexts],
        )
        query_vectors = encode([qp + t for t in qtexts])
        return retrieve_rankings(cids, corpus_vectors, qids, query_vectors, k)

    return _rank


# -------------------------------------------------------------------------- pool


def _flatten(text: str) -> str:
    """Single-line text so the sheet survives spreadsheet apps; paragraph breaks become ' ¶ '."""
    paragraphs = [" ".join(p.split()) for p in re.split(r"\n\s*\n", text)]
    return " ¶ ".join(p for p in paragraphs if p)


def read_sheet(sheet_path: Path) -> list[dict[str, str]]:
    if not sheet_path.exists():
        return []
    with sheet_path.open("r", encoding=CSV_ENCODING, newline="") as handle:
        return list(csv.DictReader(handle))


def build_sheet(
    queries: Sequence[Query],
    corpus: Sequence[dict],
    runs: Mapping[str, Rankings],
    depth: int,
    existing: Iterable[Mapping[str, str]] = (),
    seed: int = POOL_SEED,
) -> tuple[list[dict[str, str]], dict, dict[str, int]]:
    """Pool the top-`depth` of every run into a blind grading sheet.

    Passages are shuffled per query with a seed derived from the query id, so
    the order is reproducible and carries no hint of which system found them.
    Grades from `existing` are kept when the query text and passage are unchanged.
    """
    by_id = {str(row["_id"]): row for row in corpus}
    previous = {(r.get("query_id", ""), r.get("doc_id", "")): r for r in existing}

    rows: list[dict[str, str]] = []
    pool_map: dict[str, dict[str, dict[str, int]]] = {}
    stats = {"pairs": 0, "grades_kept": 0, "grades_dropped": 0}
    for query in queries:
        found: dict[str, dict[str, int]] = {}
        for system in sorted(runs):
            for rank, doc_id in enumerate(runs[system].get(query.query_id, [])[:depth], start=1):
                found.setdefault(doc_id, {})[system] = rank
        pool_map[query.query_id] = found

        doc_ids = sorted(found)
        rng = random.Random(f"{seed}:{query.query_id}")
        rng.shuffle(doc_ids)
        for doc_id in doc_ids:
            doc = by_id[doc_id]
            relevant, note = "", ""
            old = previous.get((query.query_id, doc_id))
            if old is not None and (old.get("relevant") or old.get("note")):
                if " ".join((old.get("query") or "").split()) == query.text:
                    relevant, note = old.get("relevant", ""), old.get("note", "")
                    stats["grades_kept"] += 1
                else:
                    stats["grades_dropped"] += 1
            rows.append(
                {
                    "query_id": query.query_id,
                    "query": query.text,
                    "doc_id": doc_id,
                    "title": _flatten(str(doc.get("title", ""))),
                    "passage": _flatten(str(doc.get("text", ""))),
                    "relevant": relevant,
                    "note": note,
                }
            )
    for index, row in enumerate(rows, start=1):
        row["row"] = str(index)
    stats["pairs"] = len(rows)
    return rows, pool_map, stats


def write_sheet(sheet_path: Path, rows: Sequence[Mapping[str, str]]) -> None:
    sheet_path.parent.mkdir(parents=True, exist_ok=True)
    with sheet_path.open("w", encoding=CSV_ENCODING, newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SHEET_COLUMNS, quoting=csv.QUOTE_ALL)
        writer.writeheader()
        for row in rows:
            writer.writerow({c: row.get(c, "") for c in SHEET_COLUMNS})


def pool(
    paths: PilotPaths,
    systems: Sequence[str],
    depth: int,
    models_yaml: Path,
    cache_dir: Path,
    batch_size: int = 32,
    rankers: Mapping[str, RankFn] | None = None,
) -> dict[str, int]:
    meta = read_meta(paths)
    if sha256_file(paths.corpus) != meta["corpus_sha256"]:
        raise SystemExit(f"{paths.corpus} changed since `init`; grades would not line up. Re-run `init --force`.")
    queries = load_queries(paths.queries_csv)
    write_queries_jsonl(queries, paths.queries_jsonl)
    corpus = load_corpus(paths.corpus)

    from eval.quality.run_quality import compose_corpus_text

    cids = [str(row["_id"]) for row in corpus]
    ctexts = [compose_corpus_text(row) for row in corpus]
    qids = [q.query_id for q in queries]
    qtexts = [q.text for q in queries]

    runs: dict[str, Rankings] = {}
    for system in systems:
        rank_fn = (rankers or {}).get(system) or system_ranker(
            system, models_yaml, cache_dir, meta["corpus_sha256"], batch_size
        )
        print(f"Ranking with {system} ...")
        runs[system] = rank_fn(cids, ctexts, qids, qtexts, depth)
        write_run(paths.runs_dir / f"{system}.tsv", runs[system])

    rows, pool_map, stats = build_sheet(queries, corpus, runs, depth, existing=read_sheet(paths.sheet))
    write_sheet(paths.sheet, rows)
    paths.pool_map.write_text(json.dumps(pool_map, indent=1, sort_keys=True) + "\n", encoding="utf-8")

    meta.update(
        {
            "pool_systems": list(systems),
            "pool_depth": depth,
            "pool_seed": POOL_SEED,
            "queries": len(queries),
            "queries_by_origin": {o: sum(q.origin == o for q in queries) for o in ALLOWED_ORIGINS},
            "pooled_pairs": stats["pairs"],
        }
    )
    write_meta(paths, meta)

    graded = sum(1 for r in rows if r["relevant"] in ("0", "1"))
    print(
        f"Grading sheet: {paths.sheet}\n"
        f"  {len(queries)} queries, {stats['pairs']} passages to grade "
        f"(avg {stats['pairs'] / len(queries):.1f} per query), {graded} already graded."
    )
    if stats["grades_dropped"]:
        print(f"  WARNING: {stats['grades_dropped']} old grades dropped because their query text changed.")
    return stats


# ------------------------------------------------------------------------- qrels


def sheet_to_qrels(rows: Sequence[Mapping[str, str]], allow_partial: bool = False) -> tuple[list[tuple[str, str, int]], dict]:
    """Validate grades and return (query_id, doc_id, 0|1) judgments plus a report."""
    bad, ungraded, judgments = [], [], []
    for row in rows:
        value = (row.get("relevant") or "").strip()
        where = f"row {row.get('row', '?')} ({row.get('query_id')}, {row.get('doc_id')})"
        if value == "":
            ungraded.append(where)
        elif value in ("0", "1"):
            judgments.append((row["query_id"], row["doc_id"], int(value)))
        else:
            bad.append(f"{where}: '{value}'")
    if bad:
        raise SystemExit("Grades must be 1 or 0:\n  " + "\n  ".join(bad[:30]))
    if ungraded and not allow_partial:
        raise SystemExit(
            f"{len(ungraded)} rows are not graded yet (first: {ungraded[0]}). "
            "Finish grading, or pass --allow-partial to score with what you have."
        )

    relevant_per_query: dict[str, int] = {}
    for qid, _, rel in judgments:
        relevant_per_query[qid] = relevant_per_query.get(qid, 0) + rel
    all_queries = sorted({row["query_id"] for row in rows})
    report = {
        "judged": len(judgments),
        "ungraded": len(ungraded),
        "relevant": sum(rel for _, _, rel in judgments),
        "queries": len(all_queries),
        "queries_without_relevant": [q for q in all_queries if relevant_per_query.get(q, 0) == 0],
    }
    return judgments, report


def write_qrels(paths: PilotPaths, allow_partial: bool = False) -> dict:
    rows = read_sheet(paths.sheet)
    if not rows:
        raise SystemExit(f"No grading sheet at {paths.sheet}. Run `pool` first.")
    judgments, report = sheet_to_qrels(rows, allow_partial)
    with paths.qrels.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        for qid, doc_id, rel in sorted(judgments):
            writer.writerow((qid, doc_id, rel))

    meta = read_meta(paths)
    meta["qrels"] = {k: v for k, v in report.items() if k != "queries_without_relevant"}
    meta["qrels"]["queries_without_relevant"] = len(report["queries_without_relevant"])
    write_meta(paths, meta)

    print(
        f"Wrote {paths.qrels}: {report['judged']} judgments, {report['relevant']} relevant, "
        f"{report['queries']} queries."
    )
    if report["ungraded"]:
        print(f"  NOTE: {report['ungraded']} ungraded rows left out (treated as not judged).")
    if report["queries_without_relevant"]:
        print(
            "  NOTE: no relevant passage found for "
            f"{report['queries_without_relevant']}; these are excluded from the metrics "
            "(standard practice) and should be reported."
        )
    return report


# ------------------------------------------------------------------------- score


def origin_breakdown(per_query: Mapping[str, pd.DataFrame], origins: Mapping[str, str], metric: str) -> pd.DataFrame:
    rows = []
    for system, frame in per_query.items():
        values = frame.set_index("query_id")[metric]
        for origin in sorted(set(origins.values())):
            subset = values[[origins.get(q) == origin for q in values.index]]
            if len(subset):
                rows.append({"system": system, "origin": origin, "queries": len(subset), "mean": float(subset.mean())})
    return pd.DataFrame(rows)


def read_run(path: Path) -> Rankings:
    ranked: dict[str, list[tuple[int, str]]] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            ranked.setdefault(row["query_id"], []).append((int(row["rank"]), row["doc_id"]))
    return {qid: [doc for _, doc in sorted(pairs)] for qid, pairs in ranked.items()}


def score(paths: PilotPaths) -> None:
    """Score the exact ranked lists that were pooled, so scores match what was graded."""
    from eval.quality.run_quality import load_qrels, score_rankings, write_per_query
    from eval.quality.stats import compare_systems

    meta = read_meta(paths)
    if not paths.qrels.read_text(encoding="utf-8").strip():
        raise SystemExit("qrels.tsv is empty. Grade the sheet and run `qrels` first.")
    qrels = load_qrels(paths.qrels)
    systems = meta.get("pool_systems") or []
    if not systems:
        raise SystemExit("No pool systems recorded. Run `pool` first.")

    per_query: dict[str, pd.DataFrame] = {}
    summary_rows = []
    for system in systems:
        rankings = read_run(paths.runs_dir / f"{system}.tsv")
        means, values = score_rankings(rankings, qrels, [1, 5, 10], include_ndcg=True)
        csv_path = write_per_query(paths.results_dir / "per_query", DATASET_NAME, f"pilot-{system}", values)
        per_query[system] = pd.read_csv(csv_path, dtype={"query_id": str})
        summary_rows.append({"system": system, **means})
    summary_csv = paths.results_dir / f"{DATASET_NAME}_summary.csv"
    pd.DataFrame(summary_rows).to_csv(summary_csv, index=False)

    stats_dir = paths.results_dir / "stats"
    stats_dir.mkdir(parents=True, exist_ok=True)
    origins = {q.query_id: q.origin for q in load_queries(paths.queries_csv)}

    for metric in ("nDCG@10", "recall@10"):
        summary, pairs = compare_systems(per_query, metric)
        stem = f"{DATASET_NAME}__{metric.replace('@', 'at')}"
        summary.to_csv(stats_dir / f"{stem}__systems.csv", index=False)
        pairs.to_csv(stats_dir / f"{stem}__pairs.csv", index=False)
        breakdown = origin_breakdown(per_query, origins, metric)
        breakdown.to_csv(stats_dir / f"{stem}__by_origin.csv", index=False)
        with pd.option_context("display.width", 200, "display.max_columns", 20, "display.precision", 4):
            print(f"\n=== {metric} (pilot: single annotator, draft corpus) ===")
            print(summary.to_string(index=False))
            print()
            print(pairs.to_string(index=False))
            if breakdown["origin"].nunique() > 1:
                print()
                print(breakdown.to_string(index=False))
    print(f"\nStats written to {stats_dir}")


# -------------------------------------------------------------------------- main


def main() -> None:
    parser = argparse.ArgumentParser(description="Construction retrieval pilot.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="Create the pilot dataset folder from the draft corpus.")
    p_init.add_argument("--force", action="store_true", help="Overwrite a pilot corpus that differs from the draft.")

    p_pool = sub.add_parser("pool", help="Rank with every system and write the blind grading sheet.")
    p_pool.add_argument("--systems", nargs="+", default=list(DEFAULT_SYSTEMS))
    p_pool.add_argument("--depth", type=int, default=DEFAULT_DEPTH)
    p_pool.add_argument("--batch-size", type=int, default=32)

    p_qrels = sub.add_parser("qrels", help="Turn the graded sheet into qrels.tsv.")
    p_qrels.add_argument("--allow-partial", action="store_true")

    sub.add_parser("score", help="Score the pooled rankings and run significance tests.")

    p_pool.add_argument("--models-yaml", default=Path("models.yaml"), type=Path)
    p_pool.add_argument("--cache-dir", default=Path("eval/results/vector_cache"), type=Path)

    args = parser.parse_args()
    paths = default_paths()
    if args.command == "init":
        init_pilot(paths, force=args.force)
    elif args.command == "pool":
        pool(paths, args.systems, args.depth, args.models_yaml, args.cache_dir, args.batch_size)
    elif args.command == "qrels":
        write_qrels(paths, allow_partial=args.allow_partial)
    elif args.command == "score":
        score(paths)


if __name__ == "__main__":
    main()
