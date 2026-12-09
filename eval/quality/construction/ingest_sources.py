from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import TypedDict, cast


DEFAULT_DATASET_DIR = Path("eval/datasets/construction")
USER_AGENT = "embedding-service-construction-dataset/1.0"


class SourceSpec(TypedDict, total=False):
    id: str
    name: str
    url: str
    filename: str
    format: str
    license: str
    license_url: str
    expected_checksum: str
    max_passages: int


class IngestedSource(SourceSpec):
    retrieved: str
    sha256: str
    bytes: int


def file_digest(path: Path, algorithm: str = "sha256") -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_sources(path: Path) -> list[SourceSpec]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1:
        raise ValueError(f"Unsupported source manifest schema in {path}")

    sources = cast(list[SourceSpec], payload.get("sources"))
    if not sources:
        raise ValueError(f"No sources configured in {path}")

    required = {"id", "name", "url", "filename", "format", "license", "license_url"}
    ids: set[str] = set()
    filenames: set[str] = set()
    for source in sources:
        missing = required - source.keys()
        if missing:
            raise ValueError(f"Source is missing {sorted(missing)}: {source}")
        source_id = source["id"]
        filename = source["filename"]
        if source_id in ids:
            raise ValueError(f"Duplicate source id: {source_id}")
        if filename in filenames:
            raise ValueError(f"Duplicate raw filename: {filename}")
        ids.add(source_id)
        filenames.add(filename)
    return sources


def verify_expected_checksum(path: Path, expected: str) -> None:
    try:
        algorithm, expected_digest = expected.split(":", maxsplit=1)
    except ValueError as exc:
        raise ValueError(f"Expected checksum must be '<algorithm>:<digest>': {expected}") from exc
    actual = file_digest(path, algorithm)
    if actual.lower() != expected_digest.lower():
        raise ValueError(
            f"Checksum mismatch for {path}: expected {expected}, got {algorithm}:{actual}"
        )


def download(
    source: SourceSpec,
    raw_dir: Path,
    *,
    force: bool = False,
    timeout: float = 300,
    retries: int = 3,
) -> Path:
    destination = raw_dir / source["filename"]
    if destination.exists() and not force:
        expected = source.get("expected_checksum")
        if expected:
            verify_expected_checksum(destination, expected)
        return destination

    raw_dir.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(
        source["url"],
        headers={"User-Agent": USER_AGENT, "Accept": "*/*"},
    )
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".download", dir=raw_dir
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        for attempt in range(1, retries + 1):
            try:
                with urllib.request.urlopen(request, timeout=timeout) as response, temporary.open(
                    "wb"
                ) as output:
                    shutil.copyfileobj(response, output, length=1024 * 1024)
                break
            except OSError:
                temporary.unlink(missing_ok=True)
                if attempt == retries:
                    raise
                time.sleep(2 ** (attempt - 1))
        expected = source.get("expected_checksum")
        if expected:
            verify_expected_checksum(temporary, expected)
        temporary.replace(destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return destination


def _write_manifest(path: Path, items: list[IngestedSource], generated_at: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "generated_at": generated_at,
                "sources": items,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )


def ingest(
    dataset_dir: Path,
    *,
    source_ids: set[str] | None = None,
    force: bool = False,
    timeout: float = 300,
    retries: int = 3,
) -> list[IngestedSource]:
    sources_path = dataset_dir / "sources.json"
    raw_dir = dataset_dir / "raw"
    configured = load_sources(sources_path)
    known_ids = {source["id"] for source in configured}
    unknown = (source_ids or set()) - known_ids
    if unknown:
        raise ValueError(f"Unknown source id(s): {', '.join(sorted(unknown))}")
    selected = [
        source for source in configured if source_ids is None or source["id"] in source_ids
    ]

    manifest_path = raw_dir / "manifest.json"
    existing_by_id: dict[str, IngestedSource] = {}
    if manifest_path.exists():
        existing_payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        existing_by_id = {
            item["id"]: cast(IngestedSource, item)
            for item in existing_payload.get("sources", [])
        }

    retrieval_time = datetime.now(UTC).replace(microsecond=0).isoformat()
    for source in selected:
        path = download(
            source,
            raw_dir,
            force=force,
            timeout=timeout,
            retries=retries,
        )
        item = cast(IngestedSource, dict(source))
        item.update(
            {
                "retrieved": retrieval_time,
                "sha256": file_digest(path),
                "bytes": path.stat().st_size,
            }
        )
        existing_by_id[source["id"]] = item
        print(f"ready {source['id']}: {path} ({item['bytes']} bytes)")
        current_items = [
            existing_by_id[configured_source["id"]]
            for configured_source in configured
            if configured_source["id"] in existing_by_id
        ]
        _write_manifest(manifest_path, current_items, retrieval_time)

    ingested = [existing_by_id[source["id"]] for source in configured if source["id"] in existing_by_id]
    _write_manifest(manifest_path, ingested, retrieval_time)
    return ingested


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download the configured public construction corpus sources."
    )
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument(
        "--source",
        action="append",
        dest="sources",
        help="Download only this source id; repeat to select multiple sources.",
    )
    parser.add_argument("--force", action="store_true", help="Redownload existing raw files.")
    parser.add_argument("--timeout", type=float, default=300, help="Per-request timeout in seconds.")
    parser.add_argument("--retries", type=int, default=3, help="Download attempts per source.")
    args = parser.parse_args()

    items = ingest(
        args.dataset_dir,
        source_ids=set(args.sources) if args.sources else None,
        force=args.force,
        timeout=args.timeout,
        retries=args.retries,
    )
    print(f"raw manifest contains {len(items)} source(s)")


if __name__ == "__main__":
    main()
