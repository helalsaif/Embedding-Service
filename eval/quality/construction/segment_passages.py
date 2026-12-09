from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
import re
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence, cast

from eval.quality.construction.ingest_sources import IngestedSource


DEFAULT_DATASET_DIR = Path("eval/datasets/construction")
TOKEN_RE = re.compile(r"\w+(?:[-'’]\w+)*|[^\w\s]", re.UNICODE)
SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(§])")
SPACE_RE = re.compile(r"\s+")
TAG_RE = re.compile(r"<[^>]+>")
UFGS_SECNO_RE = re.compile(r"<SCN[^>]*>(.*?)</SCN>", re.IGNORECASE | re.DOTALL)
UFGS_TITLE_RE = re.compile(r"<STL[^>]*>(.*?)</STL>", re.IGNORECASE | re.DOTALL)
DOT_SECTION_RE = re.compile(
    r"^(?P<prefix>SECTION\s+)?"
    r"(?P<number>(?:\d{1,2}-\d{2}(?:\.\d+)*(?:\(\d+\))?)|"
    r"(?:\d{3}(?:-\d+(?:\.\d+)*)?)|(?:\d{4}(?:\.\d+)*))"
    r"\s+(?P<title>[A-Z][A-Za-z0-9 ,/&()'’.-]{3,})$"
)


@dataclass(frozen=True)
class RawSection:
    section_id: str
    title: str
    paragraphs: tuple[str, ...]


@dataclass(frozen=True)
class Passage:
    doc_id: str
    source_id: str
    section_id: str
    title: str
    text: str
    token_count: int


def normalize_text(value: str) -> str:
    return SPACE_RE.sub(" ", unicodedata.normalize("NFKC", value)).strip()


def token_count(value: str) -> int:
    return len(TOKEN_RE.findall(value))


def split_to_max_tokens(text: str, maximum: int) -> list[str]:
    text = normalize_text(text)
    if token_count(text) <= maximum:
        return [text] if text else []

    sentences = SENTENCE_BOUNDARY_RE.split(text)
    if len(sentences) == 1:
        words = text.split()
        pieces: list[str] = []
        current_words: list[str] = []
        for word in words:
            candidate = " ".join([*current_words, word])
            if current_words and token_count(candidate) > maximum:
                pieces.append(" ".join(current_words))
                current_words = [word]
            else:
                current_words.append(word)
        if current_words:
            pieces.append(" ".join(current_words))
        return pieces

    pieces: list[str] = []
    current: list[str] = []
    current_tokens = 0
    for sentence in sentences:
        sentence_tokens = token_count(sentence)
        if sentence_tokens > maximum:
            if current:
                pieces.append(" ".join(current))
                current = []
                current_tokens = 0
            pieces.extend(split_to_max_tokens(sentence, maximum))
        elif current and current_tokens + sentence_tokens > maximum:
            pieces.append(" ".join(current))
            current = [sentence]
            current_tokens = sentence_tokens
        else:
            current.append(sentence)
            current_tokens += sentence_tokens
    if current:
        pieces.append(" ".join(current))
    return pieces


def chunk_paragraphs(
    paragraphs: Sequence[str],
    *,
    minimum: int = 100,
    maximum: int = 400,
) -> list[str]:
    if minimum <= 0 or maximum < minimum:
        raise ValueError("Token bounds must satisfy 0 < minimum <= maximum")

    units = [
        piece
        for paragraph in paragraphs
        for piece in split_to_max_tokens(paragraph, maximum)
        if piece
    ]
    chunks: list[str] = []
    current: list[str] = []
    current_tokens = 0
    for unit in units:
        unit_tokens = token_count(unit)
        if current and current_tokens + unit_tokens > maximum:
            chunks.append("\n\n".join(current))
            current = [unit]
            current_tokens = unit_tokens
        else:
            current.append(unit)
            current_tokens += unit_tokens
    if current:
        final = "\n\n".join(current)
        if chunks and token_count(final) < minimum:
            combined = f"{chunks[-1]}\n\n{final}"
            if token_count(combined) <= maximum:
                chunks[-1] = combined
            else:
                chunks.append(final)
        else:
            chunks.append(final)
    return chunks


def _local_name(tag: str) -> str:
    return tag.rsplit("}", maxsplit=1)[-1]


def _first_descendant_text(element: ET.Element, names: set[str]) -> str:
    for child in element.iter():
        if _local_name(child.tag) in names:
            text = normalize_text(" ".join(child.itertext()))
            if text:
                return text
    return ""


def extract_cfr_sections(path: Path) -> Iterator[RawSection]:
    root = ET.parse(path).getroot()
    for element in root.iter():
        local_name = _local_name(element.tag)
        if local_name != "SECTION" and not (
            local_name.startswith("DIV") and element.attrib.get("TYPE") == "SECTION"
        ):
            continue
        section_number = _first_descendant_text(element, {"SECTNO"})
        if not re.search(r"\b1926\.", section_number):
            continue
        subject = _first_descendant_text(element, {"SUBJECT"})
        title = normalize_text(f"{section_number} {subject}")
        paragraphs = tuple(
            text
            for child in element.iter()
            if _local_name(child.tag) in {"P", "FP"}
            and (text := normalize_text(" ".join(child.itertext())))
        )
        if not paragraphs:
            body = normalize_text(" ".join(element.itertext()))
            if body.startswith(title):
                body = body[len(title) :].strip()
            paragraphs = (body,) if body else ()
        if paragraphs:
            yield RawSection(section_id=section_number, title=title, paragraphs=paragraphs)


def _iter_zip_members(archive: zipfile.ZipFile) -> Iterator[tuple[str, bytes]]:
    for info in archive.infolist():
        if info.is_dir():
            continue
        data = archive.read(info)
        if info.filename.lower().endswith(".zip"):
            try:
                with zipfile.ZipFile(io.BytesIO(data)) as nested:
                    for name, nested_data in _iter_zip_members(nested):
                        yield f"{info.filename}!{name}", nested_data
            except zipfile.BadZipFile:
                continue
        else:
            yield info.filename, data


def _strip_sgml(value: str) -> str:
    value = re.sub(r"<(?:BR|LI|P|PARA|SUBPARA)[^>]*>", "\n", value, flags=re.IGNORECASE)
    return normalize_text(TAG_RE.sub(" ", value))


def extract_ufgs_sections(path: Path) -> Iterator[RawSection]:
    with zipfile.ZipFile(path) as archive:
        for member_name, data in _iter_zip_members(archive):
            if not member_name.lower().endswith(".sec"):
                continue
            try:
                root = ET.fromstring(data)
                parent_by_child = {
                    child: parent for parent in root.iter() for child in parent
                }
                for removable in list(root.iter()):
                    if removable.tag in {"HDR", "NTE"} and removable in parent_by_child:
                        parent_by_child[removable].remove(removable)
                section_number = _first_descendant_text(root, {"SCN"})
                section_number = re.sub(
                    r"^SECTION\s+", "", section_number, flags=re.IGNORECASE
                )
                section_title = _first_descendant_text(root, {"STL"})
                paragraphs = tuple(
                    text
                    for element in root.iter()
                    if element.tag in {"TXT", "OLI"}
                    and (text := normalize_text(" ".join(element.itertext())))
                    and token_count(text) >= 5
                )
            except ET.ParseError:
                document = data.decode("windows-1252", errors="replace")
                section_number_match = UFGS_SECNO_RE.search(document)
                section_title_match = UFGS_TITLE_RE.search(document)
                section_number = _strip_sgml(
                    section_number_match.group(1)
                    if section_number_match
                    else Path(member_name).stem
                )
                section_title = _strip_sgml(
                    section_title_match.group(1) if section_title_match else ""
                )
                paragraphs = tuple(
                    paragraph
                    for block in re.split(
                        r"</?(?:TXT|OLI)\b[^>]*>", document, flags=re.IGNORECASE
                    )
                    if (paragraph := _strip_sgml(block)) and token_count(paragraph) >= 5
                )
            title = normalize_text(f"UFGS {section_number} {section_title}")
            if paragraphs:
                yield RawSection(
                    section_id=section_number or Path(member_name).stem,
                    title=title,
                    paragraphs=paragraphs,
                )


def _csv_text_column(fieldnames: Sequence[str]) -> str | None:
    preferred = ("sentence", "text", "regulation", "content")
    lowered = {name.lower().strip(): name for name in fieldnames}
    for name in preferred:
        if name in lowered:
            return lowered[name]
    return None


def _extract_csv_rows(data: bytes) -> list[str]:
    decoded = data.decode("utf-8-sig", errors="replace")
    reader = csv.DictReader(io.StringIO(decoded))
    if not reader.fieldnames:
        return []
    preferred_column = _csv_text_column(reader.fieldnames)
    rows: list[str] = []
    for row in reader:
        if preferred_column:
            value = row.get(preferred_column, "")
        else:
            value = max((cell or "" for cell in row.values()), key=len, default="")
        cleaned = normalize_text(value or "")
        if token_count(cleaned) >= 5:
            rows.append(cleaned)
    return rows


def extract_code_accord_sections(path: Path) -> Iterator[RawSection]:
    with zipfile.ZipFile(path) as archive:
        for member_name, data in _iter_zip_members(archive):
            normalized_name = member_name.replace("\\", "/")
            if (
                "English Regulations/" not in normalized_name
                or "CSV-FinalFilteredSentences/" not in normalized_name
                or not normalized_name.lower().endswith(".csv")
            ):
                continue
            rows = _extract_csv_rows(data)
            if not rows:
                continue
            document_name = Path(normalized_name).stem
            yield RawSection(
                section_id=document_name,
                title=code_accord_title(document_name),
                paragraphs=tuple(rows),
            )


# Subjects of England's Approved Documents (Building Regulations 2010). Used to
# turn CODE-ACCORD file names into titles that describe the passage content.
APPROVED_DOCUMENT_SUBJECTS = {
    "A": "Structure",
    "B": "Fire safety",
    "C": "Site preparation and resistance to contaminants and moisture",
    "D": "Toxic substances",
    "E": "Resistance to the passage of sound",
    "F": "Ventilation",
    "G": "Sanitation, hot water safety and water efficiency",
    "H": "Drainage and waste disposal",
    "J": "Combustion appliances and fuel storage systems",
    "K": "Protection from falling, collision and impact",
    "L": "Conservation of fuel and power",
    "M": "Access to and use of buildings",
    "O": "Overheating",
    "P": "Electrical safety in dwellings",
    "Q": "Security in dwellings",
    "R": "Infrastructure for electronic communications",
    "S": "Infrastructure for charging electric vehicles",
    "7": "Materials and workmanship",
}
# Documents split into a dwellings volume and a non-dwellings volume.
DWELLING_VOLUMES = {"B", "F", "L", "M"}
APPROVED_DOCUMENT_RE = re.compile(
    r"Doc(?:ument)?_\s*(?P<doc>[A-Z]|7)(?=[_\-\s.]|$)"
    r"(?:[_\s]*(?:Volume|vol|V)[_\s]*(?P<vol>\d))?"
)


def code_accord_title(document_name: str) -> str:
    """Readable title for a CODE-ACCORD file, e.g.
    'Approved Document L: Conservation of fuel and power — Volume 1: Dwellings
    (England Building Regulations)'. Falls back to a cleaned file name."""
    match = APPROVED_DOCUMENT_RE.search(document_name)
    if not match or match.group("doc") not in APPROVED_DOCUMENT_SUBJECTS:
        cleaned = re.sub(r"^CSV-All-Semi-Filtered-Sentences-Text-", "", document_name)
        cleaned = re.sub(r"[-_]?Content(\.txt)?(\s*\(\d+\))?$", "", cleaned)
        return f"England Building Regulations — {normalize_text(cleaned.replace('_', ' '))}"

    doc, volume = match.group("doc"), match.group("vol")
    title = f"Approved Document {doc}: {APPROVED_DOCUMENT_SUBJECTS[doc]}"
    if volume:
        title += f" — Volume {volume}"
        if doc in DWELLING_VOLUMES:
            title += ": Dwellings" if volume == "1" else ": Buildings other than dwellings"
    return f"{title} (England Building Regulations)"


def match_dot_heading(line: str) -> re.Match[str] | None:
    """Return the heading match if `line` is a DOT specification section heading.

    Rejects lines that only look like headings:
    - a bare three-digit number without a 'SECTION' prefix is body text that
      happens to start with a number (e.g. '120 VAC, supply the appropriate ...');
    - table-of-contents lines (dot leaders, or a trailing page reference).
    """
    match = DOT_SECTION_RE.fullmatch(line)
    if match is None:
        return None
    if re.fullmatch(r"\d{3}", match.group("number")) and not match.group("prefix"):
        return None
    if re.search(r"\.{3,}|…", line) or re.search(r"\s\d+-\d+$", line):
        return None
    return match


def split_dot_heading(title: str) -> tuple[str, str]:
    """Split a heading that ran into its first sentence.

    '684-2.1 Description. Furnish and install a device ...' becomes the title
    'Description.' and the body text 'Furnish and install a device ...'.
    """
    head, separator, rest = title.partition(". ")
    if separator and rest.strip():
        return f"{head}.", rest.strip()
    return title, ""


def extract_pdf_sections(path: Path) -> Iterator[RawSection]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError(
            "PDF segmentation requires the eval-data dependency group: "
            "run 'uv sync --group eval-data'."
        ) from exc

    reader = PdfReader(path)
    pages = [(page.extract_text() or "").splitlines() for page in reader.pages]
    heading_counts = Counter(
        line
        for page_lines in pages
        for raw_line in page_lines
        if (line := normalize_text(raw_line)) and match_dot_heading(line)
    )
    current_id = ""
    current_title = ""
    current_lines: list[str] = []

    def emit() -> RawSection | None:
        body = normalize_text(" ".join(current_lines))
        if token_count(body) < 20:
            return None
        return RawSection(
            section_id=current_id,
            title=current_title,
            paragraphs=(body,),
        )

    for page_number, page_lines in enumerate(pages, start=1):
        page_text = "\n".join(page_lines)
        for raw_line in page_lines:
            line = normalize_text(raw_line)
            match = match_dot_heading(line)
            if match and heading_counts[line] <= 2:
                if current_id and (section := emit()):
                    yield section
                current_id = match.group("number")
                heading, first_sentence = split_dot_heading(match.group("title"))
                current_title = f"FDOT {current_id} {heading.title()}"
                current_lines = [first_sentence] if first_sentence else []
            elif current_id:
                current_lines.append(line)
        if not current_id:
            fallback = normalize_text(page_text)
            if token_count(fallback) >= 20:
                yield RawSection(
                    section_id=f"page-{page_number:04d}",
                    title=f"FDOT Standard Specifications — page {page_number}",
                    paragraphs=(fallback,),
                )
    if current_id and (section := emit()):
        yield section


EXTRACTORS = {
    "cfr_xml": extract_cfr_sections,
    "ufgs_zip": extract_ufgs_sections,
    "sectioned_pdf": extract_pdf_sections,
    "code_accord_zip": extract_code_accord_sections,
}


def limit_passages_by_section(
    passages: Sequence[Passage],
    maximum: int | None,
) -> list[Passage]:
    if maximum is None or len(passages) <= maximum:
        return list(passages)
    if maximum <= 0:
        raise ValueError("max_passages must be positive")

    by_section: defaultdict[str, list[Passage]] = defaultdict(list)
    for passage in passages:
        by_section[passage.section_id].append(passage)
    ordered_sections = sorted(
        by_section,
        key=lambda section_id: hashlib.sha256(section_id.encode("utf-8")).digest(),
    )
    selected: list[Passage] = []
    for section_id in ordered_sections:
        section_passages = by_section[section_id]
        if selected and len(selected) + len(section_passages) > maximum:
            continue
        selected.extend(section_passages)
        if len(selected) >= maximum:
            break
    if not selected:
        selected.extend(list(passages)[:maximum])
    return selected


def slug(value: str, *, maximum: int = 48) -> str:
    normalized = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode("ascii")
    result = re.sub(r"[^a-z0-9]+", "-", normalized.lower()).strip("-")
    return result[:maximum].rstrip("-") or "section"


def passages_for_source(
    source: IngestedSource,
    raw_dir: Path,
    *,
    minimum: int,
    maximum: int,
) -> Iterator[Passage]:
    source_format = source["format"]
    try:
        extractor = EXTRACTORS[source_format]
    except KeyError as exc:
        raise ValueError(f"Unsupported source format: {source_format}") from exc

    seen_ids: set[str] = set()
    section_occurrences: defaultdict[str, int] = defaultdict(int)
    for section in extractor(raw_dir / source["filename"]):
        section_slug = slug(section.section_id)
        section_occurrences[section_slug] += 1
        occurrence = section_occurrences[section_slug]
        for chunk_number, text in enumerate(
            chunk_paragraphs(section.paragraphs, minimum=minimum, maximum=maximum),
            start=1,
        ):
            if "[reserved]" in text.lower() and token_count(text) < 20:
                continue
            suffix = f"{section_slug}-{occurrence:02d}-p{chunk_number:03d}"
            doc_id = f"{source['id']}-{suffix}"
            if doc_id in seen_ids:
                raise ValueError(f"Duplicate generated document id: {doc_id}")
            seen_ids.add(doc_id)
            yield Passage(
                doc_id=doc_id,
                source_id=source["id"],
                section_id=section.section_id,
                title=section.title,
                text=text,
                token_count=token_count(text),
            )


def _load_exclusions(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }


def _write_corpus(path: Path, passages: Sequence[Passage]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for passage in passages:
            item = {"_id": passage.doc_id, "title": passage.title, "text": passage.text}
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")


def _write_provenance(
    path: Path,
    passages: Sequence[Passage],
    sources_by_id: dict[str, IngestedSource],
) -> None:
    fieldnames = [
        "doc_id",
        "source",
        "url",
        "license",
        "section_id",
        "retrieved",
        "source_sha256",
        "token_count",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for passage in passages:
            source = sources_by_id[passage.source_id]
            writer.writerow(
                {
                    "doc_id": passage.doc_id,
                    "source": source["name"],
                    "url": source["url"],
                    "license": source["license"],
                    "section_id": passage.section_id,
                    "retrieved": source["retrieved"],
                    "source_sha256": source["sha256"],
                    "token_count": passage.token_count,
                }
            )


def _spot_check_sample(
    passages: Sequence[Passage],
    *,
    size: int,
    seed: int,
) -> list[Passage]:
    if size >= len(passages):
        return list(passages)
    rng = random.Random(seed)
    by_source: defaultdict[str, list[Passage]] = defaultdict(list)
    for passage in passages:
        by_source[passage.source_id].append(passage)

    selected: list[Passage] = []
    for source_passages in by_source.values():
        selected.append(rng.choice(source_passages))
    remaining = [passage for passage in passages if passage not in set(selected)]
    selected.extend(rng.sample(remaining, k=size - len(selected)))
    rng.shuffle(selected)
    return selected


def _write_gate_sample(
    path: Path,
    sample: Sequence[Passage],
    sources_by_id: dict[str, IngestedSource],
) -> None:
    fieldnames = [
        "doc_id",
        "source",
        "title",
        "text",
        "url",
        "license",
        "decision",
        "note",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for passage in sample:
            source = sources_by_id[passage.source_id]
            writer.writerow(
                {
                    "doc_id": passage.doc_id,
                    "source": source["name"],
                    "title": passage.title,
                    "text": passage.text,
                    "url": source["url"],
                    "license": source["license"],
                    "decision": "",
                    "note": "",
                }
            )


def _write_gate_source_review(
    path: Path,
    sources: Sequence[IngestedSource],
) -> None:
    fieldnames = [
        "source_id",
        "source",
        "url",
        "license",
        "license_url",
        "sha256",
        "decision",
        "note",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for source in sources:
            writer.writerow(
                {
                    "source_id": source["id"],
                    "source": source["name"],
                    "url": source["url"],
                    "license": source["license"],
                    "license_url": source["license_url"],
                    "sha256": source["sha256"],
                    "decision": "",
                    "note": "",
                }
            )


def segment(
    dataset_dir: Path,
    *,
    minimum: int = 100,
    maximum: int = 400,
    sample_size: int = 30,
    sample_seed: int = 1926,
) -> list[Passage]:
    raw_dir = dataset_dir / "raw"
    manifest_path = raw_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Missing {manifest_path}; run ingest_sources.py before segmentation."
        )
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    sources = cast(list[IngestedSource], payload.get("sources", []))
    if not sources:
        raise ValueError(f"No ingested sources found in {manifest_path}")
    sources_by_id = {source["id"]: source for source in sources}

    passages: list[Passage] = []
    for source in sources:
        source_passages = list(
            passages_for_source(
                source,
                raw_dir,
                minimum=minimum,
                maximum=maximum,
            )
        )
        configured_limit = source.get("max_passages")
        passages.extend(
            limit_passages_by_section(
                source_passages,
                int(configured_limit) if configured_limit is not None else None,
            )
        )
    excluded = _load_exclusions(dataset_dir / "annotation" / "gate1_exclusions.txt")
    known_ids = {passage.doc_id for passage in passages}
    unknown_exclusions = excluded - known_ids
    if unknown_exclusions:
        raise ValueError(
            "Gate 1 exclusions contain unknown document ids: "
            + ", ".join(sorted(unknown_exclusions))
        )
    passages = [passage for passage in passages if passage.doc_id not in excluded]
    passages.sort(key=lambda passage: passage.doc_id)
    if not passages:
        raise ValueError("Segmentation produced no passages")

    corpus_path = dataset_dir / "corpus.draft.jsonl"
    provenance_path = dataset_dir / "provenance.draft.tsv"
    _write_corpus(corpus_path, passages)
    _write_provenance(provenance_path, passages, sources_by_id)
    sample = _spot_check_sample(passages, size=min(sample_size, len(passages)), seed=sample_seed)
    _write_gate_sample(dataset_dir / "annotation" / "gate1_spot_check.tsv", sample, sources_by_id)
    _write_gate_source_review(dataset_dir / "annotation" / "gate1_sources.tsv", sources)
    print(
        f"wrote {len(passages)} draft passages, provenance, and "
        f"{len(sample)} Gate 1 samples"
    )
    return passages


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Segment downloaded construction sources into passage-level BEIR corpus rows."
    )
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--min-tokens", type=int, default=100)
    parser.add_argument("--max-tokens", type=int, default=400)
    parser.add_argument("--sample-size", type=int, default=30)
    parser.add_argument("--sample-seed", type=int, default=1926)
    args = parser.parse_args()
    segment(
        args.dataset_dir,
        minimum=args.min_tokens,
        maximum=args.max_tokens,
        sample_size=args.sample_size,
        sample_seed=args.sample_seed,
    )


if __name__ == "__main__":
    main()
