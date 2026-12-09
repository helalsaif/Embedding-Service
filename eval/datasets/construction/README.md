# Construction corpus preparation

This directory contains the tracked inputs and review artifacts for WP1 Phase A. Raw downloads are
ignored by Git; `sources.json` pins their official locations and declared license status.

## Build the Gate 1 draft

```bash
uv sync --group eval-data
uv run python -m eval.quality.construction.ingest_sources
uv run python -m eval.quality.construction.segment_passages
```

Segmentation writes:

- `corpus.draft.jsonl` in BEIR corpus format;
- `provenance.draft.tsv`, with one provenance row per passage;
- `annotation/gate1_spot_check.tsv`, a seeded, source-stratified sample of 30 passages; and
- `annotation/gate1_sources.tsv`, one license/source review row per input.

Passages use section headings as titles and target 100–400 approximate tokens. A short final chunk
may remain when combining it with the preceding chunk would exceed 400 tokens.
To keep the thesis corpus near its 1,000–3,000-passage target, `sources.json` caps the much larger
UFGS and FDOT sources. Selection is deterministic by complete section, so reruns retain stable IDs
and never include only a middle passage from a selected section.

## Human Gate 1

The human reviewer must:

1. Read every source row in `annotation/gate1_sources.tsv`, follow its URL and license URL, and set
   `decision` to `accept` or `reject`. Independently confirm the recorded license basis rather than
   treating public download access alone as a reuse license.
2. Read all 30 rows in `annotation/gate1_spot_check.tsv` and set `decision` to `accept` or `reject`.
   Reject passages that are copyrighted, truncated, boilerplate-only, or outside construction.
3. For rejected passages, add document IDs to `annotation/gate1_exclusions.txt` (one per line), or
   remove a rejected source from `sources.json`; then rerun ingestion/segmentation and review the
   replacement sample.
4. Only when every decision is `accept`, freeze the corpus:

```bash
uv run python -m eval.quality.construction.freeze_gate1 \
  --reviewer "YOUR NAME" \
  --approve
```

The freeze command refuses blank/rejected decisions, confirms that corpus and provenance IDs match,
promotes the drafts to `corpus.jsonl` and `provenance.tsv`, and records checksums plus the frozen ID
list checksum in `gate1_freeze.json`.

Do not add or remove passages after Gate 2. A later corpus change requires a new dataset version and
a fresh Gate 1 review.

## Source attribution

CODE-ACCORD v1.0.0 is by Hettiarachchi et al. (2025), DOI
[`10.5281/zenodo.10210022`](https://doi.org/10.5281/zenodo.10210022), and is licensed
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This build uses only the English
`CSV-FinalFilteredSentences` files and combines their rows into 100–400-token retrieval passages;
those passage boundaries are modifications made by this project.

The OSHA CFR and UFGS sources are U.S. Government works. The FDOT source is treated as a Florida
public record under Florida Constitution article I, section 24 and *Microdecisions, Inc. v.
Skinner*, 889 So. 2d 871 (Fla. Dist. Ct. App. 2004). Gate 1 requires a human to verify these source
and license assertions before the corpus is frozen.
