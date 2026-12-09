# Construction retrieval pilot

A small, single-annotator rehearsal of the benchmark pipeline (WP1 → WP2) on the **draft**
construction corpus. It checks that the method works end to end and gives a first, low-confidence
look at RQ1 (do dense models beat BM25 on construction text?).

**These are not thesis results.** The corpus is not frozen (Gate 1 pending), one person judges,
and about 20 queries give wide confidence intervals. Report pilot numbers as a trend only.

## Files

| File | Who edits it | What it is |
| --- | --- | --- |
| `queries.csv` | you | The questions, one per row |
| `annotation/grading_sheet.csv` | you | The blind grading sheet: one row per (question, passage) |
| `corpus.jsonl` | generated | Copy of `../construction/corpus.draft.jsonl` (not tracked; recreate with `init`) |
| `queries.jsonl`, `qrels.tsv` | generated | Harness-format queries and answer key |
| `annotation/pool_map.json` | generated | Which system found which passage. **Do not open it until grading is done.** |
| `pilot_meta.json` | generated | Corpus checksum, pool settings, counts |

Ranked lists per system go to `eval/results/quality/runs/construction-pilot/`; scores and
statistics go to `eval/results/quality/`.

## Steps

### 1. Create the pilot folder (done once)

```bash
uv run python -m eval.quality.construction.pilot init
```

### 2. Write the questions in `queries.csv`

Columns: `query_id`, `origin`, `text`, `url`, `notes`.

- `query_id`: short and unique, e.g. `p01`, `p02`.
- `origin`: where the question came from:
  - `osha-loi`: condensed from a real OSHA Letter of Interpretation (put its link in `url`)
  - `author`: written by you
  - `llm-draft`: drafted by an AI. Scored separately and never part of the real benchmark.
- `text`: one information need, in the words a site practitioner would use. **Don't open a passage
  and paraphrase it.** That makes the test too easy.

Example rows:

```csv
query_id,origin,text,url,notes
p01,osha-loi,Do we need a competent person to inspect a trench every day?,https://www.osha.gov/laws-regs/standardinterpretations/...,Cites 1926.651(k)
p02,author,How long must concrete cylinders cure before strength testing?,,Aimed at UFGS/FDOT
```

### 3. Build the grading sheet

```bash
uv run python -m eval.quality.construction.pilot pool --systems bm25 minilm mpnet multilingual
```

Every system retrieves its top 10 for each question. The tool merges them, removes duplicates,
shuffles them, and hides which system found what. To add a system or questions later, re-run
`pool`. Grades you've already entered are kept, unless you changed that question's text.

### 4. Grade

Open `annotation/grading_sheet.csv` in a spreadsheet app. For each row, put **`1`** (relevant) or
**`0`** (not relevant) in `relevant`, following `../construction/PROTOCOL.md`. Use `note` for
doubts. In passages, `¶` marks a paragraph break. Save as CSV, keeping the same columns.

### 5. Make the answer key and score

```bash
uv run python -m eval.quality.construction.pilot qrels
```

```bash
uv run python -m eval.quality.construction.pilot score
```

`score` prints mean nDCG@10 and recall@10 per system with 95% confidence intervals, paired
randomization tests with Holm correction, and a breakdown by question origin. It scores the exact
ranked lists that were pooled, so the scores always match what you graded.

## Caveats to state with any pilot number

- Draft corpus (Gate 1 not frozen); single annotator, so no agreement score yet.
- About 20 questions: wide intervals, so most differences will not be significant.
- Pool bias: passages that no system retrieved are counted as not relevant (standard practice).
- Questions with no relevant passage are excluded from the metrics. `qrels` lists them; report them.
