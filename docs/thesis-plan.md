# [AI-DRAFT] Master's Thesis Plan

> *[AI-DRAFT]: AI-assisted draft. Review and edit before sharing with your supervisor.*

**Working title:** *Closing the Domain Gap on a CPU Budget: Adapting Compact Embedding Models
for Construction-Document Retrieval*

**Candidate:** Saif Helal · **Status:** revised proposal for supervisor review

---

## 1. Problem statement and motivation

Organizations build semantic search and retrieval-augmented generation on top of text-embedding
models, and usually pick a model by reading public leaderboards. For specialized industries this
causes three problems:

1. **Leaderboards measure general domains.** Construction documents (specifications, safety
   standards, regulatory text) use dense technical vocabulary and rigid structure that general
   benchmarks do not represent. Whether leaderboard rankings transfer to this domain is unknown,
   and there is no public construction retrieval benchmark to test it on.
2. **Large models are expensive to serve.** The models that handle specialized text best are
   often too slow for CPU-only serving. Practitioners need compact models, which tend to suffer
   most from domain shift.
3. **In-house evaluations are rarely trustworthy.** Custom pipelines have many places to be
   subtly wrong (text-composition protocols, metric definitions, caching) and still produce
   plausible numbers.

This thesis addresses all three. It builds a validated evaluation instrument, uses it to
**measure** the domain gap on a new construction retrieval benchmark, tests whether **cheap
unsupervised domain adaptation** can close that gap for compact models, and quantifies the
resulting **quality–cost trade-off** under CPU serving constraints.

## 2. Research questions

- **RQ1 (Domain gap).** How do compact embedding models and a lexical baseline (BM25) perform on
  construction-document retrieval, and does their quality ranking on general benchmarks hold in
  this domain?
- **RQ2 (Adaptation).** Can unsupervised domain adaptation, using only the unlabeled target
  corpus, improve compact models on construction retrieval? How much of the gap to a large
  reference model does it close, and do the gains hold on sources that were never used for
  adaptation?
- **RQ3 (Cost).** Which model and adaptation configuration is Pareto-optimal on quality versus
  p95 latency and throughput when served on commodity CPUs, and does int8 quantization move that
  frontier?

## 3. Foundation already completed

The engineering foundation exists and has been validated (this repository). The remaining work
is research on top of a proven instrument.

**The system under test.** A stateless FastAPI microservice serving compact
sentence-transformers checkpoints on CPU, with a thread-safe LRU vector cache, a config-driven
model registry (`models.yaml`; adding a model is a config change), fixed-schema JSON request
logging, and reproducible CPU-only Docker builds pinned with `uv`.

**The measurement instrument.** A read-only evaluation harness that measures retrieval quality
(recall@k, nDCG@10) and performance (Locust sweeps across models, cache modes and concurrency).
Every run emits a manifest with the git SHA, dataset checksums, seeds and library versions.

**Validation of the instrument.** Measured nDCG@10 on BEIR SciFact matches the published MTEB
values (Muennighoff et al., EACL 2023, Table 11) **within the paper's rounding** for all three
initial checkpoints (|Δ| ≤ 0.00004). Two independent checks back this up: the metric code agrees
with `pytrec_eval` (the official TREC scorer) with zero per-query difference, and vectors served
over HTTP match direct `SentenceTransformer.encode` output at cosine ≥ 0.9999. The BEIR/MTEB
corpus text protocol (`title + " " + text`) is version-tagged and part of the cache keys, so it
cannot silently drift.

**Construction corpus ingestion (in progress).** Source ingestion and passage segmentation are
implemented for OSHA 29 CFR 1926, UFGS, FDOT standard specifications and CODE-ACCORD, giving a
2,752-passage draft corpus. The relevance-labeling protocol is drafted
(`eval/datasets/construction/PROTOCOL.md`), and the corpus draft awaits the Gate 1 source and
spot-check review.

**Role in the thesis.** This foundation becomes the methods chapter. It is what makes every
later comparison (between models, between adapted and unadapted, between quality and cost)
defensible.

## 4. Work packages

### WP1: Construction retrieval benchmark *(contribution C1)*

Build a BEIR-style retrieval benchmark for the construction domain. A literature and dataset
search found multiple-choice construction QA benchmarks (SALUS-SafetyQA, HSE-Bench), small RAG
evaluation sets and annotation corpora (CODE-ACCORD), but **no BEIR-style retrieval benchmark
with free-text queries and relevance judgments** for this domain.

- **Corpus:** roughly 1,000–3,000 passages from public-domain or openly licensed sources (OSHA
  29 CFR 1926, UFGS, state DOT specifications, CODE-ACCORD extracts), with provenance recorded
  for every passage. The International Building Code is excluded (ICC copyright).
- **Queries:** roughly 100–150 **human-authored** information needs. The main source is *OSHA
  Letters of Interpretation*: real practitioner questions whose published answers cite the
  relevant standard sections. These are supplemented with authored queries so that every
  source, including the held-out source (see WP3), has queries. **No query is generated by the
  LLM used for adaptation**, to avoid test contamination.
- **Relevance judgments:** binary, under the frozen protocol. Judgments start from the citations
  in the OSHA replies, then are completed by **pooling** the top 10–20 results from every system
  in WP2 and WP3 (baseline and adapted). A second annotator judges a 20–30% sample, and the
  thesis reports Cohen's κ and the adjudication rules.
- **Format:** BEIR-compatible (`corpus.jsonl`, `queries.jsonl`, `qrels.tsv`), so it runs through
  the validated harness unchanged.
- **Release:** the dataset with a datasheet (Gebru et al.) covering sources, licenses, labeling
  method and agreement. Where a source cannot be redistributed, the release ships passage IDs
  and a rebuild script instead.

*Deliverable:* dataset v1.0 + datasheet.

### WP2: Domain-gap baselines (RQ1)

Evaluate a wider model set on the benchmark and on SciFact:

- **BM25:** the lexical baseline. Does dense retrieval beat term matching on jargon-heavy text?
- **The three original checkpoints** (`all-MiniLM-L6-v2`, `all-mpnet-base-v2`,
  `paraphrase-multilingual-MiniLM-L12-v2`).
- **3–4 current compact models** (for example from the bge-small, e5-small and gte-small
  families; final choice fixed before evaluation).
- **One large reference model**, evaluated offline only, as the quality ceiling that defines
  "the gap".

Analysis: compare model rankings on SciFact against rankings on the construction benchmark
(rank correlation). Report per-source results.

*Deliverable:* baseline quality table with significance tests (see section 5).

### WP3: Unsupervised domain adaptation (RQ2) *(contribution C2)*

Adapt 2–3 compact models using only the unlabeled construction corpus:

- **GPL (main method):** an LLM generates synthetic queries from corpus passages, hard negatives
  are mined with a dense retriever, and a cross-encoder teacher supplies pseudo-labels for
  margin-based fine-tuning.
- **TSDAE (comparison method):** continued denoising pretraining on the raw corpus.
- **Held-out source:** one source (to be chosen before adaptation, for example FDOT) is excluded
  from all adaptation data.
  Results are reported separately for queries answered by seen versus held-out sources, so the
  thesis can tell domain adaptation apart from memorizing the corpus.
- **Controls:** fixed seeds; the same number of training steps across models; the generator LLM,
  its prompts and its version documented for reproducibility. Fine-tuning runs on a GPU;
  evaluation and serving remain CPU-only.

*Deliverable:* adapted checkpoints, plus an adapted-versus-unadapted quality table showing the
fraction of the gap to the reference model that was closed.

### WP4: Serving cost and quantization (RQ3)

- Fix the server-side latency extraction in the performance summary (the columns are currently
  empty), so client-side and server-side latency are reported side by side as designed.
- Load the adapted models into the service through `models.yaml`. Rerun the cold- and warm-cache
  concurrency sweeps on fixed, documented hardware.
- Add ONNX int8-quantized variants of the strongest configurations, and measure both their
  latency gain and their quality loss through the same harness.

*Deliverable:* throughput and latency curves, saturation points, and texts per second per CPU
core for every served configuration.

### WP5: Joint selection analysis (RQ3)

Combine WP2–WP4 into quality-versus-latency Pareto frontiers for two scenarios: **interactive
search** (p95 ≤ 100 ms) and **batch indexing** (throughput-dominated). Deliver a decision
procedure ("given constraints X, choose configuration Y"), and test how robust it is to
measurement variance.

### WP6: Thesis writing

Written alongside the experiments. The background and methods chapters can be written now,
because the instrument is complete.

## 5. Statistical methodology

- Paired randomization tests (or paired bootstrap) on per-query nDCG@10 for every model
  comparison.
- Holm–Bonferroni correction across the comparison family.
- 95% confidence intervals reported alongside every point estimate.
- Every result table traceable to a run manifest.

## 6. Work plan (sequence and dependencies)

No calendar dates. The order below reflects dependencies only.

| Phase | Work | Depends on | Milestone |
| --- | --- | --- | --- |
| A | WP1 corpus freeze, protocol freeze, query authoring; WP2 model set added to the service and harness | Foundation | Corpus v1.0 frozen; model set fixed |
| B | WP2 baseline runs; WP1 pooled judging and second-annotator sample | A | Baseline table; qrels v1.0 with κ |
| C | WP3 adaptation runs; adapted systems added to the judging pool and remaining judgments completed | A (corpus), B (baselines) | Adapted-vs-unadapted table |
| D | WP4 latency fix, performance sweeps, quantization | C (adapted checkpoints) | Performance envelope |
| E | WP5 Pareto analysis and decision procedure | B, C, D | Selection procedure |
| F | WP6 writing completed; dataset and code release; supervisor revision | All | Submission-ready draft |

WP6 runs in parallel throughout. The optional extensions (multi-replica scaling, more
adaptation methods) are attempted only after phase E.

## 7. Expected contributions

1. **C1: A construction-domain retrieval benchmark** with a documented labeling protocol,
   inter-annotator agreement and a datasheet. To our knowledge, the first public BEIR-style
   retrieval benchmark for this industry.
2. **C2: An empirical study of unsupervised domain adaptation** for compact embedding models on
   construction text, including generalization to an unseen source.
3. **C3: A validated evaluation methodology** for served embedding systems: exact reproduction of
   published scores through a production HTTP stack, cross-validation against the official
   scorer, and full provenance.
4. **C4: A quantified quality–cost analysis and selection procedure** for CPU-served embedding
   models, including the effect of adaptation and quantization.
5. **A reproducibility package:** service, harness, dataset, adapted checkpoints, seeds and
   manifests.

## 8. Evaluation and success criteria

- **Instrument validity (already met):** published-score reproduction within rounding; zero
  per-query metric disagreement with `pytrec_eval`; embedding parity ≥ 0.9999 cosine.
- **Dataset quality:** ≥ 100 judged queries; κ ≥ 0.6 on the double-annotated sample; datasheet
  complete.
- **Statistical rigor:** all comparisons reported with corrected significance tests and
  confidence intervals.
- **Adaptation study:** adapted versus unadapted reported for seen and held-out sources, with the
  gap-closure fraction relative to the reference model.
- **Decision utility:** the selection procedure gives a clear recommendation for each defined
  scenario, with stated sensitivity bounds.

## 9. Risks and mitigations

| Risk | Likelihood | Mitigation |
| --- | --- | --- |
| Adaptation yields no significant gain | Medium | A rigorously established negative result is still a valid finding, *because* C1 and the statistics are solid. RQ1 and RQ3 stand independently. |
| Annotation effort exceeds budget | Medium | Pooled judging bounds the effort; scope floor of about 80–100 queries; binary relevance |
| No second annotator available | Medium | Raise with the supervisor early; a fallback is a delayed self re-annotation sample, reported as intra-annotator agreement (weaker) |
| Test contamination from synthetic queries | Low–Medium | Human-authored test queries only; held-out source; report seen and held-out results separately |
| GPU access for fine-tuning | Low–Medium | Compact models fine-tune in hours; university cluster or a cloud notebook |
| Source licensing | Medium | Public-domain or openly licensed sources only; per-passage provenance; rebuild script instead of redistributing restricted text |
| Unstable performance numbers on shared hardware | Medium | Fixed dedicated machine; repeated runs with reported variance; run manifests capture the environment |

## 10. Thesis outline (chapters)

1. **Introduction:** problem, research questions, contributions.
2. **Background and related work:** dense retrieval and sentence embeddings; IR evaluation
   (TREC, BEIR, MTEB); unsupervised domain adaptation for retrieval; model serving and
   quantization; construction-domain NLP.
3. **System and evaluation methodology:** the service, the harness, the validation chain and the
   reproducibility machinery. *(Largely complete.)*
4. **A construction-domain retrieval benchmark:** sources, protocol, pooling, agreement,
   datasheet. *(WP1)*
5. **Results I: the domain gap.** *(WP2)*
6. **Results II: domain adaptation.** *(WP3)*
7. **Results III: serving cost and model selection.** *(WP4, WP5)*
8. **Discussion:** implications, threats to validity, limitations.
9. **Conclusion and future work.**

## 11. Key references

*Verify every citation against the original source before submission.*

- Muennighoff, N., Tazi, N., Magne, L., Reimers, N. (2023). *MTEB: Massive Text Embedding
  Benchmark.* EACL 2023. Source of the reproduced baselines.
- Thakur, N., Reimers, N., Rücklé, A., Srivastava, A., Gurevych, I. (2021). *BEIR: A
  Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models.* NeurIPS
  Datasets and Benchmarks.
- Reimers, N., Gurevych, I. (2019). *Sentence-BERT: Sentence Embeddings using Siamese
  BERT-Networks.* EMNLP 2019.
- Wang, K., Thakur, N., Reimers, N., Gurevych, I. (2022). *GPL: Generative Pseudo Labeling for
  Unsupervised Domain Adaptation of Dense Retrieval.* NAACL 2022. Main adaptation method.
- Wang, K., Reimers, N., Gurevych, I. (2021). *TSDAE: Using Transformer-based Sequential
  Denoising Auto-Encoder for Unsupervised Sentence Embedding Learning.* Findings of EMNLP 2021.
  Comparison adaptation method.
- Smucker, M. D., Allan, J., Carterette, B. (2007). *A Comparison of Statistical Significance
  Tests for Information Retrieval Evaluation.* CIKM 2007.
- Van Gysel, C., de Rijke, M. (2018). *Pytrec_eval: An Extremely Fast Python Interface to
  trec_eval.* SIGIR 2018.
- Robertson, S., Zaragoza, H. (2009). *The Probabilistic Relevance Framework: BM25 and Beyond.*
  FnTIR.
- Gebru, T., et al. (2021). *Datasheets for Datasets.* CACM 64(12).
- Hettiarachchi, H., et al. (2025). *CODE-ACCORD: A Corpus of Building Regulatory Data for Rule
  Generation towards Automatic Compliance Checking.* Scientific Data 12, 170.
- SALUS-SafetyQA. *Construction safety knowledge benchmark* (CC-BY-4.0). Related work.

---

*To confirm with the supervisor: whether C1 + C2 meet the program's novelty bar; availability of
a second annotator and GPU access; which source to hold out of adaptation; whether the large
reference model must be open-weight.*
