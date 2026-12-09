# Construction Retrieval Relevance Protocol

**Protocol version:** 0.1 (Gate 0 review draft)  
**Labeling task:** Binary, passage-level relevance assessment  
**Applies to:** Construction retrieval dataset queries and passages

## Purpose

This protocol defines how humans judge whether a passage is relevant to a construction-domain
information need. It must be frozen before relevance labeling begins and used for seed,
pooled-candidate, second-annotator, and adjudication judgments.

## Unit of judgment

Judge one **query–passage pair** at a time. Assess only the displayed query, passage title, and
passage text. Relevance is passage-level, not source-document-level: do not label a passage
relevant merely because its larger document may contain an answer elsewhere.

## Binary labels



### Relevant (`1`)

Label a passage relevant when it contains information that would help a superintendent, safety
officer, project manager, or other construction practitioner answer the query.

A relevant passage may:

- provide a direct answer, applicable requirement, condition, exception, definition, procedure,
or material fact;
- answer only a useful part of a multi-part query;
- use different terminology from the query while addressing the same activity or information
need; or
- require ordinary professional interpretation, provided its connection to the query is stated
in the passage.

The passage does not need to be a complete legal or professional answer. When a passage states an
applicable rule but omits related requirements found elsewhere, judge the displayed passage on the
useful information it does contain.

### Not relevant (`0`)

Label a passage not relevant when it would not materially help answer the query.

This includes passages that:

- are off-topic;
- concern the wrong activity, trade, material, equipment, hazard, jurisdiction, or project phase;
- share keywords with the query but address a different information need;
- mention the subject only incidentally without providing useful information;
- contain only navigation, headings, references, or citations with no substantive content; or
- would be useful only by consulting content outside the displayed passage.



## Decision rules

1. Interpret the query according to its plain meaning. Do not add unstated facts, legal claims, or
  project conditions.
2. Use only the displayed query and passage. Do not search the web, open the source document, or
  rely on model-generated explanations while labeling.
3. Apply the same threshold regardless of the source, retrieval system, or whether the passage was
  mapped from a citation. A cited or seeded passage is not automatically relevant.
4. Judge substantive usefulness, not exact wording. Keyword overlap alone is insufficient, and
  different wording alone is not grounds for a `0`.
5. If the passage addresses the correct general topic but applies to a materially different
  activity or condition, label `0`.
6. Use binary labels only. There is no “partially relevant” relevance grade: a passage that gives
  any material help receives `1`; otherwise it receives `0`.
7. If the pair cannot be judged because the query or passage is malformed, truncated, unreadable,
  or missing essential context, mark it `skip` for review. `skip` is a workflow flag, not a
   relevance label, and must be resolved to `1` or `0` or removed before qrels are exported.
8. After the full candidate pool is judged, drop any query with no relevant passage. Never create
  a positive label merely to retain a query.



## Blinding and consistency

- Judge sheets must hide retrieval system, model score, rank, and existing labels.
- Do not infer relevance from candidate order.
- Annotators work independently and follow this protocol rather than discussing individual pairs
before the second annotation is complete.
- Add a short note only when a judgment is uncertain or requires later adjudication.
- During adjudication, record one final binary label and a brief reason. Do not change the  
relevance threshold to improve agreement.

