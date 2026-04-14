# PDF extraction - Field-level F1 0.318 → 0.572 (+80%)

A pattern for structured extraction from complex schemas, demonstrated on multi-page PDFs. The same shape applies to any task where (a) the target schema has deep nesting with dozens of fields and (b) errors compound silently across those fields.

## The two failure modes

Complex-schema extraction breaks single-prompt approaches in two ways:

- **Output scale overwhelms the model.** A schema with 50+ metric arrays, each expecting structured objects with 7 required sub-fields, produces JSON that pushes against output token limits. Truncated output means silently missing fields.
- **Errors are invisible at generation time.** A wrong scale factor (thousands vs. millions), a missing fiscal period, a dropped segment - none of these cause parse failures. The model has no mechanism to catch its own mistakes.

The instance here: extract structured JSON from 35 PDFs across 5 schemas (SEC 10-Q filings, credit agreements, research papers, resumes, swimming results) from [ExtractBench](https://github.com/ContextualAI/extract-bench). The dominant schema - 10-Q financial filings - accounts for 72% of evaluated fields and requires 52 metric categories, each an array of structured objects. Naive single-pass prompting gets a 4.6% document pass rate. The baseline agent here hit **0.318** field-level F1.

**Paper Lantern** surfaced two techniques that each attack one failure mode. [PARSE](https://arxiv.org/abs/2510.08623) (2025) showed that schema-guided decomposition with validation loops reduces extraction errors by 92% on first retry - addressing the output scale problem by breaking the schema into manageable sections. [Deep Reflective Reasoning](https://arxiv.org/abs/2603.20435), published March 2026 and not in any model's training data, demonstrated 8-15 point F1 gains from self-verification passes where the model compares its output against the source document - addressing the invisible error problem. Together, section-level decomposition plus self-verification moved F1 from 0.318 to 0.572.

## Baseline: full document, full schema, one shot

The baseline already does schema decomposition for the hardest case (10-Q filings split into 5 sections) and uses vision extraction for image-only PDFs. It truncates long documents to fit context and includes schema-specific prompt engineering for each domain.

```python
prompt = build_extraction_prompt(
    doc_text=truncate_text(doc_text, max_chars=120000),
    schema_json=json.dumps(section_schema, indent=2),
    schema_name="10kq",
    section_hint=section_name,
)
response = client.generate(prompt, temperature=0, max_tokens=32768)
result[section_name] = parse_json_response(response)
```

This is not a strawman - it includes $ref resolution, robust JSON repair for truncated outputs, and tailored guidance for financial data formats, date normalization, and scale conventions. It plateaus because each section is extracted once with no feedback. If the model drops a fiscal period or misreads a scale factor, that error ships. ([baseline/extract.py](submissions/baseline/extract.py))

## Decompose, then verify

The two failure modes map to two stages, each grounded in research:

**Output scale → section-level decomposition.** Rather than truncating the document, the PL approach sends the full document text (leveraging the 1M context window) and extracts one schema section at a time. PARSE ([arxiv:2510.08623](https://arxiv.org/abs/2510.08623)) showed that schema-guided decomposition dramatically reduces the error rate by letting the model focus on a tractable subset of fields per call. The PL agent batches all section-document pairs in parallel (35 calls for 7 documents x 5 sections) with `max_workers=16`.

**Invisible errors → self-verification.** After initial extraction, a second pass compares the extracted JSON against the source document and corrects errors - missing periods, wrong scale values, dropped segments. Deep Reflective Reasoning ([arxiv:2603.20435](https://arxiv.org/abs/2603.20435)) showed this catches errors that are undetectable without re-reading the source. The verification pass targets only the four financial sections (not metadata), keeping cost bounded. A regression guard accepts the verified result only if it contains at least as many non-empty arrays as the original.

## The pipeline

```
35 PDFs + 5 schemas
  ↓
group by schema type
  ↓
10kq: section-level decomposition    (5 sections x 7 docs, parallel)
  ↓
retry empty sections                  (temperature 0.1, catches parse failures)
  ↓
self-verification on financial data   (compare extracted JSON against source)
  ↓
other schemas: single-pass batch      (full context, no truncation)
  ↓
image PDFs: vision extraction         (200 DPI page renders)
  ↓
predictions.jsonl
```

([with_pl/extract.py](submissions/with_pl/extract.py))

## What to steal

1. **Stop truncating documents when your model has the context for it.** The baseline truncates to 120K chars; the PL approach sends full text. With 1M context models, truncation discards evidence. The PL agent confirmed this empirically - MapReduce chunking scored 0.168, worse than the 0.318 baseline.

2. **When output is too large for one call, decompose by schema, not by document.** Chunking the document and merging results is lossy. Decomposing the schema into sections and extracting each against the full document preserves context while keeping output manageable.

3. **Add a verification pass that re-reads the source.** A second call that compares extracted JSON against the original document catches scale errors, missing periods, and dropped fields that no amount of prompt engineering prevents. Guard against regression by checking that verification doesn't delete valid data.

4. **Batch parallel where stages are independent.** Section extraction across documents is embarrassingly parallel. The PL approach runs 35+ extraction calls concurrently, keeping wall-clock time under 10 minutes despite 67 API calls.

## Results and honest cost

| | Baseline | With PL | Delta |
|---|---|---|---|
| Field-level F1 | 0.318 | **0.572** | +80% |
| API calls | ~35 | 67 | ~2x |
| Tokens | ~12K | 3.6M | ~290x |

The token cost increase is large - driven by sending full documents (up to 200+ pages) rather than truncating, plus the verification pass. For a benchmark run, this is a few dollars. The verification pass alone accounts for roughly 40% of the additional calls. For production use, you would selectively verify only high-value schemas or schemas where error rates are known to be high.

0.572 is a meaningful improvement but still leaves 43% of fields incorrect. The remaining errors are concentrated in image-only PDFs (resumes) and deeply nested financial arrays where even verified extraction misses segment breakdowns.

## Where this wouldn't help

- **Simple flat schemas (<10 fields)** - single-pass extraction already works well; decomposition adds cost without benefit.
- **Short documents (<5 pages)** - no truncation problem to solve, and the model can attend to everything in one pass.
- **Latency-sensitive pipelines** - verification doubles the wall-clock time per document for the verified schemas.

## Reproduce

The *only* difference between the two agents was a single section of their prompt - "use your own knowledge" vs. "use Paper Lantern MCP tools to research first." Everything else downstream was the agent's doing.

```bash
uv run python run.py setup pdf_extraction
uv run python run.py run pdf_extraction baseline
uv run python run.py run pdf_extraction with_pl
uv run python run.py compare pdf_extraction
diff prompts/baseline.md prompts/with_pl.md
```
