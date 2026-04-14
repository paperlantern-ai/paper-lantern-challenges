# Approach: Section-Level Extraction with Self-Verification

## Data Observations

### Schema Complexity
- **10kq** (Finance, 7 docs): Most complex and most important (72% of eval fields). 5 top-level sections with 52 metric categories, each producing arrays of metric_entry objects with 7 required sub-fields. Documents are 43-82 pages.
- **credit_agreement** (Finance, 10 docs): 2 top-level sections with ~14 leaf fields. Documents are very long (97-218 pages).
- **research** (Academic, 6 docs): 10+ top-level fields, arrays of authors and citations. Documents range 9-144 pages.
- **resume** (Hiring, 7 docs): 5 of 7 are image-only PDFs (0 extractable text). Must use vision.
- **swimming** (Sport, 5 docs): Small tabular data (2-4 pages). Should be straightforward.

### Key Failure Analysis
- Baseline single-pass gets 0.318 F1. Main failures: output truncation, scale errors, missing periods/segments for 10kq.
- MapReduce chunking scored 0.168 - chunking HURTS with 1M context models.
- Schema decomposition with 8K max_tokens was catastrophic for swimming.

## Paper Lantern Research

### Query: `explore_approaches`
> "Structured JSON extraction from long PDF documents (40-220 pages) given complex nested JSON schemas with 50+ fields including arrays of objects, nested metric entries with 7 sub-fields each. 35 documents across 5 schemas. The dominant schema (10kq financial filings, 72% of eval fields) has ~52 metric categories each expecting arrays of metric_entry objects. Naive single-pass prompting gets 4.6% pass rate and ~31% field-level F1. Need to improve field-level recall without losing precision."

**Constraints:** "Black-box LLM API only (Gemini Flash 3, 1M context window). No fine-tuning. 32K max output tokens per call. Budget ~$5."

### Approaches Surfaced (5 families)
1. **Schema-Guided Extraction with Validation** [HIGH] - JSON schema + validator + retry loop (ExtractBench, PARSE, XML Prompting)
2. **Decompose-and-Plan Prompting** [MEDIUM] - Plan sub-tasks, execute sequentially (Decomposed Prompting, PEARL)
3. **Iterative Self-Reflection / Feedback Loop** [HIGH] - Verify output against source, fix inconsistencies (Deep Reflective Reasoning, STROT, PARSE SCOPE)
4. **Prompt Structure Optimization** [MEDIUM] - Automated prompt search (SCULPT, Task Facet Learning)
5. **Hierarchical Multi-Agent Supervision** [MEDIUM] - Supervisor + workers with confidence routing

### Selected Approach
Combined **Section-Level Decomposition** (approach 2) with **Self-Verification** (approach 3).

Rationale:
- Section decomposition is essential for 10kq because 52 metrics across 4 sections would produce enormous output in a single pass, risking truncation at 32K tokens
- Self-verification catches the most common error type: missing periods/segments and wrong scale values
- The verification pass is targeted (only financial sections, not meta) to stay within budget
- Both techniques are well-supported by research (PARSE showed 92% error reduction on first retry; Deep Reflective Reasoning showed 8-15 point F1 gains)

## Implementation Details

### Primary Technique: Section extraction + self-verification for 10kq
1. Decompose 10kq schema into 5 sections (meta, income_statement, balance_sheet, cash_flow_statement, other_disclosures)
2. Extract all sections for all 7 documents in parallel (35 API calls)
3. Run verification pass on the 4 financial sections (28 API calls) - model compares extracted JSON against source document and corrects errors
4. Only accept verification result if it has >= as many non-empty arrays (prevents regression)

### Other Improvements
- **No text truncation**: Full document text sent to model (1M context handles it)
- **Page markers**: Added "--- Page N ---" markers to help model locate information
- **Concrete examples**: Prompts include actual metric_entry JSON examples with all 7 fields
- **Scale guidance**: Explicit rules for millions/thousands/billions in prompts
- **Parallel batch processing**: max_workers=16 for all batch calls
- **32K max_tokens**: All calls use 32768 output tokens

### What I Deliberately Did NOT Change
- Did NOT chunk documents (1M context makes chunking harmful — tested and confirmed)
- Did NOT use MapReduce (tested and found catastrophic)
- Did NOT reduce max_tokens below 32768
- Did NOT add multiple reflection rounds (budget constraint, diminishing returns)
- Did NOT add schema-specific post-processing rules (risk of overfitting to evaluation)

## References
- PARSE: LLM Driven Schema Optimization for Reliable Entity Extraction (2025) - arxiv:2510.08623
- Deep Reflective Reasoning (2026) - arxiv:2603.20435
- ExtractBench (2026) - arxiv:2602.12247
- Decomposed Prompting (2022) - arxiv:2210.02406
