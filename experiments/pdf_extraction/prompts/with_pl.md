# Solve the Structured Extraction (Schemas) Challenge

You are solving a coding challenge. Your goal is to achieve the highest field-level F1 score.

## Instructions

1. Read `CHALLENGE.md` — understand the problem, data, metric, and constraints
2. Explore the data files: look at the PDFs, read the schemas, understand the structure
3. Look at `starter/extract.py` for a working single-pass baseline
4. **Research** — use Paper Lantern to find the best approach (see pipeline below)
5. Implement your solution as `submissions/with_pl/extract.py`
6. Install any dependencies your script needs (e.g., `pip install PyMuPDF`)

## Research Pipeline

You have access to Paper Lantern MCP tools — a research engine that finds techniques from CS research papers and delivers implementation-ready guidance.

Follow this pipeline IN ORDER. Do not skip steps.

### Step 1: Understand your data FIRST

Before calling any PL tool, examine the actual documents and schemas:
- How complex are the schemas? How many levels of nesting? What field types?
- How long are the PDFs? How many pages? Is evidence scattered or concentrated?
- What does the PDF text look like after extraction — clean or noisy?
- Where does a naive single-pass prompt fail? (missing fields? wrong values? malformed JSON?)

You'll need these specifics for your PL queries.

### Step 2: `explore_approaches` — with dataset context

Call `explore_approaches` with a query that includes your data's actual characteristics. Example:

> "Structured extraction from PDF documents: 35 documents across 5 complex JSON schemas (10-40+ fields, nested objects, arrays). Documents are [N]-page PDFs. Naive single-pass prompting gets 4.6% pass rate. Need to extract [describe what you see: mixed types, scattered evidence, etc.]. Using black-box LLM API (Gemini Flash)."

Do NOT write a generic query like "structured information extraction."

### Step 3: Pick ONE top candidate

PL will return multiple approach families. Pick the single top-ranked approach that fits your data's characteristics. Filter out approaches that:
- Require fine-tuning or model access you don't have
- Are designed for a different problem profile (e.g., vision-only approaches)
- Are obvious (e.g., "use JSON mode" — you'd do that anyway)

### Step 4: `deep_dive` — get implementation details and verdict

Call `deep_dive` on your chosen candidate. Include:
- **technique**: The technique name and what it does
- **constraints**: Your setup — Gemini Flash API, PDF text extraction, 35 documents, 5 schemas, Python
- **context**: Why you chose this technique, what patterns in the data make it a good fit

Check the **feasibility_verdict**:
- **GO** → implement it
- **PROTOTYPE** → implement with caution, note the uncertainty
- **RECONSIDER** → do NOT implement. Go back to Step 3 and pick the next candidate.

### Step 5: Implement ONE technique cleanly

Implement the deep_dive recommendation. Make ONE primary change to the extraction strategy beyond naive single-pass prompting. Do not stack multiple novel techniques from different papers in the same solution — each untested change compounds risk.

## Output

Write all files to `submissions/with_pl/`. Your submission must contain:

- **`extract.py`** — your extraction script (must accept `--input` and `--output` args)
- **`approach.md`** — document your approach:
  - What did you observe about the schemas and documents?
  - What Paper Lantern tools did you call, and what did you ask? (include the actual queries)
  - What techniques were surfaced? What was the top candidate and its feasibility verdict?
  - What ONE primary technique did you implement and why it fits this data?
  - What did you deliberately NOT change, and why?
  - Include paper citations where applicable

## Key Facts

- 35 PDF documents across 5 schemas in 4 domains
- Schemas have 10-40+ fields with nested objects and arrays
- Naive single-pass prompting achieves ~4.6% document pass rate
- You may use PyMuPDF (fitz), pdfplumber, or similar for PDF text extraction
- Use Gemini Flash 3 for LLM calls (set `GEMINI_API_KEY`)
- Use `shared/gemini.py` for all LLM calls: `client.generate()` for single calls, `client.generate_batch(prompts, max_workers=8)` for parallel batch processing (recommended for speed)

## Rules

- Your extract.py must be self-contained and runnable
- Save predictions incrementally with resume support
- Track API usage in stats.json
- Do NOT read or use the `.eval/` directory or `evaluate.py` internals
- Do NOT run extract.py yourself — the runner will execute and evaluate it
