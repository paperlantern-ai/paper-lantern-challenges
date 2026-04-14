# Structured Extraction from Complex Schemas

Extract structured JSON from documents given a target schema. The schemas are complex — nested fields, arrays, mixed types — and naive prompting fails on over 95% of documents.

## The Problem

You have PDF documents and a JSON schema describing exactly what to extract. Your job is to build a script that reads each document and produces a JSON object matching the schema.

This is hard because:
- Schemas have **nested objects and arrays** — not flat key-value pairs
- Fields span **different types**: strings, numbers, dates, booleans, arrays of objects
- Documents are multi-page PDFs — evidence for different fields is **scattered across pages**
- A naive "extract this JSON from the document" prompt achieves only **4.6% pass rate** on this benchmark
- Even field-level accuracy is only ~73% with naive prompting — and that's just the fields that parse

The data comes from [ExtractBench](https://github.com/ContextualAI/extract-bench), a benchmark for complex structured extraction with 35 documents across 5 schemas in 4 domains.

## Setup

```bash
uv sync   # from repo root
uv run python setup.py
```

This clones the ExtractBench repo and creates the `data/` directory with:

- `data/documents/` — 35 PDF files organized by schema
- `data/schemas/` — 5 JSON schema files defining the target structure
- `data/test_samples.jsonl` — manifest of all extraction tasks
- `data/gold/` — gold JSON files (used by evaluator, not for reading during extraction)

### Data Format

Each record in `test_samples.jsonl`:
```json
{
  "id": "finance_10kq_ADP",
  "schema_name": "10kq",
  "domain": "finance",
  "pdf_path": "data/documents/finance/10kq/ADP.pdf",
  "schema_path": "data/schemas/10kq-schema.json"
}
```

### Schemas (5 total)

| Schema | Domain | Documents | Description |
|--------|--------|-----------|-------------|
| 10kq | Finance | 7 | SEC 10-Q quarterly filings |
| credit_agreement | Finance | 10 | Credit/loan agreements |
| research | Academic | 6 | Research paper metadata + findings |
| resume | Hiring | 7 | Resume/CV structured data |
| swimming | Sport | 5 | Swimming competition results |

Each schema defines 10-40+ fields with nested structures. See `data/schemas/` for exact definitions.

## What You Produce

A submission directory containing:

1. **`extract.py`** — A Python script that extracts structured data:
   ```bash
   python extract.py --input data/test_samples.jsonl --output submissions/<your_name>/predictions.jsonl
   ```

2. **`predictions.jsonl`** — One JSON object per line:
   ```json
   {"id": "finance_10kq_ADP", "extracted": { ... the extracted JSON matching the schema ... }}
   ```

3. **`stats.json`** — API usage tracking:
   ```json
   {"api_calls": 150, "total_tokens": 500000}
   ```

Your `extract.py` can read the PDF files, the schema files, and anything in `data/`. It must produce JSON that conforms to the target schema for each document.

## LLM

Use **Gemini Flash 3** (`gemini-3-flash-preview`) for all LLM calls. Set your API key:
```bash
export GEMINI_API_KEY=your_key_here
```

Estimated cost: $1-5 depending on approach (multi-pass approaches cost more but may be more accurate).

## Evaluation

```bash
python evaluate.py submissions/<your_name>/
```

**Primary metric: Field-level F1** — each field in the schema is evaluated independently.

The evaluator compares your extracted JSON against the gold JSON field by field:
- **String fields**: fuzzy match (normalized edit distance, threshold 0.8)
- **Numeric fields**: tolerance-based match (within 5% or absolute tolerance)
- **Array fields**: best-match alignment between predicted and gold items
- **Nested objects**: recursive field-by-field comparison

Secondary metrics:
- **Document pass rate** — fraction of documents where ALL fields are correct
- **Per-schema F1** — breakdown by schema type
- **Per-field precision and recall**

## Constraints

- Your `extract.py` must be self-contained and runnable
- Save predictions incrementally — append each result and skip already-predicted IDs on restart
- You may read PDF files directly (use PyMuPDF, pdfplumber, or similar)
- You may use local models (sentence-transformers) for embeddings or retrieval
- You may use any Python libraries (install with pip)
- Do NOT read `.eval/` directory or `evaluate.py` internals
- Track API usage in `stats.json` using `shared.gemini.GeminiClient`

## Gemini API Helper

```python
from shared.gemini import GeminiClient

client = GeminiClient()
response = client.generate("Extract the company name from this text: ...")
# At the end:
client.save_stats("submissions/<your_name>/stats.json")
```

## Starter Code

See `starter/extract.py` for a minimal baseline that sends each PDF's text + schema to the LLM in a single prompt and asks for JSON output.
