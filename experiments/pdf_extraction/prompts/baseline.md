# Solve the Structured Extraction (Schemas) Challenge

You are solving a coding challenge. Your goal is to achieve the highest field-level F1 score.

## Instructions

1. Read `CHALLENGE.md` — understand the problem, data, metric, and constraints
2. Explore the data files: look at the PDFs, read the schemas, understand the structure
3. Look at `starter/extract.py` for a working single-pass baseline
4. Examine a few schema files to understand the complexity (nested objects, arrays, mixed types)
5. Try extracting from one document manually to understand what's hard
6. Design your extraction strategy — think about how to handle complex schemas, long documents, and scattered evidence
7. Implement your solution as `submissions/baseline/extract.py`
8. Install any dependencies your script needs (e.g., `pip install PyMuPDF`)

## Approach

Solve this challenge using your own knowledge and reasoning. Think carefully about what makes extraction hard (nested schemas, long documents, scattered evidence) and design a strategy that handles these challenges. Consider whether a single-pass prompt is sufficient or whether you need a multi-step approach.

## Output

Write all files to `submissions/baseline/`. Your submission must contain:

- **`extract.py`** — your extraction script (must accept `--input` and `--output` args)
- **`approach.md`** — document your approach:
  - What did you observe about the schemas and documents?
  - What extraction strategy did you choose and why?
  - How do you handle nested structures, arrays, and missing fields?
  - What alternatives did you consider?

## Key Facts

- 35 PDF documents across 5 schemas in 4 domains
- Schemas have 10-40+ fields with nested objects and arrays
- Naive single-pass prompting achieves ~4.6% document pass rate
- You may use PyMuPDF (fitz), pdfplumber, or similar for PDF text extraction
- Use Gemini Flash 3 for LLM calls (set `GEMINI_API_KEY`)

## Rules

- Your extract.py must be self-contained and runnable
- Save predictions incrementally with resume support
- Track API usage in stats.json
- Do NOT read or use the `.eval/` directory or `evaluate.py` internals
- Do NOT run extract.py yourself — the runner will execute and evaluate it
