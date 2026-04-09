# Text-to-SQL

Generate SQL queries from natural language questions over database schemas.

## The Problem

You have 100 natural language questions, each paired with a database schema (CREATE TABLE statements) and a few sample rows. Your job is to generate the SQL query that answers each question correctly.

The schemas range from single-table lookups to multi-table joins with aggregations, subqueries, and GROUP BY / HAVING clauses. Questions span domains like healthcare, finance, retail, and logistics.

## Setup

```bash
uv sync   # from repo root
uv run python experiments/text_to_sql/setup.py
```

This creates the `data/` directory with:

- `test_samples.jsonl` -- 100 questions to solve. Fields: `id`, `question`, `db_schema`, `sample_rows`
- `train_samples.jsonl` -- 500 labeled examples (for studying patterns, few-shot examples, etc.). Same fields plus `sql`

Each sample includes:
- **`question`** -- the natural language question
- **`db_schema`** -- CREATE TABLE statements defining the database
- **`sample_rows`** -- a few INSERT statements showing example data (so you can see column types and realistic values)

## What You Produce

A submission directory containing:

1. **`solve.py`** -- a Python script that generates SQL predictions:
   ```bash
   python solve.py --input data/test_samples.jsonl --output submissions/<your_name>/predictions.jsonl
   ```

2. **`predictions.jsonl`** -- one JSON object per line:
   ```json
   {"id": "test_0001", "predicted_sql": "SELECT region, SUM(amount) FROM orders GROUP BY region"}
   ```

## LLM

Use **Gemini Flash 3** (`gemini-3-flash-preview`) via the Google Generative AI API. Set your API key:

```bash
export GEMINI_API_KEY=your_key_here
```

Estimated cost: **$0.05 - $0.30** per run depending on your approach.

## Evaluation

```bash
python evaluate.py submissions/<your_name>/
```

**Primary metric: Execution Accuracy** (0.0 to 1.0)

For each question, the evaluator creates a SQLite database from the schema and data, runs both the ground truth SQL and your predicted SQL, and compares results. Your score is the fraction of questions where the results match.

- Results are compared as **sorted sets of tuples** (order-independent)
- If your SQL throws an error, that question scores 0.0
- If your SQL returns an empty result and the ground truth is also empty, that scores 1.0

The evaluator also reports:
- **Valid SQL Rate** -- fraction of predictions that are syntactically valid SQL
- **Exact Match Rate** -- fraction where your SQL exactly matches the ground truth (normalized)

## Constraints

- You must use Gemini Flash 3 (`gemini-3-flash-preview`), not a larger model
- Your `solve.py` must be self-contained (no external services beyond the Gemini API)
- Total API cost should stay under $1.00 per run
- Save predictions incrementally -- append each result to the output file as it's ready, and on restart, skip questions already in the output file
- Write a `stats.json` alongside your predictions with: `{"api_calls": <int>, "total_tokens": <int>}`

## Gemini API Helper

Use the shared Gemini client at `shared/gemini.py` (repo root). It handles API setup, retries, and token tracking:

```python
from shared.gemini import GeminiClient

client = GeminiClient()
response = client.generate("Your prompt here", temperature=0)

# At the end of your script:
client.save_stats("submissions/<your_name>/stats.json")
```

Note: `run.py` sets `PYTHONPATH` to the repo root, so `from shared.gemini import ...` works automatically.

## Starter Code

See `starter/run.py` for a minimal template.
