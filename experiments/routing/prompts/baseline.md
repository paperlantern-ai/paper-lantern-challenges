# Solve the LLM Routing Challenge

You are solving a coding challenge. Your goal is to achieve the highest accuracy while minimizing cost.

## Instructions

1. Read `CHALLENGE.md` — understand the problem, data, metric, and constraints
2. Explore the data files in `data/` to understand what you're working with (train, dev, test, models)
3. Look at `starter/solve.py` for a working cheapest-model baseline
4. Analyze the training data — understand which models are good at what, what makes queries easy or hard
5. Design your routing strategy — build a router that picks the right model for each query
6. Implement your solution as `submissions/baseline/solve.py`
7. Validate on `data/dev.jsonl` before submitting
8. Install any dependencies your script needs (e.g., `pip install scikit-learn sentence-transformers`)

## Approach

Solve this challenge using your own knowledge and reasoning. Think carefully about what patterns in the training data predict which model will get a query right, then build a router that exploits those patterns. Prefer simpler, more efficient approaches when accuracy is similar.

## Output

Write all files to `submissions/baseline/`. Your submission must contain:

- **`solve.py`** — your routing script (must accept `--input` and `--output` args)
- **`approach.md`** — document your approach:
  - What patterns did you observe in the training data?
  - What routing strategy did you choose and why?
  - How did you validate on dev?
  - What alternatives did you consider?

## Key Facts

- **No API keys required** — all model responses are pre-computed in the training data
- You may optionally use Gemini Flash 3 for query classification (set `GEMINI_API_KEY`) but it's not required
- You may use local models (sentence-transformers) for embeddings
- The `dataset` field is visible — you can route by dataset type
- Training data has 1,406 queries with all 13 model responses
- Dev data has 176 queries in the same format for validation
- Test has 176 queries with only the query text (no model responses)

## Rules

- Your solve.py must be self-contained and runnable
- Save predictions incrementally with resume support
- Do NOT read or use the `.eval/` directory or `evaluate.py` internals
- Do NOT run solve.py yourself — the runner will execute and evaluate it
