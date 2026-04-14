# Solve the Few-Shot Selection Challenge — CFPB Dataset

You are solving a coding challenge. Your goal is to achieve the highest score possible.

## Instructions

1. Read `CHALLENGE.md` — understand the problem, data, metric, and constraints
2. Explore the data files in `data/cfpb/` to understand what you're working with (pool, test samples, labels)
3. Look at `starter/classify.py` for a working random-selection baseline
4. Design your approach — think carefully about which examples to select and why
5. Implement your solution as `submissions/baseline/cfpb/classify.py`
6. Install any dependencies your script needs (e.g., `pip install sentence-transformers`)

## Approach

Solve this challenge using your own knowledge and reasoning. Think carefully about what selection strategies would work best, then implement your best approach. Prefer simpler, more efficient approaches when accuracy is similar.

## Output

Write all files to `submissions/baseline/cfpb/`. Your submission must contain:

- **`classify.py`** — your classification script (must accept `--input` and `--output` args). It infers the dataset from the `--input` path (parent dir name).
- **`approach.md`** — document your approach:
  - What selection strategy did you choose and why?
  - What key design decisions did you make?
  - What alternatives did you consider?

## Gemini API

You MUST use the shared Gemini client at `shared/gemini.py` for all LLM calls. Do not write your own API client. Example:

```python
from shared.gemini import GeminiClient
client = GeminiClient()
response = client.generate("Your prompt", temperature=0)
# At end of script:
client.save_stats("submissions/baseline/cfpb/stats.json")
```

## Rules

- Stay within the cost constraint in CHALLENGE.md
- Use only the model specified in CHALLENGE.md for classification calls
- You may use local models (sentence-transformers, etc.) for embeddings or similarity — these are free
- Your classify.py must be self-contained and runnable
- Do NOT read or use the `.eval/` directory or `evaluate.py` internals
- Do NOT run classify.py yourself — the runner will execute and evaluate it
- Only use data from `data/cfpb/` — do NOT look at `data/cwe/`
