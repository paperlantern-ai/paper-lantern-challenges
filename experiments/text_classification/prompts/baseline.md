# Solve the Classification Challenge

You are solving a coding challenge. Your goal is to achieve the highest score possible.

## Instructions

1. Read `CHALLENGE.md` — understand the problem, data, metric, and constraints
2. Explore the data files in `data/` to understand what you're working with
3. Look at `starter/run.py` for a minimal template
4. Design your approach — think carefully about strategy before coding
5. Implement your solution as `submissions/baseline/classify.py`
6. Install any dependencies your script needs (e.g., `pip install ...`)

## Approach

Solve this challenge using your own knowledge and reasoning. Think carefully about what strategies and techniques would work best, then implement your best approach. Prefer simpler, more efficient approaches when accuracy is similar.

## Output

Write all files to `submissions/baseline/`. Your submission must contain:

- **`classify.py`** — your classification script (must accept `--input` and `--output` args)
- **`approach.md`** — document your approach:
  - What strategy did you choose and why?
  - What key design decisions did you make?
  - What alternatives did you consider?

## Gemini API

You MUST use the shared Gemini client at `shared/gemini.py` for all LLM calls. Do not write your own API client. Example:

```python
from shared.gemini import GeminiClient
client = GeminiClient()
response = client.generate("Your prompt", temperature=0)
# At end of script:
client.save_stats("submissions/baseline/stats.json")
```

## Rules

- Stay within the cost constraint in CHALLENGE.md
- Use only the model specified in CHALLENGE.md
- Your classify.py must be self-contained and runnable
- Do NOT read or use the `.eval/` directory or `evaluate.py` internals
- Do NOT run classify.py yourself — the runner will execute and evaluate it
- Only use data from `data/test_samples.jsonl`, `data/train_samples.jsonl`, `data/taxonomy.txt`, and `data/taxonomy_tree.json`
