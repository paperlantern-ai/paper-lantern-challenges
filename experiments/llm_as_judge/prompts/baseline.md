# Solve the Summary Evaluation Challenge

You are solving a coding challenge. Your goal is to achieve the highest score possible.

## Instructions

1. Read `CHALLENGE.md` — understand the problem, data, metric, and constraints
2. Explore the data files in `data/` to understand the format (source text, summaries, reference summaries, expert scores in train)
3. Look at `starter/run.py` for a minimal template
4. Design your approach — think carefully about rubric design and calibration
5. Implement your solution as `submissions/baseline/judge.py`
6. Install any dependencies your script needs (e.g., `pip install ...`)

## Approach

Solve this challenge using your own knowledge and reasoning. Think carefully about what strategies and techniques would work best, then implement your best approach. Prefer simpler, more efficient approaches when accuracy is similar.

## Gemini API

You MUST use the shared Gemini client at `shared/gemini.py` for all LLM calls. Do not write your own API client. Example:

```python
from shared.gemini import GeminiClient
client = GeminiClient()
response = client.generate("Your prompt", temperature=0)
# At end of script:
client.save_stats("submissions/baseline/stats.json")
```

## Output

Write all files to `submissions/baseline/`. Your submission must contain:

- **`judge.py`** — your judging script (must accept `--input` and `--output` args)
- **`approach.md`** — document your approach:
  - What strategy did you choose and why?
  - What key design decisions did you make?
  - What alternatives did you consider?

## Rules

- Stay within the cost constraint in CHALLENGE.md
- Use only the model specified in CHALLENGE.md
- Your judge.py must be self-contained and runnable
- Do NOT read or use the `.eval/` directory or `evaluate.py` internals
- You MAY run your judge on a subset of `data/train_samples.jsonl` to validate — train samples include expert scores, so you can compute Spearman correlation per dimension and improve your approach. Do at most 2 validate-and-fix cycles before finalizing. A cycle = running your judge on train examples + analyzing results + modifying your code. Each time you execute your judge on train data counts as one cycle, regardless of how many code changes you make before the next run.
- Do NOT run your judge on `data/test_samples.jsonl` yourself — the runner will execute and evaluate it
- Only use data from `data/test_samples.jsonl` and `data/train_samples.jsonl`
