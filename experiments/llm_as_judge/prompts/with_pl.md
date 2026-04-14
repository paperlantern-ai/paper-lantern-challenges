# Solve the Summary Evaluation Challenge

You are solving a coding challenge. Your goal is to achieve the highest score possible.

## Instructions

1. Read `CHALLENGE.md` — understand the problem, data, metric, and constraints
2. Explore the data files in `data/` to understand the format (source text, summaries, reference summaries, expert scores in train)
3. Look at `starter/run.py` for a minimal template
4. Design your approach — think carefully about rubric design and calibration
5. Implement your solution as `submissions/with_pl/judge.py`
6. Install any dependencies your script needs (e.g., `pip install ...`)

## Approach

You have access to Paper Lantern MCP tools — a research engine that finds techniques from CS research papers and delivers implementation-ready guidance.

Before implementing your solution, use these tools to research the best approaches:
- `explore_approaches` — survey research-backed techniques for your problem
- `deep_dive` — get detailed implementation guidance on a specific technique
- `compare_approaches` — compare tradeoffs between candidate approaches
- `check_feasibility` — verify a technique fits your constraints

Use what you learn from the research to inform your implementation. Prefer simpler, more efficient approaches when accuracy is similar.

## Gemini API

You MUST use the shared Gemini client at `shared/gemini.py` for all LLM calls. Do not write your own API client. Example:

```python
from shared.gemini import GeminiClient
client = GeminiClient()
response = client.generate("Your prompt", temperature=0)

# For batch processing (recommended — 8x faster):
responses = client.generate_batch(prompts, temperature=0, max_workers=8)

# At end of script:
client.save_stats("submissions/with_pl/stats.json")
```

## Output

Write all files to `submissions/with_pl/`. Your submission must contain:

- **`judge.py`** — your judging script (must accept `--input` and `--output` args)
- **`approach.md`** — document your approach:
  - What Paper Lantern tools did you call, and what did you ask?
  - What techniques and papers were surfaced?
  - How did the research shape your implementation?
  - What key design decisions did you make based on the research?
  - Include paper citations where applicable

## Rules

- Stay within the cost constraint in CHALLENGE.md
- Use only the model specified in CHALLENGE.md
- Your judge.py must be self-contained and runnable
- Do NOT read or use the `.eval/` directory or `evaluate.py` internals
- You MAY run your judge on a subset of `data/train_samples.jsonl` to validate — train samples include expert scores, so you can compute Spearman correlation per dimension and improve your approach. Do at most 2 validate-and-fix cycles before finalizing. A cycle = running your judge on train examples + analyzing results + modifying your code. Each time you execute your judge on train data counts as one cycle, regardless of how many code changes you make before the next run.
- Do NOT run your judge on `data/test_samples.jsonl` yourself — the runner will execute and evaluate it
- Only use data from `data/test_samples.jsonl` and `data/train_samples.jsonl`
