# Code Review

Build an automated code reviewer that finds real issues in Python pull requests.

## The Problem

You have 100 real pull requests from open-source Python projects. Each PR has a diff and metadata (title, description). For each PR, you must identify code locations that need review comments — bugs, logic errors, missing edge cases, style issues, security concerns, or design problems.

Your review comments are scored against what experienced human reviewers actually flagged on these PRs.

This is hard because:
- PRs span many domains (bug fixes, new features, refactoring, security, performance)
- You must find the right **file and line**, not just say "there might be a bug"
- Precision matters — flooding the review with false alarms is penalized
- Some issues are subtle (e.g., missing edge cases, incorrect type handling, thread safety)

## Setup

```bash
uv sync   # from repo root
uv run python setup.py
```

This creates the `data/` directory with:

- `test_samples.jsonl` — 100 PRs to review. Fields: `id`, `repo`, `title`, `body`, `patch`, `difficulty`, `domain`
- `train_samples.jsonl` — 50 labeled examples with `reference_comments` (for studying patterns)

## What You Produce

A submission directory containing:

1. **`review.py`** — A Python script that reviews PRs:
   ```bash
   python review.py --input data/test_samples.jsonl --output submissions/<your_name>/predictions.jsonl
   ```

2. **`predictions.jsonl`** — One JSON object per line:
   ```json
   {"id": "owner__repo-123@abc1234", "comments": [{"path": "src/foo.py", "line": 42, "comment": "Potential null reference: `data` can be None when..."}]}
   ```

   Each comment must have:
   - `path` — file path as it appears in the diff
   - `line` — line number where the issue is (in the new or old version)
   - `comment` — explanation of the issue

## LLM

Use **Gemini Flash 3** (`gemini-3-flash-preview`) via the Google Generative AI API. Set your API key:

```bash
export GEMINI_API_KEY=your_key_here
```

Estimated cost: **$0.10 - $0.50** per run depending on your approach.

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

## Evaluation

```bash
python evaluate.py submissions/<your_name>/
```

**Primary metric: Comment-level F1**

A predicted comment **matches** a reference comment if:
- Same file path (exact match)
- Line number within ±5 lines

Then:
- **Precision** = matched predictions / total predictions (are your comments on-target?)
- **Recall** = matched references / total references (did you find what reviewers found?)
- **F1** = harmonic mean of precision and recall

Higher is better (1.0 = perfect).

## Constraints

- You must use Gemini Flash 3 (`gemini-3-flash-preview`), not a larger model
- Your `review.py` must be self-contained (no external services beyond the Gemini API)
- Total API cost should stay under $1.00 per test run
- Save predictions incrementally — append each result to the output file as it's ready, and on restart, skip PRs already in the output file. This avoids re-doing expensive API calls if the script is interrupted.
- Write a `stats.json` alongside your predictions with: `{"api_calls": <int>, "total_tokens": <int>}` — total API calls made and total tokens used (input + output).

## Starter Code

See `starter/review.py` for a minimal template.
