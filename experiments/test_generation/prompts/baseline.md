# Test Generation Challenge — Baseline

## Your Task

Build a solution that generates high-quality unit tests for Python functions. Your tests will be scored by **mutation testing** — we inject small bugs into each function and check how many your tests catch.

## Instructions

1. Read `experiments/test_generation/CHALLENGE.md` for the full problem description, data format, and scoring metric.
2. Examine the data:
   - `data/train_samples.jsonl` — training functions with example tests
   - `data/test_samples.jsonl` — test functions (generate tests for these)
3. Look at `experiments/test_generation/starter/solve.py` for a minimal template.

## Approach

Solve this challenge using your own knowledge and reasoning. Think carefully about what testing strategies would maximize mutation score — consider edge cases, boundary conditions, error paths, and how small code changes could escape detection.

## Deliverables

Create in `submissions/baseline/`:

1. **`solve.py`** — Your solution script. Must accept `--input` and `--output` args.
2. **`approach.md`** — Brief explanation of your strategy and key design decisions.

## Rules

- Use `gemini-3-flash-preview` via `from shared.gemini import GeminiClient` only
- Keep total API cost under $1.00
- Output must be resume-safe (append mode, skip existing IDs)
- Save API stats via `client.save_stats()`
- Do NOT read `.eval/` directory or `evaluate.py` internals
- You may validate on train data (max 2 validate-and-fix cycles) before running on test data
- Do NOT run your solution on test data yourself — the runner does that

## Validation

To validate on train data:
```bash
uv run python submissions/baseline/solve.py \
    --input data/train_samples.jsonl \
    --output submissions/baseline/train_predictions.jsonl
uv run python experiments/test_generation/evaluate.py submissions/baseline/
```

Check your mutation score on train, then iterate on your approach (max 2 cycles).
