# Test Generation Challenge — With Paper Lantern

## Your Task

Build a solution that generates high-quality unit tests for Python functions. Your tests will be scored by **mutation testing** — we inject small bugs into each function and check how many your tests catch.

## Instructions

1. Read `experiments/test_generation/CHALLENGE.md` for the full problem description, data format, and scoring metric.
2. Examine the data:
   - `data/train_samples.jsonl` — training functions with example tests
   - `data/test_samples.jsonl` — test functions (generate tests for these)
3. Look at `experiments/test_generation/starter/solve.py` for a minimal template.

## Approach

You have access to **Paper Lantern MCP tools** — a research engine that searches 200K+ CS papers and synthesizes actionable implementation guidance.

**Before implementing your solution**, use these tools to research the best approaches for LLM-based test generation:

- **`explore_approaches`** — Survey research-backed techniques for improving test quality, mutation score, and edge case coverage when generating tests with LLMs
- **`deep_dive`** — Get detailed implementation guidance on a specific technique (e.g., mutation-aware prompting, boundary value analysis, coverage-guided generation)
- **`compare_approaches`** — Compare tradeoffs between different test generation strategies
- **`check_feasibility`** — Verify a technique works within your constraints (Gemini Flash, $1 budget, prompt-only)

Use what you learn from the research to inform your implementation. The research may suggest multi-pass approaches, specific prompt structures, or systematic testing methodologies that improve mutation score.

## Deliverables

Create in `submissions/with_pl/`:

1. **`solve.py`** — Your solution script. Must accept `--input` and `--output` args.
2. **`approach.md`** — Must include:
   - What Paper Lantern tools you called and what queries you used
   - What techniques and papers were surfaced
   - How the research shaped your implementation decisions
   - Key design choices and why you made them
   - Paper citations from the research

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
uv run python submissions/with_pl/solve.py \
    --input data/train_samples.jsonl \
    --output submissions/with_pl/train_predictions.jsonl
uv run python experiments/test_generation/evaluate.py submissions/with_pl/
```

Check your mutation score on train, then iterate on your approach (max 2 cycles).
