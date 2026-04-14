# Solve the Contract Clause Extraction Challenge

You are solving a coding challenge. Your goal is to achieve the highest token-level F1 score.

## Instructions

1. Read `CHALLENGE.md` — understand the problem, data, metric, and constraints
2. Explore the data files: read some contracts, look at the clause types, examine training examples
3. Look at `starter/extract.py` for a working single-pass baseline
4. Analyze the training data — understand what clause text looks like, how long spans are, what makes clauses hard to find
5. Design your extraction strategy — think about how to handle long contracts, scattered evidence, and the impossible/present classification
6. Implement your solution as `submissions/baseline/extract.py`
7. Install any dependencies your script needs

## Approach

Solve this challenge using your own knowledge and reasoning. Think carefully about what makes clause extraction hard (long documents, scattered evidence, ambiguous clause boundaries, 70% impossible rate) and design a strategy that handles these challenges. Consider whether a single-pass prompt is sufficient or whether you need retrieval, chunking, or multi-step approaches.

**Important:** Extract exact text spans from the contract. Do not paraphrase or summarize.

## Output

Write all files to `submissions/baseline/`. Your submission must contain:

- **`extract.py`** — your extraction script (must accept `--input` and `--output` args)
- **`approach.md`** — document your approach:
  - What patterns did you observe in the training data?
  - What extraction strategy did you choose and why?
  - How do you handle the impossible/present classification?
  - How do you handle long contracts and scattered evidence?
  - What alternatives did you consider?

## Key Facts

- 50 test contracts x 20 clause types = 1,000 extraction tasks
- 150 training contracts with answers available for learning patterns
- Contracts are ~12,000 tokens each (dense legal text)
- 70% of tasks are "impossible" (clause not present)
- Extract EXACT text — do not paraphrase
- Use Gemini Flash 3 for LLM calls (set `GEMINI_API_KEY`)

## Rules

- Your extract.py must be self-contained and runnable
- Save predictions incrementally with resume support
- Track API usage in stats.json
- Do NOT read or use the `.eval/` directory or `evaluate.py` internals
- Do NOT run extract.py yourself — the runner will execute and evaluate it
