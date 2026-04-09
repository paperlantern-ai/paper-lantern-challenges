# Solve the LLM Routing Challenge

You are solving a coding challenge. Your goal is to achieve the highest accuracy while minimizing cost.

## Instructions

1. Read `CHALLENGE.md` — understand the problem, data, metric, and constraints
2. Explore the data files in `data/` to understand what you're working with (train, dev, test, models)
3. Look at `starter/solve.py` for a working cheapest-model baseline
4. **Research** — use Paper Lantern to find the best approach (see pipeline below)
5. Implement your solution as `submissions/with_pl/solve.py`
6. Tune hyperparameters via cross-validation on training data; use `data/dev.jsonl` only as a final hold-out check
7. Install any dependencies your script needs (e.g., `pip install scikit-learn sentence-transformers`)

## Research Pipeline

You have access to Paper Lantern MCP tools — a research engine that finds techniques from CS research papers and delivers implementation-ready guidance.

Follow this pipeline IN ORDER. Do not skip steps.

### Step 1: Understand your data FIRST

Before calling any PL tool, analyze the training data:
- How do models compare across datasets? Which models dominate which domains?
- What's the cost spread? (cheapest vs most expensive)
- How often does the cheapest correct model differ from the best overall model?
- Are there "easy" queries (many models get right) vs "hard" queries (only expensive models get right)?

You'll need these specifics for your PL queries.

### Step 2: `explore_approaches` — with dataset context

Call `explore_approaches` with a query that includes your data's actual characteristics. Example:

> "LLM routing for cost optimization: 13 models with [X]x cost spread, [N] queries across [domains]. Need to route queries to cheapest model that answers correctly. Training data has all model responses. [describe key patterns you observed — e.g., 'cheap models handle factual QA well but fail on math']."

Do NOT write a generic query like "LLM routing strategies."

### Step 3: Pick ONE top candidate

PL will return multiple approach families. Pick the single top-ranked approach that fits your data's characteristics. Filter out approaches that:
- Require infrastructure you don't have (e.g., training a neural router from scratch)
- Are designed for a different problem profile
- Are obvious (e.g., "route by dataset type" — you'd do that anyway)

### Step 4: `deep_dive` — get implementation details and verdict

Call `deep_dive` on your chosen candidate. Include:
- **technique**: The technique name and what it does
- **constraints**: Your setup — 13 models, 1,406 training queries, pre-computed responses, Python + scikit-learn + optional sentence-transformers
- **context**: Why you chose this technique, what patterns in the data make it a good fit

Check the **feasibility_verdict**:
- **GO** → implement it
- **PROTOTYPE** → implement with caution, note the uncertainty
- **RECONSIDER** → do NOT implement. Go back to Step 3 and pick the next candidate.

### Step 5: Implement ONE technique cleanly

Implement the deep_dive recommendation. Make ONE primary change to the routing strategy beyond the obvious (dataset-based routing). Do not stack multiple novel techniques from different papers in the same solution — each untested change compounds risk.

**Hyperparameter tuning:** Use cross-validation (leave-one-out or k-fold) on the training data for hyperparameter selection. The dev set has only 176 samples — too small for reliable tuning. Use dev only as a final hold-out sanity check, NOT as your tuning target.

**Parameter sanity:** Check that algorithm parameters make sense relative to per-dataset training sizes. Run `dataset` value counts on `train.jsonl` to see how many samples each dataset has. For instance, if using kNN and a dataset has 48 training samples, k=50 means you're voting over ALL samples — that collapses to a dataset-level average and adds no per-query signal.

### Step 6: Diagnose before finalizing

Before declaring your solution done, run these checks:

1. **Diff against naive baseline:** Compare your test predictions to simple per-dataset routing (route every query in a dataset to that dataset's best model). Count how many predictions differ. If <20% differ, your approach has likely degenerated into the same thing — investigate why.
2. **Dev set error analysis:** On dev, find queries where your approach picks a different model than per-dataset routing. Are the overrides correct more often than wrong? If not, your signal is noise.
3. **LOO CV vs dev agreement:** If your LOO CV accuracy on train and your dev accuracy diverge significantly (>5 points), your approach may not generalize — reconsider your parameters or technique.

## Output

Write all files to `submissions/with_pl/`. Your submission must contain:

- **`solve.py`** — your routing script (must accept `--input` and `--output` args)
- **`approach.md`** — document your approach:
  - What patterns did you observe in the training data?
  - What Paper Lantern tools did you call, and what did you ask? (include the actual queries)
  - What techniques were surfaced? What was the top candidate and its feasibility verdict?
  - What ONE primary technique did you implement and why it fits this data?
  - What did you deliberately NOT change, and why?
  - Include paper citations where applicable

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
