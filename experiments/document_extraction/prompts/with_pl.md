# Solve the Contract Clause Extraction Challenge

You are solving a coding challenge. Your goal is to achieve the highest token-level F1 score.

## Instructions

1. Read `CHALLENGE.md` — understand the problem, data, metric, and constraints
2. Explore the data files: read some contracts, look at the clause types, examine training examples
3. Look at `starter/extract.py` for a working single-pass baseline
4. **Research** — use Paper Lantern to find the best approach (see pipeline below)
5. Implement your solution as `submissions/with_pl/extract.py`
6. Install any dependencies your script needs

## Research Pipeline

You have access to Paper Lantern MCP tools — a research engine that finds techniques from CS research papers and delivers implementation-ready guidance.

Follow this pipeline IN ORDER. Do not skip steps.

### Step 1: Understand your data FIRST

Before calling any PL tool, analyze the training data:
- How long are contracts? How many tokens?
- What do clause spans look like? Short phrases? Multi-sentence? Multi-paragraph?
- How often is the clause absent (is_impossible=true)?
- Are there patterns in which clause types are commonly present vs absent?
- Where in contracts do different clause types typically appear?

You'll need these specifics for your PL queries.

### Step 2: `explore_approaches` — with dataset context

Call `explore_approaches` with a query that includes your data's actual characteristics. Example:

> "Extractive clause identification from long legal contracts: 50 contracts (~12K tokens each), 20 clause types, SQuAD-style span extraction. ~52% of clause/contract pairs have no matching clause. Contracts are dense legal text with evidence scattered across sections. Best LLM baselines get F1 0.39-0.48. Using black-box LLM API (Gemini Flash). Have 150 training contracts with gold spans."

Do NOT write a generic query like "legal document extraction."

### Step 3: Pick ONE top candidate

PL will return multiple approach families. Pick the single top-ranked approach that fits your data's characteristics. Filter out approaches that:
- Require fine-tuning or model access you don't have
- Are designed for a different problem profile
- Are obvious (e.g., "read the whole contract" — you'd do that anyway)

### Step 4: `deep_dive` — get implementation details and verdict

Call `deep_dive` on your chosen candidate. Include:
- **technique**: The technique name and what it does
- **constraints**: Your setup — Gemini Flash API, 50 contracts, 20 clause types, 1,000 tasks, Python + optional sentence-transformers
- **context**: Why you chose this technique, what patterns in the data make it a good fit

Check the **feasibility_verdict**:
- **GO** → implement it
- **PROTOTYPE** → implement with caution, note the uncertainty
- **RECONSIDER** → do NOT implement. Go back to Step 3 and pick the next candidate.

### Step 5: Implement ONE technique cleanly

Implement the deep_dive recommendation. Make ONE primary change to the extraction strategy beyond naive single-pass prompting. Do not stack multiple novel techniques from different papers in the same solution — each untested change compounds risk.

**Important:** Extract exact text spans from the contract. Do not paraphrase or summarize.

## Output

Write all files to `submissions/with_pl/`. Your submission must contain:

- **`extract.py`** — your extraction script (must accept `--input` and `--output` args)
- **`approach.md`** — document your approach:
  - What patterns did you observe in the training data?
  - What Paper Lantern tools did you call, and what did you ask? (include the actual queries)
  - What techniques were surfaced? What was the top candidate and its feasibility verdict?
  - What ONE primary technique did you implement and why it fits this data?
  - What did you deliberately NOT change, and why?
  - Include paper citations where applicable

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
