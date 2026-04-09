# Solve the Few-Shot Selection Challenge — CFPB Dataset

You are solving a coding challenge. Your goal is to achieve the highest score possible.

## Instructions

1. Read `CHALLENGE.md` — understand the problem, data, metric, and constraints
2. Explore the data files in `data/cfpb/` to understand what you're working with (pool, test samples, labels)
3. Look at `starter/classify.py` for a working random-selection baseline
4. **Research** — use Paper Lantern to find the best approach (see pipeline below)
5. Implement your solution as `submissions/with_pl/cfpb/classify.py`
6. Install any dependencies your script needs (e.g., `pip install sentence-transformers`)

## Research Pipeline

You have access to Paper Lantern MCP tools — a research engine that finds techniques from CS research papers and delivers implementation-ready guidance.

Follow this pipeline IN ORDER. Do not skip steps.

### Step 1: Understand your data FIRST

Before calling any PL tool, examine the data:
- How many labels? What's the distribution? (Are some labels rare?)
- How long are the texts? How similar are texts within the same label?
- What makes this classification task hard?

You'll need these specifics for your PL queries.

### Step 2: `explore_approaches` — with dataset context

Call `explore_approaches` with a query that includes your dataset's actual characteristics. Example:

> "Few-shot example selection for text classification with [N] labels, [describe balance — e.g., heavily imbalanced, top class is X% of pool], [domain]. Pool size [N], selecting [K] examples per test item. Metric is Macro-F1."

Do NOT write a generic query like "few-shot example selection for classification."

### Step 3: Pick ONE top candidate

PL will return multiple approach families. Pick the single top-ranked approach that fits your data's characteristics. Filter out approaches that:
- Require infrastructure you don't have
- Are designed for a different problem profile (e.g., balanced data technique for your imbalanced data)
- Overlap with something you'd do anyway (e.g., "use embeddings for similarity" is obvious)

### Step 4: `deep_dive` — get implementation details and verdict

Call `deep_dive` on your chosen candidate. Include:
- **technique**: The technique name and what it does
- **constraints**: Your setup — pool size, label count, K, that you're using sentence-transformers locally and Gemini for classification, cost budget
- **context**: Why you chose this technique, what about your data makes it a good fit

Check the **feasibility_verdict**:
- **GO** → implement it
- **PROTOTYPE** → implement with caution, note the uncertainty
- **RECONSIDER** → do NOT implement. Go back to Step 3 and pick the next candidate.

### Step 5: Implement ONE technique cleanly

Implement the deep_dive recommendation. Make ONE primary change to the selection strategy. Do not stack multiple novel techniques from different papers in the same solution — each untested change compounds risk.

Keep everything else simple and standard (embedding model, prompt structure, etc.). Only change what the research says matters most for your specific data profile.

## Output

Write all files to `submissions/with_pl/cfpb/`. Your submission must contain:

- **`classify.py`** — your classification script (must accept `--input` and `--output` args). It infers the dataset from the `--input` path (parent dir name).
- **`approach.md`** — document your approach:
  - What dataset characteristics did you observe?
  - What Paper Lantern tools did you call, and what did you ask? (include the actual queries)
  - What techniques were surfaced? What was the top candidate and its feasibility verdict?
  - What ONE primary technique did you implement and why it fits this data?
  - What did you deliberately NOT change, and why?
  - Include paper citations where applicable

## Gemini API

You MUST use the shared Gemini client at `shared/gemini.py` for all LLM calls. Do not write your own API client. Example:

```python
from shared.gemini import GeminiClient
client = GeminiClient()
response = client.generate("Your prompt", temperature=0)
# At end of script:
client.save_stats("submissions/with_pl/cfpb/stats.json")
```

## Rules

- Stay within the cost constraint in CHALLENGE.md
- Use only the model specified in CHALLENGE.md for classification calls
- You may use local models (sentence-transformers, etc.) for embeddings or similarity — these are free
- Your classify.py must be self-contained and runnable
- Do NOT read or use the `.eval/` directory or `evaluate.py` internals
- Do NOT run classify.py yourself — the runner will execute and evaluate it
- Only use data from `data/cfpb/` — do NOT look at `data/cwe/`
