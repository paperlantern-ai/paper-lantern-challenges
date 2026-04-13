# Document extraction — F1 0.444 → 0.764 (+72%)

A pattern for long-document extraction, demonstrated on contracts. The same shape applies to any task where (a) evidence is scattered across a long document and (b) many target fields legitimately don't exist.

## The two hard properties

Long-document extraction tasks tend to share two properties that break single-prompt solutions:

- **Evidence is scattered** across sections of a long document.
- **Many queries are impossible** — the target field isn't there at all. False positives cost as much as misses.

The instance here: extract 20 clause types from 50 commercial contracts ([CUAD](https://www.atticusprojectai.org/cuad/)), ~12K tokens of dense legalese each, with ~52% of clause-contract pairs impossible. Published LLM baselines on CUAD top out at **F1 0.39–0.48**. The baseline agent here hit **0.444** — right in that band.

## Baseline: one prompt, three jobs

```python
prompt = build_prompt(
    contract_text=full_contract,              # whole ~12K tokens
    clause_type=clause_type,
    few_shot=three_examples_per_clause,
    impossible_prior=clause_impossible_rate,  # calibration hint
)
answer = gemini.generate(prompt)
```

One call, three hard jobs: **locate** the right section in a long document, **decide** whether the target field exists, **copy** the span verbatim. Prompt tweaks move this a few points. They can't get you to 0.76 because the prompt has no dedicated mechanism for either failure mode. ([baseline/extract.py](submissions/baseline/extract.py))

## The reframe

If the task has two orthogonal failure modes, the fix is two stages — one per.

- Scattered evidence → **retrieve before you generate.**
- High impossible rate → **validate after you generate.**

Both are already in the literature. The agent found them in one `explore_approaches` call:

- **BEAVER** ([2603.19635](https://arxiv.org/abs/2603.19635)) — structure-aware section *selection* before generation. `score = 0.6·cosine + 0.4·lexical_ITF`. Attacks scatter.
- **PAVE** ([2603.20673](https://arxiv.org/abs/2603.20673)) — premise-aware *validation* after generation. A second LLM call asks one question: does this draft actually match the target field? Attacks false positives.

Both papers were published in **March 2026** — weeks before this experiment. Neither exists in any model's training data.

## The pipeline

```
document
   │
   ▼
[1] structure-aware section split ─────────────┐
[2] BEAVER hybrid retrieval → top-k sections   │  attacks scatter
   │                                           │
   ▼
[3] Gemini extract ──► draft span
                        │
                        ▼
[4] PAVE validation  ──────────────────────────┐  attacks false positives
                        │
                        ▼
                      answer
```

Each stage has one job. ([with_pl/extract.py](submissions/with_pl/extract.py))

## Results and honest cost

| | Baseline | With PL | Δ |
|---|---|---|---|
| F1 | 0.444 | **0.764** | +72% |
| API calls | 69 | 1,501 | 22× |
| Tokens | 326K | 4.8M | 15× |

0.764 is above published LLM SOTA on this benchmark (0.48). It also costs 15× the tokens. For a benchmark run, a few dollars. For a production system at scale, that 15× is the number that drives the decision. Not a free lunch — a different point on the cost/accuracy curve.

## What to steal

1. **Before tuning prompts, count the task's failure modes.** If there's more than one orthogonal mode, stages beat prompts. One call asked to handle both will plateau.
2. **Long-document extraction: retrieve before you generate.** Hybrid score — pure cosine under-weights exact legal terms; `~0.6·cosine + 0.4·lexical` works better on dense technical text.
3. **High "no answer" rate: build a dedicated validator.** A one-question second call is more reliable than bolting abstention onto the extractor prompt.

## Where this wouldn't help

Short docs (<2K tokens) — nothing to retrieve from. Low impossible rate (<15%) — validator payoff disappears. Tight latency budgets — two LLM calls per task won't fit a 200ms SLA.

## Reproduce

The *only* difference between the two agents was a single section of their prompt — "use your own knowledge" vs. "use Paper Lantern MCP tools to research first." Everything else downstream was the agent's doing.

```bash
uv run python run.py setup extraction_contracts
uv run python run.py run extraction_contracts baseline
uv run python run.py run extraction_contracts with_pl
uv run python run.py compare extraction_contracts

diff prompts/baseline.md prompts/with_pl.md
```
