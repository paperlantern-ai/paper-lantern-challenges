# Prompt examples - Macro-F1 0.193 → 0.324 (+68%)

A pattern for few-shot example selection, demonstrated on text classification. The same shape applies to any task where (a) you choose which examples to put in a prompt and (b) the label space is large enough that random picks miss most classes.

## Why example selection is hard

Picking few-shot examples feels like a judgment call. In practice, two structural properties make random or intuition-based selection fail:

- **Rare classes vanish.** With 42 labels and 5 example slots, random selection almost never includes the test item's class. Worse, imbalanced pools make this systematic - if 70% of examples share two labels, similarity-based retrieval returns those labels for nearly every query.
- **Similar classes need contrast.** "Credit reporting" vs. "Credit card" vs. "Debt collection" have overlapping language. Without examples that draw the boundary, the model conflates them. The right contrasting pair matters more than the right count.

The instance here: classify 100 consumer complaints ([CFPB](https://www.consumerfinance.gov/data-research/consumer-complaints/)) into 42 hierarchical product categories from a pool of 500 labeled examples. The pool is extremely skewed - the top 2 labels hold 70% of examples, and 20 labels have exactly one example each. Macro-F1 punishes every missed rare class equally. The baseline scored **0.193**.

**Paper Lantern** surveyed 119 papers and surfaced three lines of work that each attack one of those properties. [KATE](https://arxiv.org/abs/2101.06804) (2021) established kNN-based example retrieval as a baseline. [Dr.ICL](https://arxiv.org/abs/2305.14128) (2023) showed that diversity among selected examples improves in-context learning, especially under class imbalance. A 2024 study on [retrieval-style ICL for hierarchical classification](https://arxiv.org/abs/2406.17534) demonstrated that decomposing a flat label space into parent-then-child stages reduces confusion among similar classes. The PL agent combined these into a single pipeline - dense retrieval, MMR diversity reranking, hierarchical two-stage prompting - moving Macro-F1 from 0.193 to 0.324.

## Baseline: retrieve similar, hope for diversity

```python
# Get top candidates by similarity
top_indices = np.argsort(sims)[-TOP_CANDIDATES:][::-1]

# From top 40 candidates, greedily pick one per unique label first
for idx, sim in candidates:
    label = pool[idx]["label"]
    if label not in seen_labels and len(selected) < k:
        selected.append(idx)
        seen_labels.add(label)
```

The baseline embeds everything with sentence-transformers, retrieves the top 40 most similar pool items, then greedily picks one example per unique label before filling remaining slots by similarity. This is a reasonable heuristic - it already tries for label diversity. But it operates on a flat label space of 42 categories in a single prompt, and its diversity mechanism is first-come-first-served within the similarity window. When the pool is 70% two labels, those labels dominate the top-40 window, and greedy dedup still wastes most slots on majority-class neighbors. ([baseline/cfpb/classify.py](submissions/baseline/cfpb/classify.py))

## Decompose the label space, then diversify within each level

The core insight: a flat 42-way classification with 8 examples is an underspecified problem. A hierarchical decomposition into 12-way parent classification followed by narrowband child classification is two well-specified problems.

**Hard property 1: rare classes vanish** → MMR diversity reranking. Maximum Marginal Relevance ([Carbonell & Goldstein, 1998](https://dl.acm.org/doi/10.1145/290941.291025)) selects examples that are relevant to the query *and* diverse from each other. The scoring function: `score = alpha * relevance - (1 - alpha) * max_similarity_to_selected`. With alpha=0.6, each new example must be similar to the test item but dissimilar to examples already chosen. This directly counters majority-class flooding - once a "Credit reporting" example is selected, additional "Credit reporting" examples pay a diversity penalty, making room for rarer classes.

**Hard property 2: similar classes need contrast** → hierarchical two-stage prompting. Stage 1 classifies into 12 parent categories (e.g., "Credit reporting" vs. "Credit card"). Stage 2 filters the pool to the predicted parent and classifies among its 1-9 children. Each stage sees only the labels it needs to distinguish, and the few-shot examples come from within the relevant slice. This is the approach from [retrieval-style ICL for hierarchical classification](https://arxiv.org/abs/2406.17534), adapted to use MMR at both stages.

Key hyperparameters from the PL deep dive: alpha=0.6 for the relevance-diversity balance, K=30 candidate pool narrowed to 10 examples for parent stage, K=8 for child stage.

## The pipeline

```
test item
  ↓
embed with sentence-transformers
  ↓
retrieve top-30 similar pool items
  ↓
MMR rerank → 10 diverse examples           (counters majority-class flooding)
  ↓
Stage 1: classify into 12 parent categories
  ↓
filter pool to predicted parent
  ↓
retrieve + MMR rerank → 8 diverse examples  (examples now from the right neighborhood)
  ↓
Stage 2: classify into child label
  ↓
fuzzy-match to valid label
  ↓
prediction
```

([with_pl/cfpb/classify.py](submissions/with_pl/cfpb/classify.py))

## What to steal

1. **When your label space is hierarchical, classify in stages.** A 42-way flat prompt forces the model to do two things at once - pick the right family and the right member. Two focused prompts with 10 and 8 examples each outperform one 42-way prompt with 8 examples.
2. **Use MMR to select few-shot examples, not just top-K similarity.** Pure similarity retrieval under class imbalance returns near-duplicates from the majority class. MMR with alpha=0.6 is a one-function fix: `score = 0.6 * relevance - 0.4 * max_sim_to_selected`.
3. **Macro-F1 demands rare-class coverage - design your selection for it.** If your metric weights all classes equally, your example selection must too. Random and similarity-based selection are implicitly weighted by class frequency.
4. **Filter the pool before retrieving.** After stage 1 predicts a parent category, stage 2 retrieves only from that parent's examples. This turns a needle-in-a-haystack retrieval into a manageable selection problem.

## Results and honest cost

| | Baseline | With PL | Delta |
|---|---|---|---|
| Macro-F1 | 0.193 | **0.324** | +68% |
| API calls | 400 | 1,000 | 2.5x |
| Tokens | 620K | 1.35M | 2.2x |

The two-stage approach doubles the API calls (two LLM calls per test item instead of one), but token cost only grows 2.2x because each stage uses a narrower prompt. At Gemini Flash 3 pricing, both runs cost under $0.20. The cost tradeoff here is modest - the real cost is the engineering time to build the pipeline, which PL compressed by surfacing the right papers and hyperparameters.

0.324 Macro-F1 is still low in absolute terms. With 42 labels, 20 of which have a single pool example, even a well-designed selection strategy struggles - some classes simply lack enough training signal for few-shot prompting to work. The gain is in the right tail: the PL approach correctly classifies items in rare classes that the baseline never gets right.

## Where this wouldn't help

Few classes (<5 labels) - random selection already covers most classes in each prompt. Balanced pools - MMR's diversity penalty adds complexity without payoff when similarity retrieval naturally returns diverse labels. Single-stage label spaces - if categories don't form a hierarchy, the two-stage decomposition has nothing to decompose.

## Reproduce

The *only* difference between the two agents was a single section of their prompt - "use your own knowledge" vs. "use Paper Lantern MCP tools to research first." Everything else downstream was the agent's doing.

```bash
uv run python run.py setup prompt_examples
uv run python run.py run prompt_examples baseline
uv run python run.py run prompt_examples with_pl
uv run python run.py compare prompt_examples
diff prompts/baseline.md prompts/with_pl.md
```
