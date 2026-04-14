# LLM as judge - Avg Spearman 0.623 → 0.633 (+2%)

A pattern for calibrating LLM evaluators against human judgments, demonstrated on summary quality scoring. The same shape applies to any task where an LLM must produce ratings that rank-correlate with expert annotations across multiple quality dimensions.

## What makes this hard

LLM-as-judge tasks have two properties that limit correlation with human raters:

- **Skewed dimensions mask signal.** Some quality axes have almost no variance in ground truth (85%+ of summaries score 5 on consistency and fluency). A model that is even slightly over-critical on these dimensions tanks Spearman correlation because there are so few pairs to distinguish.
- **Four dimensions, one prompt.** Scoring coherence, consistency, fluency, and relevance in a single pass forces the model to context-switch between different evaluation criteria, each with different calibration needs.

The instance here: score 100 news summaries on four quality dimensions (1-5 scale), matching expert human ratings from [SummEval](https://arxiv.org/abs/2007.12626). The metric is average Spearman rank correlation across all four dimensions. The baseline scored **0.623** - already well-calibrated, with rubrics explicitly tuned to the skewed score distributions.

**Paper Lantern** surfaced [HypoEval](https://arxiv.org/abs/2504.07174) (2025), which reported 11.86% Spearman improvement on this exact dataset using hypothesis-guided dimension decomposition. It also surfaced [PAIRS](https://arxiv.org/abs/2403.16950) for uncertainty-aware aggregation and [Autocalibrate](https://arxiv.org/abs/2309.13308) for automated score calibration. The PL agent adopted HypoEval's sub-criteria decomposition and multi-evidence averaging, moving Spearman from 0.623 to **0.633**.

## Baseline: one prompt, four scores

```python
JUDGE_PROMPT = """You are an expert summary evaluator. Score the following
summary on four quality dimensions.
...
## Calibration Guidelines
- Consistency scores are typically HIGH (4-5) for most machine summaries.
  ~85% of summaries are fully consistent (score 5). Reserve scores below
  4 for clear factual errors only.
- Fluency scores are typically HIGH (4-5). ~80% of summaries are fluent
  (score 5). Reserve scores below 4 for clear grammar/readability problems.
...
SCORES: coherence=X, consistency=X, fluency=X, relevance=X"""

response = client.generate(prompt, temperature=0)
scores = parse_scores(response)
```

One call per summary, all four dimensions scored together. The calibration guidelines are already doing real work: they encode the known skew (85% consistency at 5, 80% fluency at 5) directly into the prompt, preventing the model from distributing scores evenly across the range. This is not a naive baseline - it is doing the right thing. The limitation is that a single prompt must balance four evaluation criteria with different distributions, and a single generation gives no variance estimate. ([baseline/judge.py](submissions/baseline/judge.py))

## Dimension decomposition and multi-pass averaging

The core insight from HypoEval: when quality dimensions have different distributions and failure modes, evaluate each one independently with sub-criteria specific to that dimension.

- **Scattered criteria → separate prompts.** HypoEval ([2504.07174](https://arxiv.org/abs/2504.07174)) decomposes each dimension into testable sub-criteria. For coherence: logical flow, repetition, transitions, ordering, readability. For consistency: a claim-by-claim verification against the source. Each prompt carries its own calibration note tuned to that dimension's distribution.
- **Single-sample noise → multi-pass ensemble.** Drawing from multi-evidence calibration techniques (PAIRS, [2403.16950](https://arxiv.org/abs/2403.16950)), the PL agent runs 5 passes at temperatures [0.0, 0.2, 0.4, 0.6, 0.8] and averages. For Spearman correlation, what matters is relative ranking, and averaging reduces the noise that causes rank inversions between adjacent samples.
- **Distribution-aware calibration** (Autocalibrate, [2309.13308](https://arxiv.org/abs/2309.13308)): each dimension-specific prompt includes explicit calibration anchored to training data distributions - "About 85% of machine summaries are fully consistent with the source (score 5). Only lower the score when you find SPECIFIC, CONCRETE factual errors."

## The pipeline

```
summary + source
  ↓
4 dimension-specific prompts    (sub-criteria decomposition)
  ↓
5 passes per dimension          (temperatures 0.0 to 0.8)
  ↓
mean aggregation per dimension  (reduces rank-inversion noise)
  ↓
final scores
```

20 LLM calls per summary instead of 1. ([with_pl/judge.py](submissions/with_pl/judge.py))

## What to steal

1. **Encode distribution priors directly into evaluation prompts.** If 85% of your data scores 5 on a dimension, say so in the prompt. Without this, the model distributes scores more evenly than humans do, destroying Spearman correlation on low-variance dimensions.
2. **Separate dimensions with different distributions into separate prompts.** A single prompt averaging over coherence (wide range, mean ~3.3) and fluency (narrow range, ~90% at 5) will under-calibrate at least one. Dedicated prompts let each carry its own calibration.
3. **Average multiple passes to improve ranking, not absolute scores.** Spearman correlation is invariant to monotonic transformations - what matters is getting the order right. Multiple passes at varied temperatures produce different orderings; the mean is a better ranker than any single sample.
4. **When the baseline is already well-calibrated, expect diminishing returns.** The gap between a good single-pass evaluator and a 20-call ensemble is real but small. Know your ceiling before investing in complexity.

## Results and honest cost

| | Baseline | With PL | Δ |
|---|---|---|---|
| Avg Spearman | 0.623 | **0.633** | +2% |
| API calls | 201 | 4,000 | 20x |
| Tokens | 354K | 3.8M | 11x |

The baseline was already structurally sound. Its calibration guidelines correctly identified the skewed distributions and encoded them into the prompt. The PL approach adds robustness through decomposition and averaging, but the single-pass evaluator was already close to the ceiling for this model on this dataset. The +2% costs 20x the API calls. For benchmarking or high-stakes evaluation where small ranking improvements matter, that tradeoff can be worth it. For most uses, the well-calibrated single-pass approach is the better point on the cost/accuracy curve.

## Where this wouldn't help

- **Binary or categorical judgments** - Spearman correlation is a ranking metric. If your evaluation is pass/fail, multi-pass averaging and dimension decomposition add cost without improving the binary decision.
- **Dimensions with high variance** - The baseline already handles wide-distribution dimensions (like coherence) reasonably well. The gain concentrates on low-variance dimensions where over-scoring a few samples causes large rank disruptions.
- **Different model, different ceiling** - A stronger base model might already capture sub-criteria implicitly in a single pass, making decomposition redundant.

## Reproduce

The *only* difference between the two agents was a single section of their prompt - "use your own knowledge" vs. "use Paper Lantern MCP tools to research first." Everything else downstream was the agent's doing.

```bash
uv run python run.py setup llm_as_judge
uv run python run.py run llm_as_judge baseline
uv run python run.py run llm_as_judge with_pl
uv run python run.py compare llm_as_judge
diff prompts/baseline.md prompts/with_pl.md
```
