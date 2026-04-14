# LLM routing - Accuracy 0.744 → 0.761 (+2%)

A pattern for robust model selection under distribution shift, demonstrated on cost-aware LLM routing. The same shape applies to any task where you pick the best configuration from training data and need it to hold on unseen inputs.

## The overfitting trap in model selection

Routing queries to the cheapest-correct LLM sounds like a classification problem. It has a subtler failure mode:

- **High model complementarity.** 13 LLMs with 50-100x cost spread. The cheapest model gets 54% on factual QA; the most expensive gets 35% on competition math. No single model dominates.
- **Small validation sets.** Per-dataset dev splits have 6-50 examples. Differences of 1-2 correct answers flip which model looks best.
- **Distribution shift between splits.** The model that wins on dev may not win on test - not because the data is adversarial, but because small-sample rankings are noisy.

The instance: route 176 test queries across 5 domains (math, science, code, general knowledge, factual QA) to 13 LLMs using 1,406 training examples from [LLMRouterBench](https://github.com/ynulihao/LLMRouterBench). Both agents converged on the same core insight - per-dataset routing tables beat query-level approaches. The baseline scored **0.761 on dev** but **0.744 on test**. The numbers flipped exactly.

**Paper Lantern** surfaced [CARGO](https://arxiv.org/abs/2509.14899) (Confidence-Aware Routing of LLMs, 2025), which uses Random Forest classifiers on embeddings to route queries - achieving 76.4% on similar benchmarks. The PL agent explored CARGO's methodology, then extracted the more transferable idea: **validate routing decisions with cross-validation instead of a held-out dev set**. Running 100 random 80/20 splits on training data produced a routing table that generalized to test - 0.761, matching the baseline's dev score while the baseline dropped to 0.744.

## Baseline: dev-optimized routing table

```python
# Routing table learned from training + dev accuracy
ROUTING_TABLE = {
    "aime":          "gpt-5",                    # best on competition math
    "gpqa":          "gemini-2.5-pro",           # best on graduate science
    "livecodebench": "gpt-5",                    # best on code generation
    "mmlupro":       "deepseek-v3.1-terminus",   # 85% acc at 1/10th cost of gpt-5
    "simpleqa":      "qwen3-235b-a22b-2507",     # 54% acc, 200x cheaper than alternatives
}
```

Five lines, no ML. The baseline agent analyzed all 1,406 training queries and 176 dev queries, then picked the model with the best combined accuracy per dataset - choosing cheaper models (deepseek-v3.1-terminus, qwen3) where they matched expensive ones. This scored 0.761 on dev. ([baseline/solve.py](submissions/baseline/solve.py))

The structural limitation: model selection was validated on the same dev set used to make the decisions. With only 50 examples per domain, a 2-correct-answer swing changes which model wins. The baseline's mmlupro choice (deepseek-v3.1-terminus over gpt-5) and simpleqa choice (qwen3 over gemini-2.5-pro) were both calls that happened to favor dev but not test.

## Cross-validation as insurance against small-sample noise

Both agents found the same architecture - a per-dataset routing table. The difference was how they validated it.

The PL agent, after exploring CARGO and four other approach families (118 papers surveyed via Paper Lantern), tried embedding-based classifiers, kNN routing, and difficulty escalation. None beat the simple table. But the research process surfaced a methodological insight: when your validation set is small, **the model selection procedure matters more than the model**.

Instead of optimizing on 176 dev examples, the PL agent ran 100 random 80/20 splits on the 1,406 training examples and picked the model that won most often per dataset:

| Dataset | Baseline choice | PL choice | Chosen in N/100 splits |
|---------|----------------|-----------|----------------------|
| aime | gpt-5 | gpt-5 | 81/100 |
| gpqa | gemini-2.5-pro | gemini-2.5-pro | 60/100 |
| livecodebench | gpt-5 | gpt-5 | 100/100 |
| mmlupro | deepseek-v3.1-terminus | **gpt-5** | 92/100 |
| simpleqa | qwen3-235b-a22b-2507 | **gemini-2.5-pro** | 66/100 |

The tables differ on two datasets. In both cases, the baseline picked the cheaper model that won on dev; the PL agent picked the model that won across 100 resampled splits. The PL agent also added kNN tiebreaking (k=7, cosine similarity on all-MiniLM-L6-v2 embeddings) for ~9% of queries where a secondary model showed a clear margin among neighbors. ([with_pl/route.py](submissions/with_pl/route.py))

The result tells the story:

| | Dev accuracy | Test accuracy |
|---|---|---|
| Baseline (dev-optimized) | **0.761** | 0.744 |
| PL (cross-validated) | 0.744 | **0.761** |

Exact mirror. The baseline overfit to dev; the PL agent's cross-validation produced a table that generalized.

## What to steal

1. **When your validation set is small, cross-validate your model selection.** If changing 2 examples flips the winner, your ranking is noise. Running 100 random splits on training data is cheap and tells you which choice is robust.

2. **Dataset-level routing beats query-level routing for LLMs.** Both agents tried classifiers, kNN, and embedding-based approaches. None outperformed a five-line lookup table. The domain (math, code, QA) captures most of the variance in which model succeeds.

3. **Optimize the selection procedure, not just the selection.** The PL agent's final table differed on only 2 of 5 entries. The gain came from *how* it was chosen, not from a fundamentally different architecture. Methodology upgrades can matter more than algorithmic ones.

4. **Cheaper is not always the right tiebreaker.** The baseline picked cheaper models in close calls (deepseek-v3.1-terminus over gpt-5 for mmlupro). Cross-validation showed gpt-5 won 92/100 splits - the cost savings weren't worth the accuracy risk.

## Results and honest cost

| | Baseline | With PL | Delta |
|---|---|---|---|
| Accuracy (test) | 0.744 | **0.761** | +2% |
| Accuracy (dev) | **0.761** | 0.744 | -2% |

Both agents produced static routing tables with no LLM calls at inference time - cost is determined by which models are routed to, not by the router itself. The PL submission routes more queries to expensive models (gpt-5 for mmlupro, gemini-2.5-pro for simpleqa), trading higher per-query cost for the accuracy gain.

The +2% is small. The baseline was already structurally sound - both agents independently discovered that per-dataset tables dominate query-level approaches. The gain is entirely from more robust validation, which prevented overfitting to a 176-example dev set.

## Where this wouldn't help

Large validation sets (1000+ examples) - dev-set optimization is fine when rankings are stable. Single-domain routing - no dataset signal to exploit, query-level features matter more. Real-time routing with confidence scores - cascading approaches (try cheap model first, escalate on low confidence) can outperform static tables when you have live inference.

## Reproduce

The *only* difference between the two agents was a single section of their prompt - "use your own knowledge" vs. "use Paper Lantern MCP tools to research first." Everything else downstream was the agent's doing.

```bash
uv run python run.py setup llm_routing
uv run python run.py run llm_routing baseline
uv run python run.py run llm_routing with_pl
uv run python run.py compare llm_routing
diff prompts/baseline.md prompts/with_pl.md
```
