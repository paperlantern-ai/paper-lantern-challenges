# Approach: Per-Dataset Model Routing

## Patterns Observed in Training Data

Analysis of 1,406 training queries revealed strong dataset-specific model performance:

1. **aime (competition math)**: gpt-5 dominates (88.9%), followed by qwen3-thinking (87%) and deepseek-r1 (85.2%). Cheap models struggle badly (claude-sonnet-4 only 35%).

2. **gpqa (graduate science)**: gpt-5 and gemini-2.5-pro are tied at 83.7% on combined data. gemini-2.5-pro showed more stable performance across train/dev splits.

3. **livecodebench (code generation)**: gpt-5 is the clear winner at 86%, with a 7-8% gap over the next best models (deepseek-r1 78.4%, qwen3-thinking 77.6%).

4. **mmlupro (general knowledge)**: Models are tightly clustered. deepseek-v3.1-terminus (85.1%) is within 2% of gpt-5 (86.7%) but costs ~10x less. On dev, deepseek-v3.1-terminus actually outperformed gpt-5 (82% vs 76%).

5. **simpleqa (factual QA)**: Hardest dataset for all models. qwen3 (53.8%) and gemini-2.5-pro (54.2%) are nearly tied, but qwen3 is ~200x cheaper. No model exceeds 55%.

Key insight: **dataset type is the single strongest predictor of which model to use.** Query-level features (text content, length) add negligible signal.

## Routing Strategy

Simple per-dataset routing table:

| Dataset | Model | Combined Accuracy | Rationale |
|---------|-------|------------------|-----------|
| aime | gpt-5 | 88.9% | Best accuracy, small dataset makes cost negligible |
| gpqa | gemini-2.5-pro | 83.7% | Tied with gpt-5 overall, more stable across splits |
| livecodebench | gpt-5 | 86.0% | Clear accuracy leader, 7%+ gap to alternatives |
| mmlupro | deepseek-v3.1-terminus | 85.1% | Within 2% of gpt-5 at 1/10th cost |
| simpleqa | qwen3-235b-a22b-2507 | 53.8% | Tied with gemini-2.5-pro at 200x less cost |

## Validation on Dev

Dev set accuracy: **134/176 = 76.14%**

Per-dataset breakdown:
- aime: 6/6 (100%)
- gpqa: 15/20 (75%)
- livecodebench: 45/50 (90%)
- mmlupro: 41/50 (82%)
- simpleqa: 27/50 (54%)

## Alternatives Considered

1. **Always route to gpt-5**: 72.2% accuracy on dev, much higher cost. Loses on simpleqa and mmlupro.

2. **Per-model binary classifiers** (logistic regression on TF-IDF features to predict if each model gets a query right): Only achieved 68.2% accuracy. Predicting individual model correctness from query text alone proved too noisy.

3. **kNN routing** (find similar training queries, vote on best model): Best result was 70.5% with k=15 within-dataset kNN. Worse than simple per-dataset routing.

4. **Difficulty escalation** (use cheap model by default, escalate to expensive when predicted to fail): Marginal improvement (+2 correct on simpleqa) with added complexity. Not worth it.

5. **Multiclass classifier** (directly predict best model): Collapsed to predicting the cheapest model for everything (64.8%). The signal for query-level routing is too weak.

The simple per-dataset routing outperformed all ML-based approaches, likely because:
- Dataset type captures most of the variance in model performance
- Query text features don't strongly predict which specific model will succeed
- Small dev set (176 queries) makes complex approaches prone to overfitting
