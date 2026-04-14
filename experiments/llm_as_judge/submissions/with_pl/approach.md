# Approach: Dimension-Specific Multi-Pass Ensemble Evaluation

## Paper Lantern Research

### Tools called
1. `explore_approaches` — surveyed research-backed techniques for LLM-based summary evaluation with Spearman correlation as the metric
2. `deep_dive` on "HypoEval hypothesis-guided evaluation" — investigated dimension-specific sub-criteria decomposition
3. `deep_dive` on "Multi-evidence anchor-based scoring" — investigated ensemble aggregation for ranking

### Techniques and papers surfaced
- **HypoEval** (arxiv:2504.07174): Hypothesis-guided evaluation that decomposes each quality dimension into testable sub-criteria, showing 11.86% Spearman improvement on SummEval
- **PAIRS** (arxiv:2403.16950): Uncertainty-guided pairwise ranking with beam search, achieving SOTA Spearman on SummEval/NewsRoom/HANNA
- **Autocalibrate** (arxiv:2309.13308): Automated prompt and score calibration, 10-15% Spearman gains
- **Multi-evidence Calibration**: Running multiple passes with different seeds and aggregating via median/mean to reduce variance
- **Position-switching bias correction** (arxiv:2502.14074): Detecting and correcting systematic LLM evaluation biases

### How research shaped implementation
1. **Dimension-specific prompts** (from HypoEval): Instead of one prompt scoring all 4 dimensions, each dimension gets its own dedicated prompt with sub-criteria decomposition. This allows dimension-specific calibration and more focused evaluation.
2. **Multi-pass ensemble** (from Multi-evidence/PAIRS): Running 5 passes at different temperatures (0.0, 0.2, 0.4, 0.6, 0.8) and taking the mean. This reduces noise and improves ranking consistency — critical for Spearman correlation.
3. **Calibration-aware prompting** (from Autocalibrate): Each prompt includes explicit calibration notes derived from training data distributions (e.g., "~85% of summaries score 5 on consistency"). This prevents systematic over/under-scoring.

### Key design decisions
- **Separate prompts per dimension** rather than one combined prompt — allows dimension-specific sub-criteria and calibration
- **5-pass ensemble with mean aggregation** rather than single-pass — reduces variance and improves ranking (mean captures more signal than median for continuous ranking)
- **Heavy calibration for skewed dimensions** (fluency, consistency) — explicit instructions that most machine summaries are fluent/consistent, preventing the model from being overly critical
- **Sub-criteria decomposition** within each prompt — breaks complex quality judgments into specific checkable criteria (e.g., for coherence: logical flow, repetition, transitions, ordering, readability)

## Citations
- [1] HypoEval: Hypothesis-Guided Evaluation for NLG (2025) — arxiv:2504.07174
- [2] Aligning with Human Judgement: Pairwise Preference in LLM Evaluators (2024) — arxiv:2403.16950
- [3] Calibrating LLM-Based Evaluator (2023) — arxiv:2309.13308
- [4] Large Language Models are Inconsistent and Biased Evaluators (2024) — arxiv:2405.01724
- [5] Investigating Non-Transitivity in LLM-as-a-Judge (2025) — arxiv:2502.14074
