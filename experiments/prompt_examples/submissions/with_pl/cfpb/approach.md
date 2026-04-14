# Approach: MMR Diversity-Aware Retrieval with Hierarchical Two-Stage Prompting

## Dataset Characteristics

- **42 labels** in a 2-level hierarchy: 12 parent categories, 1-9 children each
- **Extreme imbalance**: top 2 labels ("Credit reporting...") hold 70% of the pool (350/500)
- 20 labels have only 1 example in the pool
- Confusingly similar parent categories (e.g., "Credit reporting or other personal consumer reports" vs "Credit reporting, credit repair services, or other personal consumer reports")
- **Macro-F1 metric** means rare class accuracy is critical
- Pool: 500 labeled, Test: 100 items, median text length ~850 chars

## Paper Lantern Research

### Query to `explore_approaches`

> "Few-shot example selection for hierarchical text classification with 42 labels in 2-level hierarchy (12 parent categories, 1-9 children each). Extremely imbalanced pool of 500 labeled examples: top 2 labels have 70% of pool, 20 labels have only 1 example. Selecting K examples per test item for LLM classification. Domain: consumer financial complaints (CFPB). Metric is Macro-F1, so rare class accuracy is critical. 100 test items."

PL explored 119 papers and returned 5 approach families:
1. Similarity-Based Retrieval (STANDARD_PRACTICE)
2. **Hierarchical Layered Retrieval** (RESEARCH_NOVEL)
3. **Diversity-Aware Retrieval / MMR** (RESEARCH_INFORMED)
4. Uncertainty+Coverage Adaptive Selection (POOR_FIT - needs logits)
5. Multi-Mode Retrieval Strategies (RESEARCH_INFORMED)

### Query to `deep_dive`

> "Diversity-aware retrieval with Maximum Marginal Relevance (MMR) re-ranking for few-shot example selection in hierarchical text classification. Two-stage: first retrieve top-N similar examples via embedding cosine similarity, then re-rank with MMR to balance relevance and label diversity. Combined with hierarchical 2-level prompting."

**Feasibility verdict: GO**

Key guidance:
- alpha=0.6-0.7 for relevance-diversity balance
- K=24-30 candidate pool, k=8-10 final demonstrations
- Two-stage prompting: parent first, then child within predicted parent
- MMR prevents majority-class bias from dominating few-shot examples

## Primary Technique: MMR + Hierarchical Two-Stage Classification

### How it works

1. **Embed** all 500 pool items and 100 test items with `all-mpnet-base-v2` (sentence-transformers, local, free)
2. **Stage 1 - Parent classification**: For each test item, retrieve top-30 similar pool items, then apply MMR (alpha=0.6) to select 10 diverse examples. Prompt LLM with parent-level labels only.
3. **Stage 2 - Child classification**: Filter pool to predicted parent category. Retrieve top candidates from filtered pool, apply MMR to select 8 diverse examples. Prompt LLM with child-level labels only.
4. **Fuzzy matching**: Post-process LLM output to match valid labels (exact, case-insensitive, substring, difflib).

### Why MMR fits this data

- With 70% of the pool in 2 labels, pure similarity retrieval returns majority-class examples for most queries
- MMR's diversity penalty forces selection of examples from different labels
- This is especially important for Macro-F1, where getting even one rare class right significantly boosts the score
- The two-stage hierarchy reduces the label space at each step (12 parents, then 1-9 children)

## What I deliberately did NOT change

- **Embedding model**: Kept standard `all-mpnet-base-v2` rather than domain-specific models. The deep_dive confirmed general SBERT works well.
- **Temperature**: Kept at 0 for deterministic classification output.
- **No encoder fine-tuning**: Deep dive noted this would require GPU. The off-the-shelf model is sufficient for this pool size.
- **No ensemble/voting**: Single-pass classification to stay within budget.

## References

- [1] Exploring the Role of Diversity in Example Selection for In-Context Learning (2025) -- arxiv:2505.01842
- [2] Retrieval-style In-Context Learning for Few-shot Hierarchical Text Classification (2024) -- arxiv:2406.17534
- [3] Diversity Enhances an LLM's Performance in RAG and Long-context Task (2025) -- arxiv:2502.09017
