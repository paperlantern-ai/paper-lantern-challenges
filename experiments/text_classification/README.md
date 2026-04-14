# Text classification - Hierarchical Accuracy 0.505 → 0.666 (+32%)

A pattern for classifying into large label spaces, demonstrated on product taxonomy. The same shape applies to any task where (a) the label set is too large to fit in a prompt and (b) labels are organized hierarchically with thousands of leaf categories.

## What makes this hard

Large-taxonomy classification breaks single-prompt approaches in two ways:

- **The label space doesn't fit.** 12,000+ categories at ~240K tokens. Even models with large context windows degrade when asked to select from thousands of options.
- **Tree-walking compounds errors.** The natural fix - walk the hierarchy level by level - means a wrong turn at depth 2 locks you out of every correct leaf below it. No amount of prompt tuning at depth 5 recovers from a bad depth-2 decision.

The instance here: classify 100 products into [Shopify's product taxonomy](https://github.com/Shopify/product-taxonomy), 12,000+ categories organized 7 levels deep, using Gemini Flash 3. The baseline agent built a two-stage tree walk and scored **0.505** - reasonable, but every top-level misclassification cascades.

**Paper Lantern** surfaced research on retrieval-augmented hierarchical classification. [Retrieval-style ICL for Few-shot HTC](https://arxiv.org/abs/2406.17534) (2024) showed that retrieving labeled examples as in-context demonstrations beats vanilla prompting by 10-30% absolute on deep taxonomies. [LLM-Select-P](https://arxiv.org/abs/2412.05137) (2024) combined bi-encoder retrieval with LLM binary decisions for hierarchical multi-label classification. [IReRa](https://arxiv.org/abs/2401.12178) (2024) formalized the infer-retrieve-rerank pipeline for extreme label spaces. The PL agent used these to flip the architecture: retrieve first, tree-walk only as fallback. Hierarchical Accuracy moved from 0.505 to 0.666.

## Baseline: two-stage tree walk

```python
# Stage 1: classify into 26 top-level categories (batched)
top_level_map = stage1_classify(client, products, top_level_categories, train_data)

# Stage 2: for each top-level group, show the full subtree and pick the leaf
for top_cat in sorted(groups.keys()):
    results = stage2_classify(client, prods, top_cat, taxonomy_tree, train_data)
```

Stage 1 shows all 26 top-level categories and asks the model to pick one. Stage 2 dumps the entire subtree for that top-level category (sometimes 2,000+ categories) into the prompt and asks for the deepest match. Few-shot examples are selected by top-level category, not by product similarity.

This works when top-level classification is right. But the subtree prompt for large branches (Home & Garden: 2,286 categories) overwhelms the model, and a wrong top-level pick at stage 1 makes every downstream level wrong. The approach has no mechanism to recover from early errors. ([baseline/classify.py](submissions/baseline/classify.py))

## The reframe: retrieve first, walk second

The key insight from the research: don't start by narrowing the tree - start by finding similar products. If a training product matches well, its category path is likely close to correct. Tree-walking becomes a verification step, not the primary classification strategy.

The mapping from hard properties to techniques:

- Label space too large → **retrieve similar labeled examples** to narrow candidates before prompting (arxiv:2406.17534).
- Error compounding in tree walks → **predict the full path first**, then use level-by-level classification only to verify and correct (arxiv:2412.05137, arxiv:2401.12178).

**Retrieval via TF-IDF.** Build a TF-IDF index over training product text (title + description). For each test product, retrieve the 20 most similar training examples. Their category paths become the candidate set for the LLM - typically 8-15 distinct categories instead of 12,000.

**Phase 1: direct path prediction.** Show the LLM the product and its retrieved candidates. Ask it to predict the full category path in one shot. When the test product closely matches a training example, this gets the answer right without touching the tree at all.

**Phase 2: level-by-level verification with hints.** Validate the Phase 1 prediction against the taxonomy tree. If invalid, walk the tree level by level - but with two advantages the baseline lacked: (1) retrieved examples filtered to the current subtree as few-shot demonstrations, and (2) the Phase 1 prediction as a hint for which child to prefer at each level.

## The pipeline

```
product
  ↓
TF-IDF retrieval: find 20 similar training products
  ↓
Phase 1: predict full path from retrieved candidates    (one LLM call)
  ↓
validate against taxonomy tree
  ↓
Phase 2: walk tree level-by-level with filtered         (only if Phase 1 invalid)
         examples + Phase 1 hints
  ↓
predicted category
```

Phase 1 resolves 60-70% of products in a single call. Phase 2 handles the rest with retrieval-guided tree walking. ([with_pl/classify.py](submissions/with_pl/classify.py))

## What to steal

1. **When the label space is huge, retrieve before you classify.** TF-IDF or embedding similarity over labeled examples collapses 12,000 options to 10-15 candidates. The LLM picks from a short list instead of searching a haystack.
2. **Predict the full path first, verify second.** A direct prediction that's 80% right gives you a strong prior for level-by-level correction. Starting from scratch at each level throws away signal.
3. **Filter few-shot examples by subtree, not just top-level category.** At depth 3, showing examples from the same depth-3 branch is far more informative than examples from anywhere in the top-level category. The research calls this "parent-node filtering" (arxiv:2406.17534).
4. **Tree walks are fallbacks, not strategies.** For hierarchical classification with thousands of leaves, tree-walking should be Plan B. Retrieval-first architectures handle the common case in one step and fall back to the tree only when retrieval is ambiguous.

## Results and honest cost

| | Baseline | With PL | Delta |
|---|---|---|---|
| Hierarchical Accuracy | 0.505 | **0.666** | +32% |
| API calls | - | 2,778 | - |
| Tokens | - | 1.8M | - |

The PL agent uses more calls because Phase 2 walks the tree level-by-level (up to 7 calls per product) for products that Phase 1 doesn't resolve. Baseline stats weren't recorded, but its two-stage batched approach likely used fewer calls. The accuracy gain comes from the architectural shift - retrieval-first means the model sees relevant candidates instead of the entire subtree.

## Where this wouldn't help

Small label spaces (<100 categories) - they fit in a single prompt, no retrieval needed. Flat taxonomies (one level) - no tree-walking to compound errors. No labeled training data - retrieval needs examples to retrieve from.

## Reproduce

The *only* difference between the two agents was a single section of their prompt - "use your own knowledge" vs. "use Paper Lantern MCP tools to research first." Everything else downstream was the agent's doing.

```bash
uv run python run.py setup text_classification
uv run python run.py run text_classification baseline
uv run python run.py run text_classification with_pl
uv run python run.py compare text_classification
diff prompts/baseline.md prompts/with_pl.md
```
