# Approach: Two-Stage Hierarchical Classification

## Strategy

I use a two-stage hierarchical classification approach to handle the 12,000+ category taxonomy:

**Stage 1 — Top-level classification**: Batch all products and classify each into one of 26 top-level categories. This is a tractable task with only 26 options, so the model can handle it reliably in large batches.

**Stage 2 — Specific subcategory classification**: Group products by their top-level category, then for each group, send the full subtree of valid categories and ask the model to pick the most specific (deepest) match. Batch sizes are dynamically adjusted based on subtree size to stay within context limits.

## Why This Strategy

The core challenge is that 12,000+ categories cannot fit in a single prompt alongside product descriptions. A hierarchical approach naturally mirrors the taxonomy structure and breaks the problem into manageable pieces:

1. Stage 1 (26 options) is highly accurate — misclassifying at the top level is rare since top categories are semantically distinct
2. Stage 2 benefits from seeing ALL valid subcategories within a branch, so the model can make fine-grained distinctions

## Key Design Decisions

- **Two stages rather than more**: Walking the tree level-by-level (3-5 stages) would multiply API calls and latency. Two stages balances accuracy vs. cost/speed.
- **Dynamic batch sizing**: Smaller batches for large subtrees (e.g., Home & Garden with 2,286 categories) to avoid overwhelming the model. Larger batches for small subtrees to reduce API calls.
- **Few-shot examples from training data**: Diverse examples (different subcategories) for each top-level category help the model understand the taxonomy style and depth expected.
- **Validation with fallback**: Every prediction is validated against the actual taxonomy. Invalid predictions fall back to the longest valid prefix, ensuring we always output a real category (and still get partial hierarchical credit).
- **Description truncation**: Product descriptions are truncated (200 chars in Stage 1, 600 in Stage 2) to leave room for the taxonomy in the prompt.

## Alternatives Considered

1. **Single-stage with full taxonomy**: The full taxonomy (~240K tokens) could technically fit in Gemini Flash's context window, but accuracy would suffer with 12K options to choose from.
2. **Level-by-level tree walk**: More API calls (500 products × 4-5 levels = 2000-2500 calls) but potentially more accurate at each step. Rejected due to cost/latency and error compounding risk.
3. **Embedding-based retrieval + reranking**: Pre-filter taxonomy candidates using text similarity, then have the LLM pick from a short list. More complex to implement and requires an embedding model.
4. **Training data nearest-neighbor**: Find similar products in training data and use their categories. Effective but limited to patterns seen in training data.
