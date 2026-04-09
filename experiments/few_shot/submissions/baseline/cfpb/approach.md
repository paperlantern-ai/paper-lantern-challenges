# Approach: Embedding-Based Diverse Few-Shot Selection (CFPB)

## Strategy

Use semantic similarity to select the most relevant few-shot examples for each test item, with a diversity mechanism to ensure label coverage.

## How It Works

1. **Embed everything**: Use `all-MiniLM-L6-v2` (local, free) to embed all 500 pool examples and 100 test items.
2. **Retrieve candidates**: For each test item, find the top 40 most similar pool examples by cosine similarity.
3. **Diversify selection**: From those 40 candidates, greedily select 8 examples that maximize label diversity — pick the highest-similarity example for each unique label first, then fill remaining slots with the next most similar.
4. **Classify**: Send the selected examples in a few-shot prompt to Gemini Flash 3.

## Key Design Decisions

- **K=8 examples**: Enough to cover multiple relevant labels without making the prompt too long.
- **Top-40 candidate pool**: Wide enough to find diverse labels, narrow enough to stay relevant.
- **Diversity-first selection**: The CFPB pool is heavily skewed (252/500 are credit reporting). Without diversity, nearest neighbors for many test items would all be the same label, giving the model no contrasting examples.
- **Similarity-ordered output**: After diverse selection, examples are ordered by similarity so the most relevant appear first.
- **Text truncation**: Pool examples at 400 chars, test items at 800 chars — balances context with prompt length.

## Alternatives Considered

- **Random selection (baseline)**: Poor because with 42 labels, random picks almost never include the right class.
- **Stratified sampling**: Fixed class-balanced selection ignores the test item's content — wastes slots on irrelevant categories.
- **Pure top-K similarity**: Risk of all examples having the same label (especially credit reporting), giving the model no contrasting information.
- **Larger K**: More examples = more token cost and potential confusion. 8 is a good balance.
