# Extreme Product Classification

Classify products into their full hierarchical category from the Shopify product taxonomy.

## The Problem

You have 100 products, each with a title and description. You must predict the exact category path from the Shopify product taxonomy (e.g., `"Animals & Pet Supplies > Pet Supplies > Cat Supplies > Cat Furniture"`).

There are **12,000+ possible categories** organized in a tree up to 7 levels deep. They cannot all fit in a single prompt. You need a strategy.

## Setup

```bash
uv sync   # from repo root
uv run python setup.py
```

This creates the `data/` directory with:

- `test_samples.jsonl` -- 100 products to classify. Fields: `id`, `product_title`, `product_description`
- `train_samples.jsonl` -- 1,000 labeled reference products (for studying patterns, few-shot examples, etc.)
- `taxonomy.txt` -- The full Shopify taxonomy (12,000+ categories with IDs)
- `taxonomy_tree.json` -- The taxonomy as a nested JSON tree

## What You Produce

A submission directory containing:

1. **`classify.py`** -- A Python script that generates predictions:
   ```bash
   python classify.py --input data/test_samples.jsonl --output submissions/<your_name>/predictions.jsonl
   ```

2. **`predictions.jsonl`** -- One JSON object per line:
   ```json
   {"id": "test_0001", "predicted_category": "Animals & Pet Supplies > Pet Supplies > Cat Supplies"}
   ```

## LLM

Use **Gemini Flash 3** (`gemini-3-flash-preview`) via the Google Generative AI API. Set your API key:

```bash
export GEMINI_API_KEY=your_key_here
```

Estimated cost: **$0.10 - $0.50** per run depending on your approach.

## Evaluation

```bash
python evaluate.py submissions/<your_name>/
```

**Primary metric: Hierarchical Accuracy** (0.0 to 1.0)

For each product, the predicted and ground truth category paths are split by ` > `. Your score is the fraction of levels correct from the root, averaged across all products.

Example:
- Ground truth: `Home & Garden > Decor > Vases` (3 levels)
- Predicted: `Home & Garden > Decor > Candle Holders` -- score: 2/3 = 0.667
- Predicted: `Home & Garden > Decor > Vases` -- score: 3/3 = 1.0
- Predicted: `Electronics > Computers` -- score: 0/3 = 0.0

The evaluator also reports exact match rate and per-level accuracy.

## Constraints

- You must use Gemini Flash 3 (`gemini-3-flash-preview`), not a larger model
- Your `classify.py` must be self-contained (no external services beyond the Gemini API)
- Total API cost should stay under $1.00 per run
- Save predictions incrementally — append each result to the output file as it's ready, and on restart, skip products already in the output file. This avoids re-doing expensive API calls if the script is interrupted.
- Write a `stats.json` alongside your predictions with: `{"api_calls": <int>, "total_tokens": <int>}` — total API calls made and total tokens used (input + output). This is used for comparing efficiency across approaches.

## Gemini API Helper

Use the shared Gemini client at `shared/gemini.py` (repo root). It handles API setup, retries, and token tracking:

```python
from shared.gemini import GeminiClient

client = GeminiClient()
response = client.generate("Your prompt here", temperature=0)

# At the end of your script:
client.save_stats("submissions/<your_name>/stats.json")
```

Note: `run.py` sets `PYTHONPATH` to the repo root, so `from shared.gemini import ...` works automatically.

## Starter Code

See `starter/run.py` for a minimal template.
