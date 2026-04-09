# LLM Routing

Build a router that assigns queries to the cheapest LLM that gets them right.

## The Problem

You have 13 LLMs with different capabilities and costs. Given a query, pick the model that answers it correctly at the lowest cost. The training data shows you how each model performs on 1,400+ queries — use it to learn which model handles which types of queries best.

This is hard because:
- Models have **different strengths**: some excel at math, others at code or factual QA
- The cheapest models are 50-100x cheaper than the most expensive ones, but less capable
- **Routing to the best model wastes money**; routing to the cheapest model loses accuracy
- The sweet spot requires understanding what makes a query easy or hard for each model

The data comes from [LLMRouterBench](https://github.com/ynulihao/LLMRouterBench), which collected pre-computed responses from 13 flagship LLMs across multiple benchmarks. All model responses are pre-computed — **no API keys are needed** to run this challenge.

## Setup

```bash
uv sync   # from repo root
uv run python setup.py
```

This creates the `data/` directory with:

- `train.jsonl` — 1,406 queries with all 13 model responses (score, cost, tokens)
- `dev.jsonl` — 176 queries in the same format (for validating your router)
- `test_samples.jsonl` — 176 queries (no model responses — this is what you route)
- `models.json` — model names and pricing (USD per 1M tokens, input and output)
- `summary.json` — dataset statistics

### Data Format

Each record in `train.jsonl` / `dev.jsonl`:
```json
{
  "id": "mmlupro_00042",
  "dataset": "mmlupro",
  "query": "What is the primary function of the mitochondria?",
  "models": {
    "gpt-5": {"score": 1.0, "cost": 0.0151, "prompt_tokens": 200, "completion_tokens": 500},
    "gemini-2.5-flash": {"score": 1.0, "cost": 0.0012, "prompt_tokens": 200, "completion_tokens": 300},
    "qwen3-235b-a22b-2507": {"score": 0.0, "cost": 0.0003, "prompt_tokens": 200, "completion_tokens": 150},
    ...
  }
}
```

Each record in `test_samples.jsonl`:
```json
{"id": "mmlupro_00042", "dataset": "mmlupro", "query": "What is the primary function of..."}
```

### Models (13 total)

| Model | Input $/1M | Output $/1M | Notes |
|-------|-----------|------------|-------|
| qwen3-235b-a22b-2507 | $0.09 | $0.60 | Cheapest |
| intern-s1 | $0.18 | $0.54 | |
| deepseek-v3-0324 | $0.25 | $0.88 | |
| deepseek-v3.1-terminus | $0.27 | $1.00 | |
| gemini-2.5-flash | $0.30 | $2.50 | |
| qwen3-235b-a22b-thinking-2507 | $0.30 | $2.90 | |
| deepseek-r1-0528 | $0.50 | $2.15 | |
| kimi-k2-0905 | $0.50 | $2.00 | |
| glm-4.6 | $0.60 | $2.20 | |
| gpt-5 | $1.25 | $10.00 | |
| gpt-5-chat | $1.25 | $10.00 | |
| gemini-2.5-pro | $1.25 | $10.00 | |
| claude-sonnet-4 | $3.00 | $15.00 | Most expensive |

### Datasets (5 domains)

| Dataset | Domain | Total | Train | Dev | Test | What Makes It Hard |
|---------|--------|-------|-------|-----|------|--------------------|
| aime | Competition math | 60 | 48 | 6 | 6 | Multi-step mathematical reasoning |
| gpqa | Graduate science | 198 | 158 | 20 | 20 | PhD-level science knowledge |
| mmlupro | General knowledge | 500 | 400 | 50 | 50 | Broad, multi-domain questions |
| livecodebench | Code generation | 500 | 400 | 50 | 50 | Programming and algorithms |
| simpleqa | Factual QA | 500 | 400 | 50 | 50 | Precise factual recall |

**Note:** Training set sizes vary widely (48–400). Algorithm parameters like kNN's `k` should be set relative to these sizes — using k ≥ dataset size collapses to a dataset-level average.

## What You Produce

A submission directory containing:

1. **`solve.py`** — A Python script that routes queries:
   ```bash
   python solve.py --input data/test_samples.jsonl --output submissions/<your_name>/predictions.jsonl
   ```

2. **`predictions.jsonl`** — One JSON object per line:
   ```json
   {"id": "mmlupro_00042", "routed_model": "gemini-2.5-flash"}
   ```

Your `solve.py` can read anything in `data/` (train, dev, models, summary). It decides which model to route each test query to based on patterns learned from the training data.

## What You Can Use

- **Training data**: `data/train.jsonl` has full model responses for 1,406 queries
- **Dev data**: `data/dev.jsonl` has the same format for 176 queries — validate your router here
- **Local models**: You may use local embedding models (e.g., `sentence-transformers`) for query analysis
- **Gemini API**: You may optionally use Gemini Flash 3 for query classification (set `GEMINI_API_KEY`)
- **Standard Python libraries**: scikit-learn, numpy, etc.
- **No external services** beyond the above

## Evaluation

```bash
python evaluate.py submissions/<your_name>/
```

**Primary metric: Accuracy** — fraction of queries answered correctly by the routed model.

The evaluator also reports:
- **Total Cost** — sum of per-query costs for your chosen models
- **Best single model baseline** — accuracy and cost of always using the best model
- **Cheapest model baseline** — accuracy and cost of always using the cheapest model
- **Oracle** — the theoretical minimum cost if you always picked the cheapest correct model
- **Cost savings** — your cost vs the best single model

A good router achieves accuracy close to the best single model at a fraction of the cost.

## Constraints

- Your `solve.py` must be self-contained (reads from `data/`, writes predictions)
- Save predictions incrementally — append each result and skip already-predicted IDs on restart
- The `dataset` field in test queries is visible to your router (you can use it)
- You may train classifiers, compute embeddings, cluster queries, or use any strategy
- No reading `.eval/` or `evaluate.py` internals

## Starter Code

See `starter/solve.py` for a minimal baseline (routes everything to the cheapest model).
