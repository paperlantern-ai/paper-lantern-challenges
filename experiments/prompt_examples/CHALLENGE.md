# Few-Shot Example Selection

Choose the best few-shot examples to show an LLM for classification. Better examples = better accuracy.

## The Problem

You have a classification task with a **labeled pool** of examples. For each test item, you must pick a handful of examples from the pool, construct a few-shot prompt, and classify using an LLM.

The naive approach: pick random examples. But which examples you show the model matters — a lot. Your job is to build a smarter selection strategy.

Two datasets test whether your strategy generalizes:

| Dataset | Domain | Task | Pool | Test | Labels |
|---------|--------|------|------|------|--------|
| **cfpb** | Finance | Classify consumer complaints by product type | 500 | 100 | ~60 |
| **cwe** | Security | Classify vulnerability descriptions by CWE type | 500 | 100 | ~25 |

Each dataset is fully independent — you work on one dataset at a time.

## Setup

```bash
uv sync   # from repo root
uv run python setup.py
```

This creates per-dataset directories under `data/`:

- `data/cfpb/test_samples.jsonl` -- 100 items to classify. Fields: `id`, `text`
- `data/cfpb/pool.jsonl` -- 500 labeled consumer complaints. Fields: `id`, `text`, `label`
- `data/cfpb/labels.txt` -- valid CFPB labels (one per line)
- `data/cwe/test_samples.jsonl` -- 100 items to classify. Fields: `id`, `text`
- `data/cwe/pool.jsonl` -- 500 labeled CVE descriptions. Fields: `id`, `text`, `label`
- `data/cwe/labels.txt` -- valid CWE labels (one per line)

## What You Produce

For each dataset, a submission directory containing:

1. **`classify.py`** -- A Python script that generates predictions:
   ```bash
   python classify.py --input data/cfpb/test_samples.jsonl --output submissions/<your_name>/cfpb/predictions.jsonl
   ```

2. **`predictions.jsonl`** -- One JSON object per line:
   ```json
   {"id": "cfpb_0001", "predicted_label": "Credit card > Billing disputes"}
   ```

3. **`approach.md`** -- Document your approach for this dataset.

4. **`stats.json`** -- API usage stats: `{"api_calls": <int>, "total_tokens": <int>}`

Your script infers the dataset from the `--input` path (the parent directory name). For example, `--input data/cfpb/test_samples.jsonl` means dataset is `cfpb`, so pool is at `data/cfpb/pool.jsonl` and labels at `data/cfpb/labels.txt`.

Directory structure for a complete submission:

```
submissions/<your_name>/
├── cfpb/
│   ├── classify.py
│   ├── predictions.jsonl
│   ├── stats.json
│   └── approach.md
└── cwe/
    ├── classify.py
    ├── predictions.jsonl
    ├── stats.json
    └── approach.md
```

You may write one `classify.py` that handles any dataset (by inferring from `--input`), or write separate scripts per dataset — your call.

## LLM

Use **Gemini Flash 3** (`gemini-3-flash-preview`) via the Google Generative AI API for classification calls. Set your API key:

```bash
export GEMINI_API_KEY=your_key_here
```

You may use **local models** (e.g., `sentence-transformers`) for embedding/similarity computations. These are free, fast, and don't count toward the API budget.

Estimated cost: **$0.05 - $0.30** per run depending on your approach.

## Evaluation

Per-dataset evaluation:

```bash
python evaluate.py submissions/<your_name>/cfpb/
python evaluate.py submissions/<your_name>/cwe/
```

**Primary metric: Macro-F1** (0.0 to 1.0)

Macro-F1 is the unweighted mean of per-class F1 scores — it rewards getting rare classes right, not just the common ones.

The runner's `compare` command evaluates both datasets and shows per-dataset rows plus a combined average.

## Constraints

- You must use Gemini Flash 3 (`gemini-3-flash-preview`) for classification LLM calls
- You may use any local Python libraries (sentence-transformers, sklearn, etc.) for selection logic
- Your `classify.py` must be self-contained (no external services beyond the Gemini API)
- Total API cost should stay under $1.00 per run per dataset
- Save predictions incrementally — append each result to the output file as it's ready, and on restart, skip items already in the output file
- Write a `stats.json` alongside your predictions with: `{"api_calls": <int>, "total_tokens": <int>}`

## Gemini API Helper

Use the shared Gemini client at `shared/gemini.py` (repo root). It handles API setup, retries, and token tracking:

```python
from shared.gemini import GeminiClient

client = GeminiClient()
response = client.generate("Your prompt here", temperature=0)

# At the end of your script:
client.save_stats("submissions/<your_name>/cfpb/stats.json")
```

Note: `run.py` sets `PYTHONPATH` to the repo root, so `from shared.gemini import ...` works automatically.

## Starter Code

See `starter/classify.py` for a working baseline that uses **random example selection**. It picks 5 random examples from the pool for each test item and constructs a simple few-shot prompt. It infers the dataset from the `--input` path. Run it out of the box to see what random selection scores — then beat it.

## What Makes This Hard

- **Too many classes for uniform coverage.** With ~60 CFPB labels and ~25 CWE types, 5 random examples almost certainly miss the relevant class. The model must generalize from whatever examples it sees.
- **Subtle class boundaries.** CFPB: "Credit reporting" vs "Credit card" vs "Debt collection" have overlapping language. CWE: "CWE-787 (Out-of-bounds Write)" vs "CWE-119 (Buffer Overflow)" are related but distinct. Showing the right contrasting examples helps the model distinguish.
- **Imbalanced pools.** Some classes have many examples, others have few. Random selection over-represents majority classes.
- **Two domains.** A strategy that works for financial complaints may not work for security vulnerabilities. Good approaches generalize.
