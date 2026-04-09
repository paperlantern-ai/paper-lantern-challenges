# Contract Clause Extraction

Extract 41 types of legal clauses from commercial contracts. Given a contract and a clause type, find the exact text span — or determine the clause isn't present.

## The Problem

You have 50 real commercial contracts filed with the SEC and 20 clause types to look for (e.g., "Governing Law", "Non-Compete", "Termination For Convenience"). For each contract + clause type pair, your script must either extract the exact text from the contract or report that the clause isn't present.

This is hard because:
- Contracts are **long** (~12,000 tokens each) with dense legal language
- Evidence for a clause is often **scattered across multiple sections**
- **~52% of clause/contract pairs have no matching clause** — false positives are costly
- Clause boundaries are **ambiguous** — similar language may appear in multiple contexts
- Best LLM baselines achieve only **F1 0.39-0.48** on this task

The data comes from [CUAD](https://www.atticusprojectai.org/cuad/) (Contract Understanding Atticus Dataset), expert-annotated by attorneys. We use a curated subset of 20 clause types (selected for reliable evaluation coverage) from 50 test contracts.

## Setup

```bash
uv sync   # from repo root
uv run python setup.py
```

This downloads the CUAD dataset and creates the `data/` directory with:

- `test_samples.jsonl` — 1,000 extraction tasks (50 contracts x 20 clause types)
- `train_samples.jsonl` — ~4,600 training examples (150 contracts x 20 clause types) with gold answers for learning
- `clause_types.json` — the 20 clause type definitions with descriptions
- `contracts/` — plain text versions of all contracts

### Data Format

Each record in `test_samples.jsonl`:
```json
{
  "id": "contract_042_clause_07",
  "contract_id": "contract_042",
  "contract_path": "data/contracts/contract_042.txt",
  "clause_type": "Governing Law",
  "clause_description": "Highlight the parts (if any) of this contract related to the law which governs the interpretation of the contract."
}
```

Each record in `train_samples.jsonl` (same format + answers):
```json
{
  "id": "contract_001_clause_07",
  "contract_id": "contract_001",
  "contract_path": "data/contracts/contract_001.txt",
  "clause_type": "Governing Law",
  "clause_description": "Highlight the parts ...",
  "answers": ["This Agreement shall be governed by the laws of the State of Delaware"],
  "is_impossible": false
}
```

When `is_impossible` is true, `answers` is empty — the clause type doesn't appear in that contract.

### Clause Types (41 total)

Include: Document Name, Parties, Agreement Date, Effective Date, Expiration Date, Governing Law, Anti-Assignment, License Grant, Cap On Liability, Audit Rights, Revenue/Profit Sharing, Exclusivity, Insurance, Minimum Commitment, Termination For Convenience, Change Of Control, Non-Compete, IP Ownership Assignment, Rofr/Rofo/Rofn, Liquidated Damages.

See `data/clause_types.json` for full definitions.

## What You Produce

A submission directory containing:

1. **`extract.py`** — A Python script that extracts clauses:
   ```bash
   python extract.py --input data/test_samples.jsonl --output submissions/<your_name>/predictions.jsonl
   ```

2. **`predictions.jsonl`** — One JSON object per line:
   ```json
   {"id": "contract_042_clause_07", "answer": "This Agreement shall be governed by the laws of the State of Delaware", "is_impossible": false}
   ```
   When the clause is not present: `{"id": "...", "answer": "", "is_impossible": true}`

3. **`stats.json`** — API usage tracking:
   ```json
   {"api_calls": 500, "total_tokens": 2000000}
   ```

Your `extract.py` can read the contract text files, the clause type definitions, and the training data. It must extract the exact text span from the contract (do not paraphrase).

## LLM

Use **Gemini Flash 3** (`gemini-3-flash-preview`) for all LLM calls. Set your API key:
```bash
export GEMINI_API_KEY=your_key_here
```

Estimated cost: $1-5 depending on approach (50 contracts x 20 clause types = 1,000 extractions).

## Evaluation

```bash
python evaluate.py submissions/<your_name>/
```

**Primary metric: Token-level F1** (SQuAD-style) — computed per extraction task, averaged.

For each prediction:
- Tokenize both the predicted answer and gold answer(s) into words
- Compute precision: fraction of predicted tokens that appear in gold
- Compute recall: fraction of gold tokens that appear in prediction
- F1 = harmonic mean of precision and recall
- For "impossible" pairs: true positive if both predict impossible, false negative if gold says impossible but you extracted something

Secondary metrics:
- **Exact Match** — fraction of extractions that match gold exactly (after normalization)
- **Per-clause-type F1** — breakdown by clause type
- **Impossible accuracy** — accuracy on the impossible/present classification

## Constraints

- Your `extract.py` must be self-contained and runnable
- **Extract exact text spans** — copy the relevant text from the contract, do not paraphrase or summarize
- Save predictions incrementally — append each result and skip already-predicted IDs on restart
- You may use the training data to learn clause patterns
- You may use local models (sentence-transformers) for retrieval or section identification
- Do NOT read `.eval/` directory or `evaluate.py` internals
- Track API usage in `stats.json` using `shared.gemini.GeminiClient`

## Gemini API Helper

```python
from shared.gemini import GeminiClient

client = GeminiClient()
response = client.generate("Extract the Governing Law clause from this contract: ...")
# At the end:
client.save_stats("submissions/<your_name>/stats.json")
```

## Starter Code

See `starter/extract.py` for a minimal baseline that sends each contract + clause type to the LLM in a single prompt and asks for the extracted text.
