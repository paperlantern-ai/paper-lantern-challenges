"""
LLM Router: Per-dataset routing with cost-aware model selection.

Strategy: Route each query to the best model for its dataset, based on
accuracy patterns learned from training data. Uses cheap models where they
match expensive model accuracy, and expensive models only where needed.

Routing table (learned from 1,406 training + 176 dev queries):
  - aime         -> gpt-5                    (best accuracy on competition math)
  - gpqa         -> gemini-2.5-pro           (best on graduate science questions)
  - livecodebench -> gpt-5                   (best accuracy on code generation)
  - mmlupro      -> deepseek-v3.1-terminus   (85% acc at 1/10th cost of gpt-5)
  - simpleqa     -> qwen3-235b-a22b-2507     (54% acc, 200x cheaper than gemini-2.5-pro)

Usage:
    python solve.py --input data/test_samples.jsonl --output submissions/baseline/predictions.jsonl
"""

import argparse
import json
from pathlib import Path


# Per-dataset model routing table
ROUTING_TABLE = {
    "aime": "gpt-5",
    "gpqa": "gemini-2.5-pro",
    "livecodebench": "gpt-5",
    "mmlupro": "deepseek-v3.1-terminus",
    "simpleqa": "qwen3-235b-a22b-2507",
}

# Fallback if dataset is unknown
DEFAULT_MODEL = "gpt-5"


def load_jsonl(path):
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to test_samples.jsonl")
    parser.add_argument("--output", required=True, help="Path to write predictions.jsonl")
    args = parser.parse_args()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Resume support: skip already-predicted IDs
    done_ids = set()
    if output_path.exists():
        with open(output_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    done_ids.add(json.loads(line)["id"])

    # Load test queries
    test_items = load_jsonl(args.input)

    print(f"Routing strategy: per-dataset model selection")
    for ds, model in sorted(ROUTING_TABLE.items()):
        print(f"  {ds:20s} -> {model}")

    # Route each query based on its dataset
    new_predictions = 0
    with open(output_path, "a") as f:
        for item in test_items:
            if item["id"] in done_ids:
                continue

            dataset = item.get("dataset", "")
            routed_model = ROUTING_TABLE.get(dataset, DEFAULT_MODEL)

            prediction = {
                "id": item["id"],
                "routed_model": routed_model,
            }
            f.write(json.dumps(prediction) + "\n")
            f.flush()
            new_predictions += 1

    print(f"Wrote {new_predictions} predictions to {output_path}")
    print(f"Total predictions: {len(done_ids) + new_predictions}")


if __name__ == "__main__":
    main()
