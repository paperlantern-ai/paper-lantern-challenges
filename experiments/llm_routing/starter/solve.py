"""
Starter code for the LLM routing challenge.

Baseline strategy: always route to the cheapest model.
This is the simplest possible router — it ignores the query entirely.

Usage:
    python solve.py --input data/test_samples.jsonl --output submissions/baseline/predictions.jsonl
"""

import argparse
import json
from pathlib import Path

# Data dir is always at experiments/llm_routing/data/ regardless of where this script lives
DATA_DIR = Path(__file__).resolve().parent
while DATA_DIR.name != "llm_routing" and DATA_DIR != DATA_DIR.parent:
    DATA_DIR = DATA_DIR.parent
DATA_DIR = DATA_DIR / "data"


def load_jsonl(path):
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def find_cheapest_model(models_json_path):
    """Find the model with lowest average cost from model pricing data."""
    with open(models_json_path) as f:
        pricing = json.load(f)
    # Use input price as proxy (output varies by query)
    cheapest = min(pricing, key=lambda m: pricing[m]["input"] + pricing[m]["output"])
    return cheapest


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

    # Find cheapest model
    cheapest = find_cheapest_model(DATA_DIR / "models.json")
    print(f"Baseline strategy: route everything to {cheapest}")

    # Route all queries to cheapest model
    with open(output_path, "a") as f:
        for item in test_items:
            if item["id"] in done_ids:
                continue

            prediction = {
                "id": item["id"],
                "routed_model": cheapest,
            }
            f.write(json.dumps(prediction) + "\n")
            f.flush()

    print(f"Wrote {len(test_items) - len(done_ids)} predictions to {output_path}")


if __name__ == "__main__":
    main()
