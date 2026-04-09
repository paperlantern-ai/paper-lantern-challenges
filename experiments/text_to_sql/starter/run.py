"""
starter/run.py -- Minimal template for the text-to-sql challenge.

This is a starting point. You can modify it, rewrite it, or ignore it entirely.

Usage:
    python starter/run.py --input data/test_samples.jsonl --output submissions/my_attempt/predictions.jsonl
"""

import argparse
import json
import sys
from pathlib import Path

from shared.gemini import GeminiClient


def load_jsonl(path):
    """Load a JSONL file into a list of dicts."""
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def generate_sql(client, question, db_schema, sample_rows):
    """
    Generate a SQL query for the given question and schema.

    This is a placeholder. Replace with your actual SQL generation logic.
    """
    # TODO: Replace this with your text-to-SQL strategy
    return "SELECT 1"


def main():
    parser = argparse.ArgumentParser(description="Generate SQL from natural language")
    parser.add_argument("--input", required=True, help="Path to test_samples.jsonl")
    parser.add_argument("--output", required=True, help="Path to write predictions.jsonl")
    args = parser.parse_args()

    client = GeminiClient()

    # Load data
    samples = load_jsonl(args.input)
    print(f"Loaded {len(samples)} questions")

    # Load training data for few-shot examples (optional)
    data_dir = Path(__file__).parent.parent / "data"
    train_path = data_dir / "train_samples.jsonl"
    train_samples = load_jsonl(str(train_path)) if train_path.exists() else []
    print(f"Loaded {len(train_samples)} training examples")

    # Resume support
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    existing = set()
    if output_path.exists():
        for pred in load_jsonl(str(output_path)):
            existing.add(pred["id"])
        print(f"  Resuming: {len(existing)} already done")

    # Generate SQL for each question
    with open(output_path, "a") as f:
        for i, sample in enumerate(samples):
            if sample["id"] in existing:
                continue

            sql = generate_sql(
                client,
                sample["question"],
                sample["db_schema"],
                sample.get("sample_rows", ""),
            )
            pred = {"id": sample["id"], "predicted_sql": sql}
            f.write(json.dumps(pred, ensure_ascii=False) + "\n")
            f.flush()

            if (i + 1) % 10 == 0:
                print(f"  Generated {i + 1} / {len(samples)}")

    print(f"Wrote predictions to {output_path}")

    # Save stats
    stats_path = output_path.parent / "stats.json"
    client.save_stats(stats_path)


if __name__ == "__main__":
    main()
