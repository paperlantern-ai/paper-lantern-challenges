"""
starter/run.py -- Minimal template for the classification challenge.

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


def load_taxonomy(path):
    """Load taxonomy categories from taxonomy.txt."""
    categories = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if " : " in line:
                category = line.split(" : ", 1)[1].strip()
                categories.append(category)
    return categories


def classify(client, title, description, taxonomy):
    """
    Classify a product into a category from the taxonomy.

    This is a placeholder. Replace with your actual classification logic.
    """
    # TODO: Replace this with your classification strategy
    return taxonomy[0] if taxonomy else ""


def main():
    parser = argparse.ArgumentParser(description="Classify products")
    parser.add_argument("--input", required=True, help="Path to test_samples.jsonl")
    parser.add_argument("--output", required=True, help="Path to write predictions.jsonl")
    args = parser.parse_args()

    client = GeminiClient()

    # Load data
    data_dir = Path(__file__).parent.parent / "data"
    taxonomy = load_taxonomy(data_dir / "taxonomy.txt")
    products = load_jsonl(args.input)

    print(f"Loaded {len(products)} products and {len(taxonomy)} categories")

    # Resume support
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    existing = set()
    if output_path.exists():
        for pred in load_jsonl(str(output_path)):
            existing.add(pred["id"])
        print(f"  Resuming: {len(existing)} already done")

    # Classify each product
    with open(output_path, "a") as f:
        for i, product in enumerate(products):
            if product["id"] in existing:
                continue

            pred_cat = classify(
                client, product["product_title"],
                product["product_description"], taxonomy,
            )
            pred = {"id": product["id"], "predicted_category": pred_cat}
            f.write(json.dumps(pred, ensure_ascii=False) + "\n")
            f.flush()

            if (i + 1) % 10 == 0:
                print(f"  Classified {i + 1} / {len(products)}")

    print(f"Wrote predictions to {output_path}")

    # Save stats
    stats_path = output_path.parent / "stats.json"
    client.save_stats(stats_path)


if __name__ == "__main__":
    main()
