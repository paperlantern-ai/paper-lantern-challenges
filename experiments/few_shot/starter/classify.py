"""
starter/classify.py -- Minimal template for the few-shot selection challenge.

Uses random example selection. This is the baseline to beat.

Usage:
    python starter/classify.py --input data/cfpb/test_samples.jsonl --output submissions/my_attempt/cfpb/predictions.jsonl
"""

import argparse
import json
import random
import sys
from pathlib import Path

from shared.gemini import GeminiClient


SEED = 42
K = 5  # number of few-shot examples


def load_jsonl(path):
    """Load a JSONL file into a list of dicts."""
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def load_labels(path):
    """Load labels from a text file (one per line)."""
    labels = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                labels.append(line)
    return labels


def select_examples(pool, k, rng):
    """
    Select k few-shot examples from the pool.

    This is the function to improve. Currently: random selection.
    """
    return rng.sample(pool, min(k, len(pool)))


def build_prompt(test_text, examples, labels):
    """Build a few-shot classification prompt."""
    label_list = "\n".join(f"- {label}" for label in labels)

    example_block = ""
    for ex in examples:
        example_block += f"Text: {ex['text'][:500]}\nLabel: {ex['label']}\n\n"

    prompt = f"""Classify the following text into exactly one of these labels:

{label_list}

Here are some examples:

{example_block}Now classify this text. Respond with ONLY the label, nothing else.

Text: {test_text[:1000]}
Label:"""

    return prompt


def main():
    parser = argparse.ArgumentParser(description="Few-shot classification")
    parser.add_argument("--input", required=True, help="Path to test_samples.jsonl")
    parser.add_argument("--output", required=True, help="Path to write predictions.jsonl")
    args = parser.parse_args()

    rng = random.Random(SEED)
    client = GeminiClient()

    # Infer dataset from input path (parent dir name: data/cfpb/test_samples.jsonl -> cfpb)
    input_path = Path(args.input)
    dataset = input_path.parent.name

    # Load data
    data_dir = Path(__file__).parent.parent / "data" / dataset
    test_items = load_jsonl(args.input)
    pool = load_jsonl(data_dir / "pool.jsonl")
    label_list = load_labels(data_dir / "labels.txt")

    print(f"Dataset: {dataset}")
    print(f"Loaded {len(test_items)} test items")
    print(f"  {len(pool)} pool examples, {len(label_list)} labels")

    # Resume support
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    existing = set()
    if output_path.exists():
        for pred in load_jsonl(str(output_path)):
            existing.add(pred["id"])
        print(f"  Resuming: {len(existing)} already done")

    # Classify each test item
    with open(output_path, "a") as f:
        for i, item in enumerate(test_items):
            if item["id"] in existing:
                continue

            # Select few-shot examples (THIS IS WHAT YOU IMPROVE)
            examples = select_examples(pool, K, rng)

            # Build prompt and classify
            prompt = build_prompt(item["text"], examples, label_list)
            response = client.generate(prompt, temperature=0, max_tokens=256)

            # Parse response -- take the first line, strip whitespace
            predicted = response.strip().split("\n")[0].strip()

            pred = {"id": item["id"], "predicted_label": predicted}
            f.write(json.dumps(pred, ensure_ascii=False) + "\n")
            f.flush()

            if (i + 1) % 10 == 0:
                print(f"  Classified {i + 1} / {len(test_items)}")

    print(f"Wrote predictions to {output_path}")

    # Save stats
    stats_path = output_path.parent / "stats.json"
    client.save_stats(stats_path)


if __name__ == "__main__":
    main()
