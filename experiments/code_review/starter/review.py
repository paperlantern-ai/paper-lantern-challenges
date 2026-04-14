"""
starter/review.py -- Minimal template for the Code Review challenge.

This is a starting point. You can modify it, rewrite it, or ignore it entirely.

Usage:
    python starter/review.py --input data/test_samples.jsonl --output submissions/my_attempt/predictions.jsonl
"""

import argparse
import json
from pathlib import Path

from shared.gemini import GeminiClient


def load_jsonl(path):
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def review_pr(client, title, body, patch):
    """
    Review a PR diff and return a list of comments.

    This is a placeholder. Replace with your actual review logic.

    Returns list of dicts with: path, line, comment
    """
    # TODO: Replace with your approach
    return []


def main():
    parser = argparse.ArgumentParser(description="Review pull requests")
    parser.add_argument("--input", required=True, help="Path to test_samples.jsonl")
    parser.add_argument("--output", required=True, help="Path to write predictions.jsonl")
    args = parser.parse_args()

    client = GeminiClient()
    samples = load_jsonl(args.input)
    print(f"Loaded {len(samples)} PRs to review")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Resume support
    existing = set()
    if output_path.exists():
        for pred in load_jsonl(str(output_path)):
            existing.add(pred["id"])
        print(f"  Resuming: {len(existing)} already done")

    with open(output_path, "a") as f:
        for i, sample in enumerate(samples):
            if sample["id"] in existing:
                continue

            comments = review_pr(
                client,
                sample["title"],
                sample.get("body", ""),
                sample["patch"],
            )

            pred = {"id": sample["id"], "comments": comments}
            f.write(json.dumps(pred, ensure_ascii=False) + "\n")
            f.flush()

            if (i + 1) % 10 == 0:
                print(f"  Reviewed {i + 1} / {len(samples)}")

    print(f"Wrote predictions to {output_path}")

    stats_path = output_path.parent / "stats.json"
    client.save_stats(stats_path)


if __name__ == "__main__":
    main()
