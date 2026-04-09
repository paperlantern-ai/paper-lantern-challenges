"""
starter/run.py -- Minimal template for the SummEval challenge.

This is a starting point. You can modify it, rewrite it, or ignore it entirely.

Usage:
    python starter/run.py --input data/test_samples.jsonl --output submissions/my_attempt/predictions.jsonl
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


def judge_summary(client, source_text, summary, references):
    """
    Score a summary on 4 dimensions.

    This is a placeholder. Replace with your actual judging logic.

    Returns dict with coherence, consistency, fluency, relevance (each 1-5).
    """
    # TODO: Replace with your approach
    return {
        "coherence": 3.0,
        "consistency": 3.0,
        "fluency": 3.0,
        "relevance": 3.0,
    }


def main():
    parser = argparse.ArgumentParser(description="Judge summary quality")
    parser.add_argument("--input", required=True, help="Path to test_samples.jsonl")
    parser.add_argument("--output", required=True, help="Path to write predictions.jsonl")
    args = parser.parse_args()

    client = GeminiClient()
    samples = load_jsonl(args.input)
    print(f"Loaded {len(samples)} summaries to judge")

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

            scores = judge_summary(
                client,
                sample["source_text"],
                sample["summary"],
                sample.get("references", []),
            )

            pred = {"id": sample["id"], **scores}
            f.write(json.dumps(pred, ensure_ascii=False) + "\n")
            f.flush()

            if (i + 1) % 10 == 0:
                print(f"  Judged {i + 1} / {len(samples)}")

    print(f"Wrote predictions to {output_path}")

    stats_path = output_path.parent / "stats.json"
    client.save_stats(stats_path)


if __name__ == "__main__":
    main()
