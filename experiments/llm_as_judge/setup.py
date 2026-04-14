"""
setup.py -- Download and prepare data for the SummEval challenge.

Downloads the SummEval dataset from HuggingFace (mteb/summeval) and creates
sampled train/test splits.

Creates:
- data/test_samples.jsonl    (100 summaries, no scores)
- .eval/ground_truth.jsonl   (100 expert scores, used by evaluate.py — hidden from agent)
- data/train_samples.jsonl   (500 labeled examples with expert scores)

Usage:
    python setup.py
"""

import json
import random
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"
EVAL_DIR = Path(__file__).parent / ".eval"
SEED = 42
TEST_SAMPLE_SIZE = 200
TRAIN_SAMPLE_SIZE = 500

DIMENSIONS = ["coherence", "consistency", "fluency", "relevance"]


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    # Check if already set up
    expected_files = [
        DATA_DIR / "test_samples.jsonl",
        DATA_DIR / "train_samples.jsonl",
    ]
    if all(f.exists() for f in expected_files):
        print("Data already set up. Delete data/ to re-run.")
        return

    # Download dataset
    print("Downloading SummEval from HuggingFace...")
    from datasets import load_dataset
    ds = load_dataset("mteb/summeval", split="test")
    print(f"  Loaded {len(ds)} source documents")

    # Flatten: one record per (document, summary) pair
    all_samples = []
    for doc_idx, row in enumerate(ds):
        source_text = row["text"]
        references = row["human_summaries"]
        summaries = row["machine_summaries"]

        for sum_idx, summary in enumerate(summaries):
            sample = {
                "id": f"doc_{doc_idx:03d}_S{sum_idx:02d}",
                "source_text": source_text,
                "summary": summary,
                "references": references,
                "coherence": row["coherence"][sum_idx],
                "consistency": row["consistency"][sum_idx],
                "fluency": row["fluency"][sum_idx],
                "relevance": row["relevance"][sum_idx],
            }
            all_samples.append(sample)

    print(f"  Flattened to {len(all_samples)} (document, summary) pairs")

    # Shuffle and split
    rng = random.Random(SEED)
    rng.shuffle(all_samples)

    test_samples = all_samples[:TEST_SAMPLE_SIZE]
    # Train from the remainder
    remaining = all_samples[TEST_SAMPLE_SIZE:]
    train_samples = remaining[:TRAIN_SAMPLE_SIZE]

    # Write test samples (WITHOUT scores)
    test_path = DATA_DIR / "test_samples.jsonl"
    with open(test_path, "w") as f:
        for s in test_samples:
            record = {
                "id": s["id"],
                "source_text": s["source_text"],
                "summary": s["summary"],
                "references": s["references"],
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"  Saved {len(test_samples)} test samples to {test_path}")

    # Write ground truth (hidden from agent)
    gt_path = EVAL_DIR / "ground_truth.jsonl"
    with open(gt_path, "w") as f:
        for s in test_samples:
            record = {
                "id": s["id"],
                "coherence": s["coherence"],
                "consistency": s["consistency"],
                "fluency": s["fluency"],
                "relevance": s["relevance"],
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"  Saved ground truth to {gt_path}")

    # Write train samples (WITH scores)
    train_path = DATA_DIR / "train_samples.jsonl"
    with open(train_path, "w") as f:
        for s in train_samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(f"  Saved {len(train_samples)} train samples to {train_path}")

    print(f"\nDone! {len(test_samples)} test, {len(train_samples)} train.")


if __name__ == "__main__":
    main()
