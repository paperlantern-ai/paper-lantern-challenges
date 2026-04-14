"""
setup.py -- Download and prepare data for the Code Review challenge.

Downloads the SWE-CARE dataset from HuggingFace (inclusionAI/SWE-CARE) and creates
sampled train/test splits with reasonable patch sizes.

Creates:
- data/test_samples.jsonl    (100 PRs with diffs, no reference comments)
- .eval/ground_truth.jsonl   (100 sets of reference review comments — hidden from agent)
- data/train_samples.jsonl   (50 labeled examples with reference comments)

Usage:
    python setup.py
"""

import json
import random
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"
EVAL_DIR = Path(__file__).parent / ".eval"
SEED = 42
TEST_SAMPLE_SIZE = 100
TRAIN_SAMPLE_SIZE = 50

# Filter PRs with patches between 500 and 30,000 chars (skip tiny diffs and mega-PRs)
MIN_PATCH_CHARS = 500
MAX_PATCH_CHARS = 30_000


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    expected_files = [
        DATA_DIR / "test_samples.jsonl",
        DATA_DIR / "train_samples.jsonl",
    ]
    if all(f.exists() for f in expected_files):
        print("Data already set up. Delete data/ to re-run.")
        return

    print("Downloading SWE-CARE from HuggingFace...")
    from datasets import load_dataset
    ds = load_dataset("inclusionAI/SWE-CARE", split="test")
    print(f"  Loaded {len(ds)} PRs")

    # Filter for reasonable patch sizes and PRs with usable line numbers
    candidates = []
    for row in ds:
        patch = row["commit_to_review"]["patch_to_review"]
        patch_len = len(patch)
        if patch_len < MIN_PATCH_CHARS or patch_len > MAX_PATCH_CHARS:
            continue

        # Ensure at least one reference comment has a usable line number
        comments = row["reference_review_comments"]
        has_line = any(
            c.get("line") is not None or c.get("original_line") is not None
            for c in comments
        )
        if not has_line:
            continue

        candidates.append(row)

    print(f"  {len(candidates)} PRs after filtering (patch {MIN_PATCH_CHARS}-{MAX_PATCH_CHARS} chars, has line numbers)")

    # Shuffle and sample
    rng = random.Random(SEED)
    rng.shuffle(candidates)

    # Try to get a mix of difficulties
    by_difficulty = {"low": [], "medium": [], "high": []}
    for r in candidates:
        d = r["metadata"]["difficulty"]
        by_difficulty.setdefault(d, []).append(r)

    # Sample proportionally, filling up to target sizes
    test_samples = []
    train_samples = []

    # For test: aim for ~20 low, ~65 medium, ~15 high (roughly proportional)
    test_targets = {"low": 20, "medium": 65, "high": 15}
    for diff, target in test_targets.items():
        pool = by_difficulty.get(diff, [])
        take = min(target, len(pool))
        test_samples.extend(pool[:take])
        by_difficulty[diff] = pool[take:]

    # Fill remaining from medium if needed
    remaining = TEST_SAMPLE_SIZE - len(test_samples)
    if remaining > 0:
        extra = by_difficulty.get("medium", [])[:remaining]
        test_samples.extend(extra)
        by_difficulty["medium"] = by_difficulty.get("medium", [])[remaining:]

    # For train: take from whatever's left
    leftover = []
    for diff_list in by_difficulty.values():
        leftover.extend(diff_list)
    rng.shuffle(leftover)
    train_samples = leftover[:TRAIN_SAMPLE_SIZE]

    rng.shuffle(test_samples)

    print(f"  Selected {len(test_samples)} test, {len(train_samples)} train")

    # Write test samples (WITHOUT reference comments)
    test_path = DATA_DIR / "test_samples.jsonl"
    with open(test_path, "w") as f:
        for r in test_samples:
            record = {
                "id": r["instance_id"],
                "repo": r["repo"],
                "title": r["title"],
                "body": r["body"] or "",
                "patch": r["commit_to_review"]["patch_to_review"],
                "difficulty": r["metadata"]["difficulty"],
                "domain": r["metadata"]["problem_domain"],
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"  Saved {len(test_samples)} test samples to {test_path}")

    # Write ground truth (hidden from agent)
    gt_path = EVAL_DIR / "ground_truth.jsonl"
    with open(gt_path, "w") as f:
        for r in test_samples:
            comments = []
            for c in r["reference_review_comments"]:
                line = c.get("line") or c.get("original_line")
                if line is None:
                    continue
                comments.append({
                    "path": c["path"],
                    "line": int(line),
                    "text": c["text"],
                })
            record = {
                "id": r["instance_id"],
                "comments": comments,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"  Saved ground truth to {gt_path}")

    # Write train samples (WITH reference comments)
    train_path = DATA_DIR / "train_samples.jsonl"
    with open(train_path, "w") as f:
        for r in train_samples:
            comments = []
            for c in r["reference_review_comments"]:
                line = c.get("line") or c.get("original_line")
                comments.append({
                    "path": c["path"],
                    "line": int(line) if line is not None else None,
                    "text": c["text"],
                })
            record = {
                "id": r["instance_id"],
                "repo": r["repo"],
                "title": r["title"],
                "body": r["body"] or "",
                "patch": r["commit_to_review"]["patch_to_review"],
                "difficulty": r["metadata"]["difficulty"],
                "domain": r["metadata"]["problem_domain"],
                "reference_comments": comments,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"  Saved {len(train_samples)} train samples to {train_path}")

    # Print stats
    test_diffs = [r["metadata"]["difficulty"] for r in test_samples]
    test_domains = [r["metadata"]["problem_domain"] for r in test_samples]
    from collections import Counter
    print(f"\n  Test difficulty: {dict(Counter(test_diffs))}")
    print(f"  Test domains: {dict(Counter(test_domains))}")

    total_comments = sum(
        len([c for c in r["reference_review_comments"]
             if c.get("line") is not None or c.get("original_line") is not None])
        for r in test_samples
    )
    print(f"  Total reference comments in test: {total_comments}")

    print(f"\nDone! {len(test_samples)} test, {len(train_samples)} train.")


if __name__ == "__main__":
    main()
