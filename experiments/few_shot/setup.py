"""
setup.py -- Download and prepare data for the few-shot selection challenge.

Downloads:
1. CFPB Consumer Complaints from the CFPB public dataset

Creates per-dataset directories:
- data/cfpb/test_samples.jsonl    (500 items, no labels)
- data/cfpb/pool.jsonl            (500 labeled CFPB complaints)
- data/cfpb/labels.txt            (valid CFPB labels)
- .eval/cfpb/ground_truth.jsonl   (500 labels, hidden from agent)

Usage:
    python setup.py
"""

import json
import random
from collections import Counter, defaultdict
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"
EVAL_DIR = Path(__file__).parent / ".eval"
SEED = 42

# Per-dataset sizes
POOL_SIZE = 500
TEST_SIZE = 500

# Minimum examples per class to include it
MIN_EXAMPLES_PER_CLASS = 5


def write_jsonl(path, records):
    """Write records to a JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_labels(path, labels):
    """Write labels to a text file, one per line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for label in sorted(labels):
            f.write(label + "\n")


def stratified_sample(items, n, rng, label_key="label"):
    """Sample n items, stratified by label."""
    by_label = defaultdict(list)
    for item in items:
        by_label[item[label_key]].append(item)

    total = len(items)
    sampled = []
    remaining = n

    sorted_labels = sorted(by_label.keys())
    for i, label in enumerate(sorted_labels):
        group = by_label[label]
        if i == len(sorted_labels) - 1:
            count = remaining
        else:
            count = max(1, round(len(group) / total * n))
            count = min(count, remaining, len(group))
        remaining -= count

        rng.shuffle(group)
        sampled.extend(group[:count])

    if len(sampled) > n:
        rng.shuffle(sampled)
        sampled = sampled[:n]

    rng.shuffle(sampled)
    return sampled


# ---- CFPB ----

def download_cfpb():
    """Download and prepare CFPB Consumer Complaints data."""
    from datasets import load_dataset

    print("Downloading CFPB Consumer Complaints...")
    print("  (This may take a few minutes on first run)")

    ds = load_dataset(
        "davidheineman/consumer-finance-complaints-large",
        split="train",
        streaming=True,
    )
    return ds


def prepare_cfpb(ds, rng):
    """Prepare CFPB data: filter, label, sample."""
    print("Preparing CFPB data...")

    # Extract items with narratives and valid product/sub-product
    # Dataset may be streaming, so iterate and collect enough
    items = []
    scanned = 0
    target = 10000  # collect enough for sampling, don't need millions

    for row in ds:
        scanned += 1
        narrative = (row.get("complaint_what_happened") or "").strip()
        product = (row.get("product") or "").strip()
        sub_product = (row.get("sub_product") or "").strip()

        if not narrative or not product or not sub_product:
            continue
        if narrative.lower().startswith("xxxx"):  # redacted
            continue
        if len(narrative) < 50:  # too short
            continue

        label = f"{product} > {sub_product}"

        # Truncate very long narratives
        if len(narrative) > 3000:
            narrative = narrative[:3000]

        items.append({
            "text": narrative,
            "label": label,
        })

        if len(items) >= target:
            break

        if scanned % 50000 == 0:
            print(f"  Scanned {scanned} rows, collected {len(items)} so far...")

    print(f"  Scanned {scanned} rows, found {len(items)} complaints with narratives")

    # Filter to classes with enough examples
    label_counts = Counter(item["label"] for item in items)
    valid_labels = {label for label, count in label_counts.items()
                    if count >= MIN_EXAMPLES_PER_CLASS}

    items = [item for item in items if item["label"] in valid_labels]
    print(f"  After filtering (>= {MIN_EXAMPLES_PER_CLASS} per class): {len(items)} items, {len(valid_labels)} labels")

    # Sample pool and test sets (non-overlapping)
    rng.shuffle(items)

    pool_items = stratified_sample(items[:len(items)//2], POOL_SIZE, rng)
    test_candidates = [item for item in items[len(items)//2:]
                       if item["label"] in {p["label"] for p in pool_items}]
    test_items = stratified_sample(test_candidates, TEST_SIZE, rng)

    # Assign IDs
    for i, item in enumerate(pool_items):
        item["id"] = f"cfpb_pool_{i:04d}"
    for i, item in enumerate(test_items):
        item["id"] = f"cfpb_{i:04d}"

    labels = sorted(set(item["label"] for item in pool_items))
    print(f"  Pool: {len(pool_items)} items, Test: {len(test_items)} items, Labels: {len(labels)}")

    return pool_items, test_items, labels


# ---- Main ----

def main():
    # Check if already set up
    expected_files = [
        DATA_DIR / "cfpb" / "test_samples.jsonl",
        DATA_DIR / "cfpb" / "pool.jsonl",
        DATA_DIR / "cfpb" / "labels.txt",
    ]
    if all(f.exists() for f in expected_files):
        print("Data already set up. Delete data/ to re-run.")
        return

    rng = random.Random(SEED)

    # 1. CFPB
    cfpb_ds = download_cfpb()
    cfpb_pool, cfpb_test, cfpb_labels = prepare_cfpb(cfpb_ds, rng)

    # 2. Write pool file (with labels -- available to the agent)
    write_jsonl(DATA_DIR / "cfpb" / "pool.jsonl", [
        {"id": p["id"], "text": p["text"], "label": p["label"]}
        for p in cfpb_pool
    ])

    # 3. Write label file
    write_labels(DATA_DIR / "cfpb" / "labels.txt", cfpb_labels)

    # 4. Write test file (WITHOUT labels)
    write_jsonl(DATA_DIR / "cfpb" / "test_samples.jsonl", [
        {"id": t["id"], "text": t["text"]}
        for t in cfpb_test
    ])

    # 5. Write ground truth (WITH labels -- hidden from agent)
    write_jsonl(EVAL_DIR / "cfpb" / "ground_truth.jsonl", [
        {"id": t["id"], "label": t["label"]}
        for t in cfpb_test
    ])

    # 6. Summary
    print(f"\nSetup complete!")
    print(f"  CFPB: {len(cfpb_pool)} pool, {len(cfpb_test)} test, {len(cfpb_labels)} labels")


if __name__ == "__main__":
    main()
