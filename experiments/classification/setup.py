"""
setup.py -- Download and prepare data for the classification challenge.

Downloads:
1. Shopify product-catalogue dataset from HuggingFace
2. Shopify taxonomy from GitHub

Creates:
- data/test_samples.jsonl   (500 stratified samples, no labels)
- .eval/ground_truth.jsonl  (500 labels, used by evaluate.py — hidden from agent)
- data/train_samples.jsonl  (1000 stratified samples with labels, for reference/few-shot)
- data/taxonomy.txt         (raw taxonomy)
- data/taxonomy_tree.json   (parsed hierarchy)

Usage:
    python setup.py
"""

import json
import os
import random
import urllib.request
from collections import defaultdict
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"
TAXONOMY_URL = "https://raw.githubusercontent.com/Shopify/product-taxonomy/main/dist/en/categories.txt"
SEED = 42
TEST_SAMPLE_SIZE = 100
TRAIN_SAMPLE_SIZE = 1000


def download_taxonomy():
    """Download the Shopify taxonomy file."""
    print("Downloading Shopify taxonomy...")
    taxonomy_path = DATA_DIR / "taxonomy.txt"
    urllib.request.urlretrieve(TAXONOMY_URL, taxonomy_path)

    # Parse categories from the taxonomy file
    categories = []
    with open(taxonomy_path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            # Format: "gid://shopify/TaxonomyCategory/xx-xx-xx : Category > Path"
            if " : " in line:
                category = line.split(" : ", 1)[1].strip()
                categories.append(category)

    print(f"  Found {len(categories)} categories")
    return categories


def build_taxonomy_tree(categories):
    """Build a nested dict from category paths."""
    tree = {}
    for cat in categories:
        parts = [p.strip() for p in cat.split(" > ")]
        node = tree
        for part in parts:
            if part not in node:
                node[part] = {}
            node = node[part]
    return tree


def download_dataset():
    """Download the Shopify product-catalogue from HuggingFace."""
    from datasets import load_dataset

    print("Downloading Shopify product-catalogue from HuggingFace...")
    print("  (This may take a few minutes on first run)")
    ds = load_dataset("Shopify/product-catalogue")
    return ds


def extract_product(row, idx, split_prefix):
    """Extract relevant fields from a dataset row."""
    title = (row.get("product_title") or "").strip()
    description = (row.get("product_description") or "").strip()
    category = (row.get("ground_truth_category") or "").strip()

    # Truncate very long descriptions
    if len(description) > 4000:
        description = description[:4000]

    return {
        "id": f"{split_prefix}_{idx:04d}",
        "product_title": title,
        "product_description": description,
        "category": category,
    }


def stratified_sample(products, n, seed):
    """Sample n products, stratified by top-level category."""
    rng = random.Random(seed)

    # Group by top-level category
    by_top = defaultdict(list)
    for p in products:
        top = p["category"].split(" > ")[0].strip() if p["category"] else "Unknown"
        by_top[top].append(p)

    # Allocate proportionally
    total = len(products)
    sampled = []
    remaining = n

    top_cats = sorted(by_top.keys())
    for i, cat in enumerate(top_cats):
        group = by_top[cat]
        if i == len(top_cats) - 1:
            # Last group gets whatever is remaining
            count = remaining
        else:
            count = max(1, round(len(group) / total * n))
            count = min(count, remaining, len(group))
        remaining -= count

        rng.shuffle(group)
        sampled.extend(group[:count])

    # If we have too many (due to rounding), trim
    if len(sampled) > n:
        rng.shuffle(sampled)
        sampled = sampled[:n]

    rng.shuffle(sampled)
    return sampled


def write_jsonl(path, records):
    """Write records to a JSONL file."""
    with open(path, "w") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Check if already set up
    expected_files = [
        DATA_DIR / "taxonomy.txt",
        DATA_DIR / "taxonomy_tree.json",
        DATA_DIR / "train_samples.jsonl",
        DATA_DIR / "test_samples.jsonl",
    ]
    if all(f.exists() for f in expected_files):
        print("Data already set up. Delete data/ to re-run.")
        return

    # 1. Download and parse taxonomy
    categories = download_taxonomy()
    tree = build_taxonomy_tree(categories)

    tree_path = DATA_DIR / "taxonomy_tree.json"
    with open(tree_path, "w") as f:
        json.dump(tree, f, indent=2, ensure_ascii=False)
    print(f"  Saved taxonomy tree to {tree_path}")

    # 2. Download dataset
    ds = download_dataset()

    # 3. Process training set — stratified sample of TRAIN_SAMPLE_SIZE
    print("Processing training set...")
    all_train = []
    for i, row in enumerate(ds["train"]):
        product = extract_product(row, i, "train")
        if product["category"]:  # skip products without categories
            all_train.append(product)

    train_products = stratified_sample(all_train, TRAIN_SAMPLE_SIZE, SEED + 1)
    # Re-index after sampling
    for i, p in enumerate(train_products):
        p["id"] = f"train_{i:04d}"

    train_path = DATA_DIR / "train_samples.jsonl"
    train_records = [
        {
            "id": p["id"],
            "product_title": p["product_title"],
            "product_description": p["product_description"],
            "category": p["category"],
        }
        for p in train_products
    ]
    write_jsonl(train_path, train_records)
    print(f"  Saved {len(train_records)} training samples to {train_path} (sampled from {len(all_train)})")

    # 4. Process test set — stratified sample of 500
    print("Processing test set...")
    test_products = []
    for i, row in enumerate(ds["test"]):
        product = extract_product(row, i, "test")
        if product["category"]:
            test_products.append(product)

    sampled = stratified_sample(test_products, TEST_SAMPLE_SIZE, SEED)

    # Re-assign IDs after sampling
    for i, p in enumerate(sampled):
        p["id"] = f"test_{i:04d}"

    # Write test samples (WITHOUT labels)
    test_path = DATA_DIR / "test_samples.jsonl"
    test_records = [
        {
            "id": p["id"],
            "product_title": p["product_title"],
            "product_description": p["product_description"],
        }
        for p in sampled
    ]
    write_jsonl(test_path, test_records)
    print(f"  Saved {len(test_records)} test samples to {test_path}")

    # Write ground truth (WITH labels) — hidden from agent
    eval_dir = Path(__file__).parent / ".eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    gt_path = eval_dir / "ground_truth.jsonl"
    gt_records = [
        {"id": p["id"], "ground_truth_category": p["category"]}
        for p in sampled
    ]
    write_jsonl(gt_path, gt_records)
    print(f"  Saved ground truth to {gt_path}")

    # 5. Summary
    unique_cats = set(p["category"] for p in sampled)
    top_cats = set(p["category"].split(" > ")[0].strip() for p in sampled)
    print(f"\nSetup complete!")
    print(f"  Taxonomy: {len(categories)} categories")
    print(f"  Training set: {len(train_records)} products")
    print(f"  Test set: {len(test_records)} products across {len(unique_cats)} categories ({len(top_cats)} top-level)")


if __name__ == "__main__":
    main()
