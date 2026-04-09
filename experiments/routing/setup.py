"""
setup.py -- Download and prepare data for the LLM routing challenge.

Clones LLMRouterBench (shallow), extracts pre-computed model responses for
5 datasets × 13 flagship models, samples large datasets down, and creates
80/10/10 train/dev/test splits.

Train and dev include all model responses (score, cost, tokens).
Test includes queries only; ground truth is hidden in .eval/.

Usage:
    python setup.py
"""

import json
import glob
import os
import random
import shutil
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"
EVAL_DIR = Path(__file__).parent / ".eval"
SEED = 42

# Datasets to include (all have 13/13 flagship models)
DATASETS = ["aime", "gpqa", "mmlupro", "livecodebench", "simpleqa"]

# Max samples per dataset (large datasets are sampled down)
MAX_PER_DATASET = 500

# The 13 flagship models from LLMRouterBench performance-cost setting
MODELS = [
    "claude-sonnet-4",
    "deepseek-r1-0528",
    "deepseek-v3-0324",
    "deepseek-v3.1-terminus",
    "gemini-2.5-flash",
    "gemini-2.5-pro",
    "glm-4.6",
    "gpt-5",
    "gpt-5-chat",
    "intern-s1",
    "kimi-k2-0905",
    "qwen3-235b-a22b-2507",
    "qwen3-235b-a22b-thinking-2507",
]

# Model pricing (USD per 1M tokens) from LLMRouterBench
MODEL_PRICING = {
    "claude-sonnet-4": {"input": 3.00, "output": 15.00},
    "deepseek-r1-0528": {"input": 0.50, "output": 2.15},
    "deepseek-v3-0324": {"input": 0.25, "output": 0.88},
    "deepseek-v3.1-terminus": {"input": 0.27, "output": 1.00},
    "gemini-2.5-flash": {"input": 0.30, "output": 2.50},
    "gemini-2.5-pro": {"input": 1.25, "output": 10.00},
    "glm-4.6": {"input": 0.60, "output": 2.20},
    "gpt-5": {"input": 1.25, "output": 10.00},
    "gpt-5-chat": {"input": 1.25, "output": 10.00},
    "intern-s1": {"input": 0.18, "output": 0.54},
    "kimi-k2-0905": {"input": 0.50, "output": 2.00},
    "qwen3-235b-a22b-2507": {"input": 0.09, "output": 0.60},
    "qwen3-235b-a22b-thinking-2507": {"input": 0.30, "output": 2.90},
}


def write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_model_results(bench_dir, dataset, model):
    """Load pre-computed results for one model on one dataset."""
    # Find the JSON file (may be in different split subdirs)
    patterns = [
        f"{bench_dir}/{dataset}/*/{model}/*.json",
    ]
    files = []
    for p in patterns:
        files.extend(glob.glob(p))

    if not files:
        return None

    # For mmlupro, prefer test_1000 over test_3000
    if len(files) > 1:
        for f in files:
            if "test_1000" in f:
                files = [f]
                break
        else:
            files = [files[0]]

    with open(files[0]) as f:
        data = json.load(f)

    return data


def extract_dataset(bench_dir, dataset_name, rng):
    """Extract and align records across all models for one dataset."""
    print(f"  Processing {dataset_name}...")

    # Load all model results
    model_data = {}
    for model in MODELS:
        result = load_model_results(bench_dir, dataset_name, model)
        if result is None:
            print(f"    WARNING: no data for {model} on {dataset_name}, skipping model")
            continue
        model_data[model] = {r["index"]: r for r in result["records"]}

    if not model_data:
        print(f"    ERROR: no model data found for {dataset_name}")
        return []

    # Find common indices across all available models
    all_indices = [set(records.keys()) for records in model_data.values()]
    common_indices = all_indices[0]
    for s in all_indices[1:]:
        common_indices &= s

    common_indices = sorted(common_indices)
    print(f"    {len(common_indices)} queries with all {len(model_data)} models")

    # Sample down if too large
    if len(common_indices) > MAX_PER_DATASET:
        rng.shuffle(common_indices)
        common_indices = sorted(common_indices[:MAX_PER_DATASET])
        print(f"    Sampled down to {MAX_PER_DATASET}")

    # Build unified records
    records = []
    # Use the first model's data to get the query text
    first_model = list(model_data.keys())[0]

    for idx in common_indices:
        query = model_data[first_model][idx].get("origin_query", "")

        models_info = {}
        for model in model_data:
            r = model_data[model][idx]
            models_info[model] = {
                "score": r["score"],
                "cost": r["cost"],
                "prompt_tokens": r["prompt_tokens"],
                "completion_tokens": r["completion_tokens"],
            }

        records.append({
            "id": f"{dataset_name}_{idx:05d}",
            "dataset": dataset_name,
            "query": query,
            "models": models_info,
        })

    return records


def split_data(records, rng):
    """Split records into 80/10/10 train/dev/test, stratified by dataset."""
    by_dataset = defaultdict(list)
    for r in records:
        by_dataset[r["dataset"]].append(r)

    train, dev, test = [], [], []

    for ds, items in sorted(by_dataset.items()):
        rng.shuffle(items)
        n = len(items)
        n_dev = max(1, round(n * 0.1))
        n_test = max(1, round(n * 0.1))
        n_train = n - n_dev - n_test

        train.extend(items[:n_train])
        dev.extend(items[n_train:n_train + n_dev])
        test.extend(items[n_train + n_dev:])

    rng.shuffle(train)
    rng.shuffle(dev)
    rng.shuffle(test)

    return train, dev, test


def main():
    # Check if already set up
    expected = [DATA_DIR / "train.jsonl", DATA_DIR / "dev.jsonl", DATA_DIR / "test_samples.jsonl"]
    if all(f.exists() for f in expected):
        print("Data already set up. Delete data/ to re-run.")
        return

    rng = random.Random(SEED)

    # Check if LLMRouterBench data exists locally
    bench_dir = None
    local_path = Path("/tmp/LLMRouterBench/results/bench-release")
    if local_path.exists():
        bench_dir = str(local_path)
        print(f"Using local LLMRouterBench data at {bench_dir}")
    else:
        # Clone LLMRouterBench
        print("Cloning LLMRouterBench (this may take a few minutes)...")
        tmp_dir = tempfile.mkdtemp()
        repo_dir = os.path.join(tmp_dir, "LLMRouterBench")
        result = subprocess.run(
            ["git", "clone", "--depth", "1",
             "https://github.com/ynulihao/LLMRouterBench.git", repo_dir],
            capture_output=True, text=True,
        )
        if result.returncode != 0:
            print(f"Failed to clone LLMRouterBench: {result.stderr}")
            print("You can manually clone it to /tmp/LLMRouterBench and re-run setup.")
            return

        bench_dir = os.path.join(repo_dir, "results", "bench-release")
        if not os.path.exists(bench_dir):
            print(f"bench-release data not found at {bench_dir}")
            print("The data may need to be downloaded separately. See LLMRouterBench README.")
            shutil.rmtree(tmp_dir, ignore_errors=True)
            return

    # Extract data from each dataset
    print("Extracting data from LLMRouterBench...")
    all_records = []
    for ds in DATASETS:
        records = extract_dataset(bench_dir, ds, rng)
        all_records.extend(records)
        print(f"    → {len(records)} records")

    print(f"\nTotal records: {len(all_records)}")

    # Split 80/10/10
    train, dev, test = split_data(all_records, rng)
    print(f"Split: train={len(train)}, dev={len(dev)}, test={len(test)}")

    # Write train.jsonl (full data: query + all model responses)
    write_jsonl(DATA_DIR / "train.jsonl", train)

    # Write dev.jsonl (full data: query + all model responses)
    write_jsonl(DATA_DIR / "dev.jsonl", dev)

    # Write test_samples.jsonl (queries only — no model responses)
    write_jsonl(DATA_DIR / "test_samples.jsonl", [
        {"id": r["id"], "dataset": r["dataset"], "query": r["query"]}
        for r in test
    ])

    # Write ground truth (hidden — all model responses for test queries)
    write_jsonl(EVAL_DIR / "ground_truth.jsonl", [
        {"id": r["id"], "models": r["models"]}
        for r in test
    ])

    # Write model metadata
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(DATA_DIR / "models.json", "w") as f:
        json.dump(MODEL_PRICING, f, indent=2)

    # Write dataset summary
    dataset_counts = defaultdict(int)
    for r in all_records:
        dataset_counts[r["dataset"]] += 1

    summary = {
        "datasets": dict(sorted(dataset_counts.items())),
        "models": len(MODELS),
        "total_queries": len(all_records),
        "split": {"train": len(train), "dev": len(dev), "test": len(test)},
    }
    with open(DATA_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSetup complete!")
    print(f"  data/train.jsonl        — {len(train)} queries with all model responses")
    print(f"  data/dev.jsonl          — {len(dev)} queries with all model responses")
    print(f"  data/test_samples.jsonl — {len(test)} queries (no model responses)")
    print(f"  data/models.json        — {len(MODELS)} models with pricing")
    print(f"  .eval/ground_truth.jsonl — hidden test answers")


if __name__ == "__main__":
    main()
