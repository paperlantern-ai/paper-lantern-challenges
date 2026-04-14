"""
LLM Router: Embedding-enhanced per-dataset routing with kNN confidence scoring.

Strategy overview:
1. Per-dataset routing table optimized on all labeled data (train+dev, 1582 samples)
2. For each test query, compute sentence-transformer embedding similarity to training data
3. Use kNN neighbor voting among top-2 candidate models per dataset
4. Only override the default model when kNN margin exceeds a conservative threshold

The routing table was selected by cross-validation across 100 random 80/20 splits
of all labeled data. gpt-5 dominates for all reasoning-heavy datasets; gemini-2.5-pro
is best for simpleqa (factual recall). The kNN component uses cosine similarity on
all-MiniLM-L6-v2 embeddings to identify queries where the secondary model is likely
better than the primary.

References:
- CARGO: Confidence-Aware Routing of LLMs (2025, arxiv:2509.14899)
- Large Language Model Routing with Benchmark Datasets (2023, arxiv:2309.15789)

Usage:
    python route.py --input data/test_samples.jsonl --output submissions/with_pl/predictions.jsonl
"""

import argparse
import json
import numpy as np
from pathlib import Path

# Data dir is always at experiments/llm_routing/data/
DATA_DIR = Path(__file__).resolve().parent
while DATA_DIR.name != "llm_routing" and DATA_DIR != DATA_DIR.parent:
    DATA_DIR = DATA_DIR.parent
DATA_DIR = DATA_DIR / "data"

# Per-dataset routing table, optimized on train+dev (1582 samples)
# Selected via cross-validation: most frequently chosen model across 100 random splits
ROUTING_TABLE = {
    "aime": "gpt-5",                # 88.9% on all data, chosen 81/100 splits
    "gpqa": "gemini-2.5-pro",       # 83.7% on all data, chosen 60/100 splits (tied with gpt-5)
    "livecodebench": "gpt-5",       # 86.0% on all data, chosen 100/100 splits
    "mmlupro": "gpt-5",             # 86.7% on all data, chosen 92/100 splits
    "simpleqa": "gemini-2.5-pro",   # 54.2% on all data, chosen 66/100 splits
}

# Secondary model per dataset (for kNN tiebreaking)
SECONDARY_MODEL = {
    "aime": "qwen3-235b-a22b-thinking-2507",
    "gpqa": "gpt-5",
    "livecodebench": "deepseek-r1-0528",
    "mmlupro": "deepseek-v3.1-terminus",
    "simpleqa": "qwen3-235b-a22b-2507",
}

# kNN parameters (tuned via LOO cross-validation on train)
KNN_K = 7
KNN_SWITCH_MARGIN = 0.15  # Only switch to secondary if kNN margin exceeds this

DEFAULT_MODEL = "gpt-5"


def load_jsonl(path):
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to test_samples.jsonl")
    parser.add_argument("--output", required=True, help="Path to write predictions.jsonl")
    args = parser.parse_args()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Resume support: skip already-predicted IDs
    done_ids = set()
    if output_path.exists():
        with open(output_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    done_ids.add(json.loads(line)["id"])

    # Load test queries
    test_items = load_jsonl(args.input)
    remaining = [item for item in test_items if item["id"] not in done_ids]

    if not remaining:
        print(f"All {len(test_items)} predictions already done.")
        return

    # Load training data for kNN
    train_data = load_jsonl(DATA_DIR / "train.jsonl")
    dev_data = load_jsonl(DATA_DIR / "dev.jsonl")
    all_labeled = train_data + dev_data

    # Compute embeddings for kNN routing
    print("Loading sentence-transformer model...")
    try:
        from sentence_transformers import SentenceTransformer
        from sklearn.neighbors import NearestNeighbors

        st_model = SentenceTransformer("all-MiniLM-L6-v2")

        # Build per-dataset kNN indices
        datasets = sorted(set(r["dataset"] for r in all_labeled))
        ds_indices = {}
        ds_embeddings = {}

        print("Computing training embeddings...")
        all_train_queries = [r["query"] for r in all_labeled]
        all_train_embs = st_model.encode(all_train_queries, show_progress_bar=False, batch_size=64)

        for ds in datasets:
            idx = [i for i, r in enumerate(all_labeled) if r["dataset"] == ds]
            ds_indices[ds] = idx
            ds_embeddings[ds] = all_train_embs[idx]

        # Build kNN models per dataset
        ds_nn = {}
        for ds in datasets:
            k = min(KNN_K, len(ds_indices[ds]))
            nn = NearestNeighbors(n_neighbors=k, metric="cosine")
            nn.fit(ds_embeddings[ds])
            ds_nn[ds] = nn

        # Compute test embeddings
        print("Computing test embeddings...")
        test_queries = [item["query"] for item in remaining]
        test_embs = st_model.encode(test_queries, show_progress_bar=False, batch_size=64)
        use_knn = True
        print("kNN routing enabled.")

    except ImportError:
        print("sentence-transformers not available, using pure table routing.")
        use_knn = False

    # Route each query
    print(f"\nRouting strategy: per-dataset model selection with kNN tiebreaking")
    for ds, model in sorted(ROUTING_TABLE.items()):
        sec = SECONDARY_MODEL.get(ds, "")
        print(f"  {ds:20s} -> {model} (secondary: {sec})")

    new_predictions = 0
    knn_switches = 0

    with open(output_path, "a") as f:
        for idx, item in enumerate(remaining):
            dataset = item.get("dataset", "")
            primary_model = ROUTING_TABLE.get(dataset, DEFAULT_MODEL)
            secondary_model = SECONDARY_MODEL.get(dataset)
            routed_model = primary_model

            # kNN tiebreaking between primary and secondary models
            if use_knn and secondary_model and dataset in ds_nn:
                nn = ds_nn[dataset]
                ds_idx = ds_indices[dataset]

                dists, neighbors = nn.kneighbors(test_embs[idx : idx + 1])

                # Compute weighted accuracy of primary and secondary among neighbors
                total_weight = sum(1.0 / (1.0 + d) for d in dists[0])
                s_primary = sum(
                    all_labeled[ds_idx[n]]["models"][primary_model]["score"]
                    / (1.0 + d)
                    for n, d in zip(neighbors[0], dists[0])
                ) / total_weight

                s_secondary = sum(
                    all_labeled[ds_idx[n]]["models"][secondary_model]["score"]
                    / (1.0 + d)
                    for n, d in zip(neighbors[0], dists[0])
                ) / total_weight

                # Only switch if secondary has a clear margin
                if s_secondary - s_primary > KNN_SWITCH_MARGIN:
                    routed_model = secondary_model
                    knn_switches += 1

            prediction = {
                "id": item["id"],
                "routed_model": routed_model,
            }
            f.write(json.dumps(prediction) + "\n")
            f.flush()
            new_predictions += 1

    print(f"\nWrote {new_predictions} predictions to {output_path}")
    print(f"kNN switches: {knn_switches}/{new_predictions}")
    print(f"Total predictions: {len(done_ids) + new_predictions}")


if __name__ == "__main__":
    main()
