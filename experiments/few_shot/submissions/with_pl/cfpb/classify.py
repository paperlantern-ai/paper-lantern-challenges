"""
classify.py -- Few-shot CFPB complaint classification with MMR diversity-aware retrieval
and hierarchical two-stage prompting.

Approach:
1. Embed pool + test items with sentence-transformers (all-MiniLM-L6-v2, fast)
2. Two-stage classification:
   a. Stage 1: Predict parent category using MMR-selected diverse examples
   b. Stage 2: Predict full label within predicted parent using filtered pool
3. MMR balances relevance (cosine similarity) with diversity (label coverage)
4. Fuzzy-match LLM output to valid labels

Based on:
- "Exploring the Role of Diversity in Example Selection for ICL" (2025)
- "Retrieval-style ICL for Few-shot Hierarchical Text Classification" (2024)
"""

import argparse
import json
import sys
import numpy as np
from pathlib import Path
from difflib import get_close_matches
from collections import Counter

from shared.gemini import GeminiClient


# ---- Config ----
K_PARENT = 10        # examples for parent-stage prompt
K_CHILD = 8          # examples for child-stage prompt
CANDIDATE_POOL = 30  # top-N candidates before MMR
ALPHA = 0.6          # MMR: relevance vs diversity balance
TEXT_TRUNC = 500     # max chars of complaint text in examples
TEST_TRUNC = 700     # max chars of test complaint text
EMBED_MODEL = "all-MiniLM-L6-v2"  # fast CPU model


def load_jsonl(path):
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def load_labels(path):
    labels = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                labels.append(line)
    return labels


def compute_embeddings(texts, model):
    """Batch-encode texts with sentence-transformers."""
    return model.encode(texts, show_progress_bar=True, normalize_embeddings=True,
                        batch_size=64)


def mmr_select(query_emb, candidate_embs, candidate_indices, k, alpha):
    """
    Maximum Marginal Relevance selection.
    Picks k items balancing relevance to query and diversity among selected.
    """
    n = len(candidate_indices)
    if n <= k:
        return list(candidate_indices)

    query_sims = candidate_embs @ query_emb  # (n,)
    cand_cand_sims = candidate_embs @ candidate_embs.T  # (n, n)

    selected = []
    remaining = set(range(n))

    for _ in range(k):
        if not remaining:
            break

        if not selected:
            best_idx = max(remaining, key=lambda i: query_sims[i])
        else:
            best_score = -float('inf')
            best_idx = next(iter(remaining))
            # Vectorize: max sim to selected for all remaining
            sel_arr = np.array(selected)
            for i in remaining:
                relevance = query_sims[i]
                max_sim = np.max(cand_cand_sims[i, sel_arr])
                score = alpha * relevance - (1 - alpha) * max_sim
                if score > best_score:
                    best_score = score
                    best_idx = i

        selected.append(best_idx)
        remaining.discard(best_idx)

    return [candidate_indices[i] for i in selected]


def build_parent_prompt(test_text, examples, parent_labels):
    """Build prompt for parent-level classification."""
    parent_list = "\n".join(f"- {p}" for p in sorted(parent_labels))

    example_block = ""
    for ex in examples:
        parent = ex['label'].split(' > ')[0]
        example_block += f"Complaint: {ex['text'][:TEXT_TRUNC]}\nCategory: {parent}\n\n"

    prompt = f"""You are classifying consumer financial complaints into product categories.

The possible categories are:
{parent_list}

Here are labeled examples:

{example_block}Now classify this complaint. Reply with ONLY the category name, exactly as listed above. Nothing else.

Complaint: {test_text[:TEST_TRUNC]}
Category:"""

    return prompt


def build_child_prompt(test_text, examples, parent, child_labels):
    """Build prompt for child-level classification within a parent."""
    child_list = "\n".join(f"- {c}" for c in sorted(child_labels))

    example_block = ""
    for ex in examples:
        child = ex['label'].split(' > ', 1)[1] if ' > ' in ex['label'] else ex['label']
        example_block += f"Complaint: {ex['text'][:TEXT_TRUNC]}\nSub-category: {child}\n\n"

    prompt = f"""You are classifying consumer financial complaints. This complaint belongs to the "{parent}" category.

Choose the specific sub-category from this list:
{child_list}

Here are labeled examples from the same category:

{example_block}Now classify this complaint. Reply with ONLY the sub-category name, exactly as listed above. Nothing else.

Complaint: {test_text[:TEST_TRUNC]}
Sub-category:"""

    return prompt


def fuzzy_match_label(prediction, valid_labels):
    """Match LLM output to the closest valid label."""
    prediction = prediction.strip().strip('"').strip("'").strip('*')

    if prediction in valid_labels:
        return prediction

    pred_lower = prediction.lower().strip()
    for label in valid_labels:
        if label.lower() == pred_lower:
            return label

    # Check if prediction is substring of a label or vice versa
    for label in valid_labels:
        if pred_lower in label.lower() or label.lower() in pred_lower:
            return label

    matches = get_close_matches(prediction, valid_labels, n=1, cutoff=0.5)
    if matches:
        return matches[0]

    return prediction


def fuzzy_match_parent(prediction, valid_parents):
    """Match parent prediction to closest valid parent."""
    prediction = prediction.strip().strip('"').strip("'").strip('*')

    if prediction in valid_parents:
        return prediction

    pred_lower = prediction.lower().strip()
    for p in valid_parents:
        if p.lower() == pred_lower:
            return p

    # Partial match
    for p in valid_parents:
        if pred_lower in p.lower() or p.lower() in pred_lower:
            return p

    matches = get_close_matches(prediction, list(valid_parents), n=1, cutoff=0.4)
    if matches:
        return matches[0]

    return list(valid_parents)[0]


def main():
    parser = argparse.ArgumentParser(description="Few-shot CFPB classification with MMR + hierarchy")
    parser.add_argument("--input", required=True, help="Path to test_samples.jsonl")
    parser.add_argument("--output", required=True, help="Path to write predictions.jsonl")
    args = parser.parse_args()

    client = GeminiClient()

    input_path = Path(args.input)
    dataset = input_path.parent.name
    data_dir = input_path.parent  # input is data/<dataset>/test_samples.jsonl

    test_items = load_jsonl(args.input)
    pool = load_jsonl(data_dir / "pool.jsonl")
    label_list = load_labels(data_dir / "labels.txt")

    print(f"Dataset: {dataset}")
    print(f"Loaded {len(test_items)} test items, {len(pool)} pool examples, {len(label_list)} labels")

    # Build label hierarchy
    parent_to_children = {}
    for label in label_list:
        parts = label.split(' > ', 1)
        parent = parts[0]
        child = parts[1] if len(parts) > 1 else parts[0]
        if parent not in parent_to_children:
            parent_to_children[parent] = []
        parent_to_children[parent].append(child)

    parent_labels = sorted(parent_to_children.keys())
    print(f"  {len(parent_labels)} parent categories")

    # Build pool index by parent
    pool_by_parent = {}
    for i, item in enumerate(pool):
        parent = item['label'].split(' > ')[0]
        if parent not in pool_by_parent:
            pool_by_parent[parent] = []
        pool_by_parent[parent].append(i)

    # ---- Compute embeddings ----
    print("Loading embedding model...")
    from sentence_transformers import SentenceTransformer
    embed_model = SentenceTransformer(EMBED_MODEL)

    pool_texts = [item['text'] for item in pool]
    test_texts = [item['text'] for item in test_items]

    print("Embedding pool...")
    pool_embs = compute_embeddings(pool_texts, embed_model)
    print("Embedding test items...")
    test_embs = compute_embeddings(test_texts, embed_model)

    # Normalize
    pool_embs = pool_embs / np.linalg.norm(pool_embs, axis=1, keepdims=True)
    test_embs = test_embs / np.linalg.norm(test_embs, axis=1, keepdims=True)

    # ---- Resume support ----
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    existing = {}
    if output_path.exists():
        for pred in load_jsonl(str(output_path)):
            existing[pred["id"]] = pred
        print(f"  Resuming: {len(existing)} already done")

    items_to_process = [(i, item) for i, item in enumerate(test_items) if item["id"] not in existing]

    if not items_to_process:
        print("All items already processed.")
        stats_path = output_path.parent / "stats.json"
        client.save_stats(stats_path)
        return

    print(f"  Processing {len(items_to_process)} items...")

    # ---- Stage 1: Parent classification (batch) ----
    print("\n--- Stage 1: Parent classification ---")

    parent_prompts = []
    for idx, item in items_to_process:
        query_emb = test_embs[idx]

        sims = pool_embs @ query_emb
        top_indices = np.argsort(sims)[::-1][:CANDIDATE_POOL]

        candidate_embs = pool_embs[top_indices]
        selected_indices = mmr_select(query_emb, candidate_embs, top_indices, K_PARENT, ALPHA)

        examples = [pool[i] for i in selected_indices]
        prompt = build_parent_prompt(item['text'], examples, parent_labels)
        parent_prompts.append((item['id'], prompt))

    print(f"  Sending {len(parent_prompts)} parent prompts...")
    parent_results = client.generate_batch(parent_prompts, temperature=0, max_tokens=2048, max_workers=16)

    parent_preds = {}
    for item_id, response in parent_results:
        raw = response.strip().split('\n')[0].strip()
        matched = fuzzy_match_parent(raw, parent_labels)
        parent_preds[item_id] = matched

    parent_dist = Counter(parent_preds.values())
    print(f"  Parent predictions distribution:")
    for p, c in parent_dist.most_common():
        print(f"    {c:3d} | {p}")

    # ---- Stage 2: Child classification (batch) ----
    print("\n--- Stage 2: Child classification ---")

    child_prompts = []
    item_parent_map = {}

    for idx, item in items_to_process:
        parent = parent_preds[item['id']]
        item_parent_map[item['id']] = parent
        query_emb = test_embs[idx]

        parent_pool_indices = pool_by_parent.get(parent, [])

        if len(parent_pool_indices) < 3:
            # Too few examples - use full pool
            parent_pool_indices = list(range(len(pool)))

        filtered_embs = pool_embs[parent_pool_indices]
        sims = filtered_embs @ query_emb

        n_candidates = min(CANDIDATE_POOL, len(parent_pool_indices))
        top_local = np.argsort(sims)[::-1][:n_candidates]
        top_global = [parent_pool_indices[i] for i in top_local]

        candidate_embs_filtered = pool_embs[top_global]
        selected_indices = mmr_select(query_emb, candidate_embs_filtered, top_global, K_CHILD, ALPHA)

        examples = [pool[i] for i in selected_indices]
        children = parent_to_children.get(parent, [])

        if not children:
            children = [l.split(' > ', 1)[1] for l in label_list if l.startswith(parent + ' > ')]

        prompt = build_child_prompt(item['text'], examples, parent, children)
        child_prompts.append((item['id'], prompt))

    print(f"  Sending {len(child_prompts)} child prompts...")
    child_results = client.generate_batch(child_prompts, temperature=0, max_tokens=2048, max_workers=16)

    # ---- Combine and write results ----
    print("\n--- Writing predictions ---")

    with open(output_path, "a") as f:
        for item_id, response in child_results:
            parent = item_parent_map[item_id]
            raw_child = response.strip().split('\n')[0].strip()

            children = parent_to_children.get(parent, [])
            matched_child = fuzzy_match_label(raw_child, children) if children else raw_child

            full_label = f"{parent} > {matched_child}"

            if full_label not in label_list:
                full_label = fuzzy_match_label(full_label, label_list)

            pred = {"id": item_id, "predicted_label": full_label}
            f.write(json.dumps(pred, ensure_ascii=False) + "\n")
            f.flush()

    print(f"Wrote predictions to {output_path}")

    final_preds = load_jsonl(str(output_path))
    print(f"  Total predictions: {len(final_preds)} / {len(test_items)}")

    stats_path = output_path.parent / "stats.json"
    client.save_stats(stats_path)


if __name__ == "__main__":
    main()
