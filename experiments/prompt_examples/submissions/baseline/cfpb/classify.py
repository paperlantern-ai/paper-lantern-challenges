"""
Few-shot classification for CFPB dataset using embedding-based example selection.

Strategy:
1. Embed all pool examples and test items using sentence-transformers
2. For each test item, find the most similar pool examples
3. Select a diverse subset ensuring label coverage among top candidates
4. Construct a few-shot prompt with these examples
"""

import argparse
import json
import numpy as np
from pathlib import Path

from shared.gemini import GeminiClient


K = 8  # number of few-shot examples per test item
TOP_CANDIDATES = 40  # retrieve this many candidates, then diversify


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
    """Compute normalized embeddings for a list of texts."""
    embeddings = model.encode(texts, show_progress_bar=True, batch_size=64,
                              normalize_embeddings=True)
    return embeddings


def select_diverse_examples(pool, similarities, top_k_indices, k):
    """From top candidates, greedily select k examples maximizing label diversity and similarity."""
    candidates = [(idx, similarities[idx]) for idx in top_k_indices]
    # Sort by similarity descending
    candidates.sort(key=lambda x: x[1], reverse=True)

    selected = []
    seen_labels = set()

    # First pass: pick one per unique label from top candidates (highest sim first)
    for idx, sim in candidates:
        label = pool[idx]["label"]
        if label not in seen_labels and len(selected) < k:
            selected.append(idx)
            seen_labels.add(label)

    # Second pass: fill remaining slots with highest similarity candidates
    for idx, sim in candidates:
        if idx not in selected and len(selected) < k:
            selected.append(idx)

    # Re-sort selected by similarity so most relevant is first
    selected.sort(key=lambda idx: similarities[idx], reverse=True)
    return selected[:k]


def build_prompt(test_text, examples, labels):
    """Build a few-shot classification prompt."""
    label_list = "\n".join(f"- {label}" for label in labels)

    example_block = ""
    for ex in examples:
        text_snippet = ex["text"][:400]
        example_block += f"Text: {text_snippet}\nLabel: {ex['label']}\n\n"

    prompt = f"""You are classifying consumer financial complaints into product categories.

Valid labels:
{label_list}

Here are labeled examples:

{example_block}Now classify this text. Respond with ONLY the exact label from the list above, nothing else.

Text: {test_text[:800]}
Label:"""

    return prompt


def main():
    parser = argparse.ArgumentParser(description="Few-shot classification")
    parser.add_argument("--input", required=True, help="Path to test_samples.jsonl")
    parser.add_argument("--output", required=True, help="Path to write predictions.jsonl")
    args = parser.parse_args()

    client = GeminiClient()

    # Infer dataset from input path
    input_path = Path(args.input)
    dataset = input_path.parent.name

    # Load data
    data_dir = Path(__file__).parent.parent.parent.parent / "data" / dataset
    test_items = load_jsonl(args.input)
    pool = load_jsonl(data_dir / "pool.jsonl")
    label_list = load_labels(data_dir / "labels.txt")

    print(f"Dataset: {dataset}")
    print(f"Loaded {len(test_items)} test items, {len(pool)} pool examples, {len(label_list)} labels")

    # Compute embeddings
    print("Loading embedding model...")
    from sentence_transformers import SentenceTransformer
    embed_model = SentenceTransformer("all-MiniLM-L6-v2")

    print("Computing pool embeddings...")
    pool_texts = [ex["text"][:512] for ex in pool]
    pool_embeddings = compute_embeddings(pool_texts, embed_model)

    print("Computing test embeddings...")
    test_texts = [item["text"][:512] for item in test_items]
    test_embeddings = compute_embeddings(test_texts, embed_model)

    # Precompute similarity matrix (test x pool)
    # Both are already normalized, so dot product = cosine similarity
    sim_matrix = np.dot(test_embeddings, pool_embeddings.T)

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

            # Get top candidates by similarity
            sims = sim_matrix[i]
            top_indices = np.argsort(sims)[-TOP_CANDIDATES:][::-1]

            # Select diverse examples from top candidates
            selected_indices = select_diverse_examples(pool, sims, top_indices, K)
            examples = [pool[idx] for idx in selected_indices]

            # Build prompt and classify
            prompt = build_prompt(item["text"], examples, label_list)
            response = client.generate(prompt, temperature=0)

            # Parse response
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
