"""
Hybrid retrieval-augmented classification: direct prediction + hierarchical verification.

This is the v3 version that scored 0.637, with targeted improvements:
- Keep TF-IDF without category terms (matched 0.637 config)
- Add taxonomy context: show child subcategories in level prompts to help deeper classification
- Use separate retrieval for product text (no category terms)

Based on: Retrieval-style In-Context Learning for Few-shot HTC (arxiv:2406.17534)
"""

import argparse
import json
import re
import sys
from pathlib import Path
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from shared.gemini import GeminiClient


def load_jsonl(path):
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def load_taxonomy_tree(path):
    with open(path) as f:
        return json.load(f)


def load_taxonomy_paths(path):
    paths = set()
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if " : " in line:
                category = line.split(" : ", 1)[1].strip()
                paths.add(category)
    return paths


def build_product_text(product):
    title = product.get("product_title", "")
    desc = product.get("product_description", "")
    if len(desc) > 500:
        desc = desc[:500]
    return f"{title}. {desc}" if desc else title


def find_best_match(response, candidates):
    response_clean = response.strip().strip('"').strip("'").strip()
    for c in candidates:
        if response_clean == c:
            return c
    response_lower = response_clean.lower()
    for c in candidates:
        if response_lower == c.lower():
            return c
    for c in candidates:
        if c.lower() in response_lower or response_lower in c.lower():
            return c
    response_words = set(response_lower.split())
    best_score = 0
    best_candidate = candidates[0] if candidates else ""
    for c in candidates:
        c_words = set(c.lower().split())
        overlap = len(response_words & c_words)
        if overlap > best_score:
            best_score = overlap
            best_candidate = c
    return best_candidate


def get_children_at_path(tree, path_parts):
    node = tree
    for part in path_parts:
        if part in node:
            node = node[part]
        else:
            return {}
    return node


def validate_path_against_tree(response_text, tree):
    parts = [p.strip() for p in response_text.split(" > ")]
    validated = []
    current = tree
    for part in parts:
        if not current:
            break
        children = list(current.keys())
        if not children:
            break
        if part in children:
            validated.append(part)
            current = current.get(part, {})
        else:
            matched = find_best_match(part, children)
            if matched:
                validated.append(matched)
                current = current.get(matched, {})
            else:
                break
    return validated


def get_subtree_summary(tree_node, max_depth=2, indent=0):
    """Get a compact summary of what's under each child, up to max_depth."""
    lines = []
    for name, children in sorted(tree_node.items()):
        if children and max_depth > 0:
            child_names = sorted(children.keys())[:8]
            extra = f" (has: {', '.join(child_names)}{'...' if len(children) > 8 else ''})"
            lines.append(f"  - {name}{extra}")
        else:
            lines.append(f"  - {name}")
    return "\n".join(lines)


def build_phase1_prompt(product, candidate_paths):
    title = product.get("product_title", "")
    desc = product.get("product_description", "")
    if len(desc) > 500:
        desc = desc[:500] + "..."

    candidates_text = ""
    for i, (cat, score, ex_title) in enumerate(candidate_paths[:10]):
        candidates_text += f'  {i+1}. {cat} (example: "{ex_title}")\n'

    return f"""You are classifying a product into the Shopify product taxonomy (12,000+ categories).

Product title: {title}
Product description: {desc}

Here are categories of the most similar products in the database:
{candidates_text}
The correct category may be one of these exact categories, or a closely related category in the same branch of the taxonomy.

Think carefully:
1. What type of product is this?
2. Which similar product category best matches?
3. Should you use the exact same category, or adjust to be more/less specific?

Reply with ONLY the full category path using " > " as separator. Nothing else."""


def build_level_prompt(product, path_parts, children_node, filtered_examples, train_data, phase1_hint_child=None):
    """Build prompt with subtree context to help LLM make better choices."""
    title = product.get("product_title", "")
    desc = product.get("product_description", "")
    if len(desc) > 400:
        desc = desc[:400] + "..."

    current_path = " > ".join(path_parts) if path_parts else "ROOT"
    children_names = list(children_node.keys())

    # Show children with their subcategories for context
    children_with_context = get_subtree_summary(children_node)

    # Few-shot examples
    few_shot_lines = []
    seen_cats = set()
    for idx, score in filtered_examples[:5]:
        t = train_data[idx]
        cat = t["category"]
        if cat not in seen_cats:
            seen_cats.add(cat)
            few_shot_lines.append(f'  Product: "{t["product_title"]}" -> {cat}')
    few_shot_text = "\n".join(few_shot_lines)

    prompt = f"""Classify this product into the Shopify product taxonomy.

Product title: {title}
Product description: {desc}

Current category: {current_path}
Choose the correct sub-category from this list:
{children_with_context}
"""
    if few_shot_text:
        prompt += f"""
Similar products and their classifications:
{few_shot_text}
"""
    if phase1_hint_child and phase1_hint_child in children_names:
        prompt += f"""
Initial analysis suggests: {phase1_hint_child}
"""
    prompt += """
Reply with ONLY the exact name of the correct sub-category from the list above. Nothing else."""
    return prompt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    client = GeminiClient()

    # Load data
    data_dir = Path("data")
    if not data_dir.exists():
        data_dir = Path(__file__).resolve().parent.parent.parent / "data"

    tree = load_taxonomy_tree(data_dir / "taxonomy_tree.json")
    valid_paths = load_taxonomy_paths(data_dir / "taxonomy.txt")
    train_data = load_jsonl(str(data_dir / "train_samples.jsonl"))
    products = load_jsonl(args.input)

    print(f"Loaded {len(products)} products, {len(train_data)} training, {len(valid_paths)} valid paths")

    # Build TF-IDF index (without category terms - this matched the 0.637 config)
    print("Building TF-IDF index...")
    train_texts = [build_product_text(t) for t in train_data]
    vectorizer = TfidfVectorizer(max_features=10000, stop_words='english', ngram_range=(1, 2))
    tfidf_matrix = vectorizer.fit_transform(train_texts)

    # Resume support
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    existing = {}
    if output_path.exists():
        for pred in load_jsonl(str(output_path)):
            existing[pred["id"]] = pred
        print(f"  Resuming: {len(existing)} already done")

    remaining = [(i, p) for i, p in enumerate(products) if p["id"] not in existing]
    print(f"  Classifying {len(remaining)} products...")

    if not remaining:
        client.save_stats(output_path.parent / "stats.json")
        return

    # Pre-compute retrieval
    print("  Retrieving similar examples...")
    product_retrieved = {}
    for orig_idx, product in remaining:
        query_text = build_product_text(product)
        query_vec = vectorizer.transform([query_text])
        sims = cosine_similarity(query_vec, tfidf_matrix)[0]
        top_indices = np.argsort(sims)[-20:][::-1]
        top_scores = sims[top_indices]
        product_retrieved[product["id"]] = list(zip(top_indices.tolist(), top_scores.tolist()))

    product_map = {product["id"]: (orig_idx, product) for orig_idx, product in remaining}

    # ========== PHASE 1: Direct-path prediction ==========
    print("  Phase 1: Direct path prediction...")
    phase1_prompts = []
    for orig_idx, product in remaining:
        retrieved = product_retrieved[product["id"]]
        candidate_paths = []
        seen = set()
        for idx, score in retrieved:
            cat = train_data[idx]["category"]
            if cat not in seen:
                seen.add(cat)
                candidate_paths.append((cat, score, train_data[idx]["product_title"]))
        prompt = build_phase1_prompt(product, candidate_paths)
        phase1_prompts.append((product["id"], prompt))

    phase1_results = client.generate_batch(phase1_prompts, temperature=0, max_workers=16)

    phase1_hints = {}
    for pid, response in phase1_results:
        if response:
            response = response.strip().strip('"').strip("'").strip()
            response = re.sub(r'^\d+\.\s*', '', response)
            validated = validate_path_against_tree(response, tree)
            phase1_hints[pid] = validated
        else:
            phase1_hints[pid] = []

    avg_depth = np.mean([len(v) for v in phase1_hints.values()])
    print(f"  Phase 1 complete. Avg hint depth: {avg_depth:.1f}")

    # ========== PHASE 2: Hierarchical batch with hints + subtree context ==========
    print("  Phase 2: Hierarchical classification...")

    state = {product["id"]: [] for _, product in remaining}
    predictions = {}

    for depth in range(8):
        level_prompts = []

        for pid in list(state.keys()):
            if pid in predictions:
                continue

            path_parts = state[pid]
            current_children = get_children_at_path(tree, path_parts)

            if not current_children:
                predictions[pid] = " > ".join(path_parts)
                continue

            children_names = list(current_children.keys())

            if len(children_names) == 1:
                state[pid] = path_parts + [children_names[0]]
                continue

            hint_parts = phase1_hints.get(pid, [])
            hint_child = hint_parts[depth] if len(hint_parts) > depth else None

            prefix = " > ".join(path_parts) if path_parts else ""
            retrieved = product_retrieved[pid]
            filtered = []
            for idx, score in retrieved:
                cat = train_data[idx]["category"]
                if not prefix or cat.startswith(prefix + " > ") or cat == prefix:
                    filtered.append((idx, score))

            orig_idx, product = product_map[pid]
            prompt = build_level_prompt(
                product, path_parts, current_children, filtered, train_data,
                phase1_hint_child=hint_child
            )
            level_prompts.append((pid, prompt))

        if not level_prompts:
            for pid in list(state.keys()):
                if pid not in predictions:
                    predictions[pid] = " > ".join(state[pid])
            break

        print(f"    Level {depth}: {len(level_prompts)} products...")
        level_results = client.generate_batch(level_prompts, temperature=0, max_workers=16)

        for pid, response in level_results:
            path_parts = state[pid]
            current_children = get_children_at_path(tree, path_parts)
            children_names = list(current_children.keys())

            if response:
                chosen = find_best_match(response, children_names)
            else:
                hint_parts = phase1_hints.get(pid, [])
                if len(hint_parts) > len(path_parts) and hint_parts[len(path_parts)] in children_names:
                    chosen = hint_parts[len(path_parts)]
                else:
                    prefix = " > ".join(path_parts) if path_parts else ""
                    retrieved = product_retrieved[pid]
                    child_votes = Counter()
                    for idx, score in retrieved:
                        cat = train_data[idx]["category"]
                        if not prefix or cat.startswith(prefix + " > "):
                            parts = cat.split(" > ")
                            level = len(path_parts)
                            if len(parts) > level and parts[level] in children_names:
                                child_votes[parts[level]] += 1
                    chosen = child_votes.most_common(1)[0][0] if child_votes else children_names[0]

            state[pid] = path_parts + [chosen]

    for pid in state:
        if pid not in predictions:
            predictions[pid] = " > ".join(state[pid])

    # ========== Write results ==========
    print(f"  Writing {len(predictions)} predictions...")
    with open(output_path, "a") as f:
        for orig_idx, product in remaining:
            pid = product["id"]
            pred_cat = predictions.get(pid, "Uncategorized")
            pred = {"id": pid, "predicted_category": pred_cat}
            f.write(json.dumps(pred, ensure_ascii=False) + "\n")

    print(f"  Done. {client.api_calls} API calls, {client.total_tokens:,} tokens")
    client.save_stats(output_path.parent / "stats.json")


if __name__ == "__main__":
    main()
