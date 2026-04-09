"""
Two-stage hierarchical product classification using Gemini Flash 3.

Stage 1: Classify all products into top-level categories (26 options, batched)
Stage 2: For each top-level group, classify into specific subcategories using the full subtree
"""

import argparse
import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path

from google import genai

DATA_DIR = Path(__file__).parent.parent.parent / "data"
MODEL = "gemini-3-flash-preview"


def log(msg):
    print(msg, flush=True)


def load_jsonl(path):
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def load_taxonomy(path):
    categories = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if " : " in line:
                category = line.split(" : ", 1)[1].strip()
                categories.append(category)
    return categories


def get_subtree_categories(node, prefix):
    """Get all full category paths from a subtree node."""
    lines = []
    for k in sorted(node.keys()):
        full_path = f"{prefix} > {k}" if prefix else k
        lines.append(full_path)
        if isinstance(node[k], dict) and node[k]:
            lines.extend(get_subtree_categories(node[k], full_path))
    return lines


def call_gemini(client, prompt, max_retries=8):
    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model=MODEL,
                contents=prompt,
                config={
                    "temperature": 0.0,
                    "max_output_tokens": 8192,
                },
            )
            return response.text or ""
        except Exception as e:
            err = str(e)
            if "429" in err or "resource" in err.lower() or "quota" in err.lower():
                wait = min(2 ** attempt * 2, 120)
                log(f"    Rate limited, waiting {wait}s... (attempt {attempt+1})")
                time.sleep(wait)
            elif attempt < max_retries - 1:
                wait = min(2 ** attempt, 30)
                log(f"    API error: {e}, retrying in {wait}s...")
                time.sleep(wait)
            else:
                raise


def parse_json_lines(response):
    """Parse JSON lines from response, handling markdown fences."""
    results = {}
    if not response:
        return results
    text = response.strip()
    text = re.sub(r'^```(?:json)?\s*\n?', '', text, flags=re.MULTILINE)
    text = re.sub(r'\n?```\s*$', '', text, flags=re.MULTILINE)
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        if line.startswith("{"):
            try:
                obj = json.loads(line)
                pid = obj.get("id", "")
                cat = (obj.get("category") or obj.get("predicted_category")
                       or obj.get("top_level_category", ""))
                if pid and cat:
                    results[pid] = cat.strip()
            except json.JSONDecodeError:
                pass
    return results


def stage1_classify(client, products, top_level_categories, train_data):
    """Classify all products into top-level categories."""
    batch_size = 30
    results = {}
    top_set = set(top_level_categories)
    cat_list = "\n".join(f"- {c}" for c in sorted(top_level_categories))

    # Build few-shot examples from training data
    examples_by_top = defaultdict(list)
    for t in train_data:
        top = t["category"].split(" > ")[0]
        if len(examples_by_top[top]) < 2:
            examples_by_top[top].append(t)

    few_shot_lines = []
    for top_cat in sorted(examples_by_top.keys()):
        for ex in examples_by_top[top_cat][:1]:
            few_shot_lines.append(
                f'  "{ex["product_title"][:60]}" -> {top_cat}'
            )
    few_shot = "\n".join(few_shot_lines)

    for i in range(0, len(products), batch_size):
        batch = products[i:i+batch_size]

        product_lines = []
        for p in batch:
            desc = p["product_description"][:200]
            product_lines.append(f'{p["id"]}: {p["product_title"]} | {desc}')

        prompt = f"""Classify each product into exactly one top-level category.

Categories:
{cat_list}

Examples:
{few_shot}

Products:
{chr(10).join(product_lines)}

Output one JSON per line: {{"id": "test_XXXX", "category": "Exact Top Level Category Name"}}
No markdown, no extra text. Output ONLY the JSON lines."""

        response = call_gemini(client, prompt)
        parsed = parse_json_lines(response)

        for pid, cat in parsed.items():
            if cat in top_set:
                results[pid] = cat
            else:
                for tc in top_level_categories:
                    if tc.lower() == cat.lower():
                        results[pid] = tc
                        break

        log(f"  Stage 1: {min(i+batch_size, len(products))}/{len(products)} "
            f"({len(results)} classified)")

    return results


def stage2_classify(client, products, top_category, taxonomy_tree, train_examples):
    """Classify products into specific categories within a top-level category."""
    if top_category not in taxonomy_tree or not taxonomy_tree[top_category]:
        return {p["id"]: top_category for p in products}

    subtree_cats = [top_category] + get_subtree_categories(
        taxonomy_tree[top_category], top_category
    )
    subtree_set = set(subtree_cats)
    num_cats = len(subtree_cats)

    # Adjust batch size based on subtree size
    if num_cats < 50:
        batch_size = 15
    elif num_cats < 200:
        batch_size = 10
    elif num_cats < 500:
        batch_size = 5
    elif num_cats < 1000:
        batch_size = 3
    else:
        batch_size = 2

    cats_str = "\n".join(subtree_cats)

    # Few-shot examples from training data
    relevant = [e for e in train_examples
                if e["category"].split(" > ")[0] == top_category]
    few_shot = ""
    if relevant:
        # Pick diverse examples (different subcategories)
        seen_l2 = set()
        selected = []
        for e in relevant:
            parts = e["category"].split(" > ")
            l2 = parts[1] if len(parts) > 1 else parts[0]
            if l2 not in seen_l2:
                selected.append(e)
                seen_l2.add(l2)
            if len(selected) >= 8:
                break
        ex_lines = [f'  "{e["product_title"][:80]}" -> {e["category"]}'
                     for e in selected]
        few_shot = "\nExamples:\n" + "\n".join(ex_lines) + "\n"

    results = {}
    for i in range(0, len(products), batch_size):
        batch = products[i:i+batch_size]

        product_lines = []
        for p in batch:
            desc = p["product_description"][:600]
            product_lines.append(f'{p["id"]}: {p["product_title"]} | {desc}')

        prompt = f"""Classify each product into the MOST SPECIFIC matching category from the list below.

VALID CATEGORIES (pick one exactly as written):
{cats_str}
{few_shot}
Products to classify:
{chr(10).join(product_lines)}

Rules:
- Pick the DEEPEST (most specific) category that accurately matches the product
- You MUST use a category EXACTLY as it appears in the list above
- Output the FULL category path including all levels separated by " > "
- If unsure between two categories, prefer the more specific one

Output one JSON per line: {{"id": "test_XXXX", "predicted_category": "Full > Category > Path"}}
No markdown fences, no extra text. Output ONLY the JSON lines."""

        response = call_gemini(client, prompt)
        parsed = parse_json_lines(response)

        for pid, cat in parsed.items():
            if cat in subtree_set:
                results[pid] = cat
            else:
                # Find longest valid prefix
                parts = cat.split(" > ")
                best = top_category
                for j in range(len(parts), 0, -1):
                    prefix = " > ".join(parts[:j])
                    if prefix in subtree_set:
                        best = prefix
                        break
                results[pid] = best

        for p in batch:
            if p["id"] not in results:
                results[p["id"]] = top_category

        log(f"    {top_category}: {min(i+batch_size, len(products))}/{len(products)}")

    return results


def main():
    parser = argparse.ArgumentParser(description="Classify products")
    parser.add_argument("--input", required=True, help="Path to test_samples.jsonl")
    parser.add_argument("--output", required=True, help="Path to write predictions.jsonl")
    args = parser.parse_args()

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    products = load_jsonl(args.input)
    with open(DATA_DIR / "taxonomy_tree.json") as f:
        taxonomy_tree = json.load(f)
    all_categories = load_taxonomy(DATA_DIR / "taxonomy.txt")
    valid_set = set(all_categories)
    train_data = load_jsonl(DATA_DIR / "train_samples.jsonl")

    top_level_categories = sorted(taxonomy_tree.keys())
    log(f"Loaded {len(products)} products, {len(all_categories)} categories, "
        f"{len(top_level_categories)} top-level")

    # Stage 1: Top-level classification
    log("\n=== Stage 1: Top-level classification ===")
    top_level_map = stage1_classify(client, products, top_level_categories, train_data)

    # Retry missing
    missing = [p for p in products if p["id"] not in top_level_map]
    if missing:
        log(f"  Retrying {len(missing)} unclassified...")
        retry = stage1_classify(client, missing, top_level_categories, train_data)
        top_level_map.update(retry)

    # Default for still-missing
    for p in products:
        if p["id"] not in top_level_map:
            top_level_map[p["id"]] = "Home & Garden"

    # Group by top-level
    groups = defaultdict(list)
    pmap = {p["id"]: p for p in products}
    for pid, top in top_level_map.items():
        if pid in pmap:
            groups[top].append(pmap[pid])

    log(f"\nTop-level distribution:")
    for cat in sorted(groups.keys()):
        log(f"  {cat}: {len(groups[cat])}")

    # Stage 2: Specific classification
    log("\n=== Stage 2: Specific classification ===")
    final = {}
    for top_cat in sorted(groups.keys()):
        prods = groups[top_cat]
        log(f"  {top_cat} ({len(prods)} products)...")
        results = stage2_classify(client, prods, top_cat, taxonomy_tree, train_data)
        final.update(results)

    # Write predictions, validating against taxonomy
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    valid_count = 0
    with open(output_path, "w") as f:
        for p in products:
            pred = final.get(p["id"], top_level_map.get(p["id"], "Home & Garden"))
            if pred not in valid_set:
                parts = pred.split(" > ")
                for j in range(len(parts), 0, -1):
                    prefix = " > ".join(parts[:j])
                    if prefix in valid_set:
                        pred = prefix
                        break
                else:
                    pred = top_level_map.get(p["id"], "Home & Garden")
            else:
                valid_count += 1
            f.write(json.dumps({"id": p["id"], "predicted_category": pred},
                              ensure_ascii=False) + "\n")

    log(f"\nWrote {len(products)} predictions to {output_path}")
    log(f"Valid taxonomy matches: {valid_count}/{len(products)}")


if __name__ == "__main__":
    main()
