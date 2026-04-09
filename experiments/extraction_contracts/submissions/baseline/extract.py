"""
Baseline solution for contract clause extraction challenge.

Strategy:
- Few-shot examples from training data per clause type
- Clause-specific impossible rate priors to help calibration
- Explicit instructions for verbatim extraction
- Resume support with incremental saving

Usage:
    python extract.py --input data/test_samples.jsonl --output submissions/baseline/predictions.jsonl
"""

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

CHALLENGE_DIR = Path(__file__).resolve().parent
while CHALLENGE_DIR.name != "extraction_contracts" and CHALLENGE_DIR != CHALLENGE_DIR.parent:
    CHALLENGE_DIR = CHALLENGE_DIR.parent


def load_jsonl(path):
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def build_few_shot_examples(train_data):
    """Build few-shot examples per clause type from training data."""
    by_clause = defaultdict(lambda: {"present": [], "impossible": []})

    for r in train_data:
        ct = r["clause_type"]
        if r["is_impossible"]:
            by_clause[ct]["impossible"].append(r)
        else:
            by_clause[ct]["present"].append(r)

    examples = {}
    stats = {}
    random.seed(42)

    for ct, data in by_clause.items():
        present = data["present"]
        impossible = data["impossible"]
        total = len(present) + len(impossible)
        imp_rate = len(impossible) / total if total > 0 else 0
        stats[ct] = {"present": len(present), "impossible": len(impossible), "imp_rate": imp_rate}

        # Pick 3 diverse present examples (short, medium, long)
        if present:
            sorted_by_len = sorted(present, key=lambda x: len(x["answers"][0]))
            n = len(sorted_by_len)
            picks = []
            if n >= 3:
                picks = [sorted_by_len[0], sorted_by_len[n // 2], sorted_by_len[-1]]
            else:
                picks = sorted_by_len[:3]
            examples[ct] = picks
        else:
            examples[ct] = []

    return examples, stats


def build_prompt(contract_text, clause_type, clause_desc, few_shot, clause_stats):
    """Build the extraction prompt with few-shot examples and clause context."""
    ct_stat = clause_stats.get(clause_type, {})
    imp_rate = ct_stat.get("imp_rate", 0.5)

    # Build few-shot section
    example_lines = []
    for i, ex in enumerate(few_shot, 1):
        ans = ex["answers"][0]
        # Truncate very long examples
        if len(ans) > 500:
            ans = ans[:500] + "..."
        example_lines.append(f"Example {i}: {ans}")

    examples_text = "\n".join(example_lines) if example_lines else "No examples available."

    imp_note = ""
    if imp_rate > 0.6:
        imp_note = f"Note: This clause type is frequently absent from contracts (~{imp_rate*100:.0f}% of the time). Only extract if you find clear, explicit language."
    elif imp_rate < 0.15:
        imp_note = f"Note: This clause type is almost always present in contracts (~{(1-imp_rate)*100:.0f}% of the time). Look carefully before reporting NOT_FOUND."

    prompt = f"""You are a legal contract analyst extracting specific clauses from contracts.

## Task
{clause_desc}

## Clause Type: {clause_type}
{imp_note}

## Examples of "{clause_type}" clauses from other contracts:
{examples_text}

## Contract Text
{contract_text}

## Instructions
1. Read the contract carefully and find the section(s) related to "{clause_type}".
2. If the clause IS present: extract the EXACT text from the contract. Copy it verbatim character-for-character from the contract. Do not paraphrase, summarize, reword, or add any text that is not in the contract.
3. If the clause is NOT present in the contract: respond with exactly NOT_FOUND
4. Return ONLY the extracted text or NOT_FOUND. No explanation, no preamble, no quotes around the text.

Important:
- Extract the most relevant contiguous span of text
- Include enough context to capture the full clause meaning
- Do NOT include section numbers or headers unless they are part of the clause text
- Do NOT combine text from different parts of the contract"""

    return prompt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to test_samples.jsonl")
    parser.add_argument("--output", required=True, help="Path to write predictions.jsonl")
    args = parser.parse_args()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Resume support
    done_ids = set()
    if output_path.exists():
        with open(output_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    done_ids.add(json.loads(line)["id"])

    # Load test samples
    test_items = load_jsonl(args.input)
    print(f"Total tasks: {len(test_items)}, already done: {len(done_ids)}")

    # Load training data for few-shot examples
    train_path = CHALLENGE_DIR / "data" / "train_samples.jsonl"
    train_data = load_jsonl(str(train_path))
    few_shot_examples, clause_stats = build_few_shot_examples(train_data)
    print(f"Built few-shot examples for {len(few_shot_examples)} clause types")

    # Initialize Gemini client - add repo root to path for shared module
    repo_root = CHALLENGE_DIR.parent.parent
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from shared.gemini import GeminiClient, SafetyBlockedError
    client = GeminiClient()

    # Cache contract text
    contract_cache = {}

    completed = len(done_ids)
    for item in test_items:
        if item["id"] in done_ids:
            continue

        # Load contract text (cached)
        contract_id = item["contract_id"]
        if contract_id not in contract_cache:
            contract_path = CHALLENGE_DIR / item["contract_path"]
            with open(contract_path) as f:
                contract_cache[contract_id] = f.read()

        contract_text = contract_cache[contract_id]
        clause_type = item["clause_type"]
        clause_desc = item["clause_description"]

        # Get few-shot examples for this clause type
        few_shot = few_shot_examples.get(clause_type, [])

        prompt = build_prompt(contract_text, clause_type, clause_desc, few_shot, clause_stats)

        try:
            response = client.generate(prompt, temperature=0, max_tokens=4096)
            response = response.strip()

            # Clean up response - remove quotes if wrapped
            if response.startswith('"') and response.endswith('"'):
                response = response[1:-1]
            if response.startswith("'") and response.endswith("'"):
                response = response[1:-1]

            if response.upper() == "NOT_FOUND" or response == "":
                prediction = {
                    "id": item["id"],
                    "answer": "",
                    "is_impossible": True,
                }
            else:
                prediction = {
                    "id": item["id"],
                    "answer": response,
                    "is_impossible": False,
                }

        except SafetyBlockedError:
            print(f"  Safety blocked: {item['id']}")
            prediction = {
                "id": item["id"],
                "answer": "",
                "is_impossible": True,
            }

        with open(output_path, "a") as f:
            f.write(json.dumps(prediction, ensure_ascii=False) + "\n")
            f.flush()

        completed += 1
        if completed % 50 == 0:
            print(f"  Progress: {completed}/{len(test_items)}")
            # Save intermediate stats
            stats_path = output_path.parent / "stats.json"
            client.save_stats(str(stats_path))

        done_ids.add(item["id"])

    # Save final stats
    stats_path = output_path.parent / "stats.json"
    client.save_stats(str(stats_path))
    print(f"\nDone. {completed} predictions written to {output_path}")


if __name__ == "__main__":
    main()
