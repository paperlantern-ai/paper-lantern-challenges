"""
Starter code for the contract clause extraction challenge.

Baseline strategy: send each contract + clause type to the LLM in a single prompt,
ask it to extract the exact text span.

Usage:
    python extract.py --input data/test_samples.jsonl --output submissions/baseline/predictions.jsonl
"""

import argparse
import json
from pathlib import Path

# Find challenge root directory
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

    # Load test samples
    test_items = load_jsonl(args.input)
    print(f"Total tasks: {len(test_items)}, already done: {len(done_ids)}")

    # Initialize Gemini client
    from shared.gemini import GeminiClient, SafetyBlockedError
    client = GeminiClient()

    # Cache contract text to avoid re-reading
    contract_cache = {}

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

        prompt = f"""You are a legal contract analyst. Your task is to extract a specific clause from a contract.

## Clause Type: {clause_type}

## Task
{clause_desc}

## Contract
{contract_text}

## Instructions
- If the clause is present in the contract, extract the EXACT text from the contract. Copy it verbatim — do not paraphrase, summarize, or modify.
- If the clause is NOT present in the contract, respond with exactly: NOT_FOUND
- Return ONLY the extracted text or NOT_FOUND — no explanation, no preamble.
"""

        try:
            response = client.generate(prompt, temperature=0, max_tokens=2048)
            response = response.strip()

            if response == "NOT_FOUND" or response.upper() == "NOT_FOUND":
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

        if len(done_ids) % 100 == 0:
            print(f"  Progress: {len(done_ids) + 1}/{len(test_items)}")
        done_ids.add(item["id"])

    # Save stats
    stats_path = output_path.parent / "stats.json"
    client.save_stats(str(stats_path))
    print(f"\nDone. Stats saved to {stats_path}")


if __name__ == "__main__":
    main()
