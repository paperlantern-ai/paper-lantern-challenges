"""
setup.py -- Download and prepare data for the contract clause extraction challenge.

Downloads the CUAD dataset from GitHub, selects 20 clause types with reliable
positive-example coverage and 50 test contracts for ~1,000 test tasks. Keeps
150 training contracts for pattern learning. Hides ground truth in .eval/.

Usage:
    python setup.py
"""

import json
import os
import random
import re
import shutil
import tempfile
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"
EVAL_DIR = Path(__file__).parent / ".eval"
SEED = 42

CUAD_URL = "https://github.com/TheAtticusProject/cuad/raw/main/data.zip"

# 20 clause types selected for reliable evaluation coverage.
# Each has 10+ positive examples across the 102 CUAD test contracts.
# Mix of high-presence (easy), medium, and low-presence (hard) types.
SELECTED_CLAUSE_TYPES = {
    # High presence (>60%)
    "Document Name",
    "Parties",
    "Agreement Date",
    "Governing Law",
    "Expiration Date",
    # Medium presence (25-60%)
    "Anti-Assignment",
    "Effective Date",
    "License Grant",
    "Cap On Liability",
    "Audit Rights",
    "Revenue/Profit Sharing",
    "Exclusivity",
    "Insurance",
    "Minimum Commitment",
    "Termination For Convenience",
    # Lower presence (14-25%)
    "Change Of Control",
    "Non-Compete",
    "Ip Ownership Assignment",
    "Rofr/Rofo/Rofn",
    "Liquidated Damages",
}

N_TEST_CONTRACTS = 50
N_TRAIN_CONTRACTS = 150


def write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def extract_clause_name(question):
    """Extract clause type name from CUAD question text."""
    match = re.search(r'related to ["\u201c]([^"\u201d]+)["\u201d]', question)
    if match:
        return match.group(1)
    return None


def download_cuad():
    """Download and extract CUAD dataset."""
    tmp_dir = tempfile.mkdtemp()
    zip_path = os.path.join(tmp_dir, "cuad_data.zip")

    print("Downloading CUAD dataset (~18 MB)...")
    urllib.request.urlretrieve(CUAD_URL, zip_path)

    print("Extracting...")
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(tmp_dir)

    return tmp_dir


def parse_cuad_split(data):
    """Parse a CUAD JSON split into a flat list of records.

    Returns list of dicts with: contract_id, contract_text, clause_type,
    clause_description, answers, is_impossible.
    """
    records = []
    contracts = {}  # contract_id -> text

    for article in data["data"]:
        contract_title = article["title"]
        contract_id = contract_title.replace(" ", "_").replace("/", "_")[:80]

        for para in article["paragraphs"]:
            context = para["context"]
            contracts[contract_id] = context

            for qa in para["qas"]:
                clause_name = extract_clause_name(qa["question"])
                if clause_name is None:
                    continue

                is_impossible = qa.get("is_impossible", len(qa["answers"]) == 0)
                answers = [a["text"] for a in qa["answers"]] if not is_impossible else []

                records.append({
                    "contract_id": contract_id,
                    "clause_type": clause_name,
                    "clause_description": qa["question"],
                    "answers": answers,
                    "is_impossible": is_impossible,
                })

    return records, contracts


def select_test_contracts(records, rng):
    """Select N_TEST_CONTRACTS that maximize coverage of selected clause types.

    Uses greedy selection: at each step, pick the contract that covers the most
    under-represented clause types (those with <3 positive examples so far).
    """
    # Build: for each clause type, which contracts have it present?
    clause_to_contracts = defaultdict(set)
    for r in records:
        if r["clause_type"] in SELECTED_CLAUSE_TYPES and not r["is_impossible"]:
            clause_to_contracts[r["clause_type"]].add(r["contract_id"])

    all_contracts = list(set(r["contract_id"] for r in records))
    rng.shuffle(all_contracts)

    selected = set()
    coverage = Counter()  # clause_type -> count of present in selected contracts

    for _ in range(N_TEST_CONTRACTS):
        # Score each remaining contract
        best_contract = None
        best_score = -1

        for cid in all_contracts:
            if cid in selected:
                continue
            # Prefer contracts that add coverage for under-represented types
            score = 0
            for ct in SELECTED_CLAUSE_TYPES:
                if cid in clause_to_contracts[ct] and coverage[ct] < 5:
                    score += (5 - coverage[ct])  # Higher weight for rarer types
            if score > best_score:
                best_score = score
                best_contract = cid

        if best_contract is None:
            break

        selected.add(best_contract)
        for ct in SELECTED_CLAUSE_TYPES:
            if best_contract in clause_to_contracts[ct]:
                coverage[ct] += 1

    return selected, coverage


def main():
    # Check if already set up
    expected = [DATA_DIR / "test_samples.jsonl", DATA_DIR / "train_samples.jsonl"]
    if all(f.exists() for f in expected):
        print("Data already set up. Delete data/ to re-run.")
        return

    rng = random.Random(SEED)
    tmp_dir = download_cuad()

    # Find data files
    test_file = None
    train_file = None
    for root, dirs, files in os.walk(tmp_dir):
        for f in files:
            if f == "test.json":
                test_file = os.path.join(root, f)
            elif f == "train_separate_questions.json":
                train_file = os.path.join(root, f)

    if test_file is None:
        print("ERROR: Could not find CUAD test.json")
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return

    print(f"Loading test data...")
    with open(test_file) as f:
        test_data = json.load(f)

    print(f"Loading train data...")
    with open(train_file) as f:
        train_data = json.load(f)

    # Parse both splits
    test_records, test_contracts = parse_cuad_split(test_data)
    train_records, train_contracts = parse_cuad_split(train_data)

    # Filter to selected clause types
    test_records = [r for r in test_records if r["clause_type"] in SELECTED_CLAUSE_TYPES]
    train_records = [r for r in train_records if r["clause_type"] in SELECTED_CLAUSE_TYPES]

    print(f"After filtering to {len(SELECTED_CLAUSE_TYPES)} clause types:")
    print(f"  Test: {len(test_records)} tasks across {len(set(r['contract_id'] for r in test_records))} contracts")
    print(f"  Train: {len(train_records)} tasks across {len(set(r['contract_id'] for r in train_records))} contracts")

    # Select test contracts for coverage
    selected_test, coverage = select_test_contracts(test_records, rng)
    print(f"\nSelected {len(selected_test)} test contracts with coverage:")
    for ct in sorted(SELECTED_CLAUSE_TYPES):
        print(f"  {ct:40s} {coverage[ct]:3d} present examples")

    # Filter test records to selected contracts
    test_records = [r for r in test_records if r["contract_id"] in selected_test]

    # Select training contracts (exclude test contracts, take up to N_TRAIN_CONTRACTS)
    all_train_contracts = list(set(r["contract_id"] for r in train_records))
    rng.shuffle(all_train_contracts)
    selected_train = set(all_train_contracts[:N_TRAIN_CONTRACTS])
    train_records = [r for r in train_records if r["contract_id"] in selected_train]

    # Create directories
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "contracts").mkdir(exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    # Save contract text files
    all_needed_contracts = selected_test | selected_train
    all_contract_texts = {**test_contracts, **train_contracts}
    for cid in all_needed_contracts:
        if cid in all_contract_texts:
            contract_path = DATA_DIR / "contracts" / f"{cid}.txt"
            with open(contract_path, "w") as f:
                f.write(all_contract_texts[cid])

    # Save clause types
    clause_types_list = []
    clause_descs = {}
    for r in test_records + train_records:
        if r["clause_type"] not in clause_descs:
            clause_descs[r["clause_type"]] = r["clause_description"]
    for name in sorted(SELECTED_CLAUSE_TYPES):
        desc = clause_descs.get(name, "")
        clause_types_list.append({"name": name, "description": desc})
    with open(DATA_DIR / "clause_types.json", "w") as f:
        json.dump(clause_types_list, f, indent=2)

    # Build output records
    test_samples = []
    test_gt = []
    for r in test_records:
        sample_id = f"{r['contract_id']}__{r['clause_type'].replace(' ', '_').replace('/', '_')}"
        test_samples.append({
            "id": sample_id,
            "contract_id": r["contract_id"],
            "contract_path": f"data/contracts/{r['contract_id']}.txt",
            "clause_type": r["clause_type"],
            "clause_description": r["clause_description"],
        })
        test_gt.append({
            "id": sample_id,
            "answers": r["answers"],
            "is_impossible": r["is_impossible"],
        })

    train_samples = []
    for r in train_records:
        sample_id = f"{r['contract_id']}__{r['clause_type'].replace(' ', '_').replace('/', '_')}"
        train_samples.append({
            "id": sample_id,
            "contract_id": r["contract_id"],
            "contract_path": f"data/contracts/{r['contract_id']}.txt",
            "clause_type": r["clause_type"],
            "clause_description": r["clause_description"],
            "answers": r["answers"],
            "is_impossible": r["is_impossible"],
        })

    # Write files
    write_jsonl(DATA_DIR / "test_samples.jsonl", test_samples)
    write_jsonl(EVAL_DIR / "ground_truth.jsonl", test_gt)
    write_jsonl(DATA_DIR / "train_samples.jsonl", train_samples)

    # Clean up
    shutil.rmtree(tmp_dir, ignore_errors=True)

    # Stats
    n_impossible = sum(1 for gt in test_gt if gt["is_impossible"])
    n_present = len(test_gt) - n_impossible
    n_contracts = len(selected_test)
    n_train_contracts = len(selected_train)

    print(f"\nSetup complete!")
    print(f"  data/test_samples.jsonl   — {len(test_samples)} extraction tasks ({n_contracts} contracts x {len(SELECTED_CLAUSE_TYPES)} clause types)")
    print(f"  data/train_samples.jsonl  — {len(train_samples)} training examples ({n_train_contracts} contracts, with answers)")
    print(f"  data/contracts/           — {len(all_needed_contracts)} contract text files")
    print(f"  data/clause_types.json    — {len(SELECTED_CLAUSE_TYPES)} clause type definitions")
    print(f"  .eval/ground_truth.jsonl  — hidden test answers")
    print(f"\n  Clause present: {n_present} ({n_present/len(test_gt)*100:.0f}%)")
    print(f"  Clause absent:  {n_impossible} ({n_impossible/len(test_gt)*100:.0f}%)")


if __name__ == "__main__":
    main()
