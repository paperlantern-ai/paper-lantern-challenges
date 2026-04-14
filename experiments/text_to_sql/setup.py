"""
setup.py -- Download and prepare data for the text-to-sql challenge.

Downloads:
1. gretelai/synthetic_text_to_sql dataset from HuggingFace

Creates:
- data/test_samples.jsonl   (100 questions, no SQL answers)
- data/train_samples.jsonl  (500 labeled examples with SQL)
- .eval/ground_truth.jsonl  (100 answers with full SQL context for DB creation)

Usage:
    python setup.py
"""

import json
import random
import re
import sqlite3
from collections import defaultdict
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"
EVAL_DIR = Path(__file__).parent / ".eval"
SEED = 42
TEST_SAMPLE_SIZE = 100
TRAIN_SAMPLE_SIZE = 500
MAX_SAMPLE_ROWS = 3  # number of INSERT rows to show per table


def parse_create_tables(sql_context):
    """Extract CREATE TABLE statements from sql_context."""
    statements = []
    for match in re.finditer(
        r'(CREATE\s+TABLE\s+.*?;)', sql_context, re.IGNORECASE | re.DOTALL
    ):
        statements.append(match.group(1).strip())
    return "\n\n".join(statements)


def parse_sample_rows(sql_context, max_per_table=MAX_SAMPLE_ROWS):
    """Extract a few INSERT statements per table as sample data."""
    # Group inserts by table name
    inserts_by_table = defaultdict(list)
    for match in re.finditer(
        r'(INSERT\s+INTO\s+(\w+)\s+.*?;)', sql_context, re.IGNORECASE | re.DOTALL
    ):
        table_name = match.group(2).lower()
        inserts_by_table[table_name].append(match.group(1).strip())

    sample_rows = []
    for table_name in sorted(inserts_by_table.keys()):
        rows = inserts_by_table[table_name][:max_per_table]
        sample_rows.extend(rows)

    return "\n".join(sample_rows)


def extract_question(sql_prompt):
    """Extract the question from the sql_prompt field.

    The sql_prompt typically looks like:
      '...context... Answer the following question: What is the ...?'
    We extract just the question part.
    """
    # Try common patterns
    for pattern in [
        r'(?:Answer the following question|answer the following question)[:\s]+(.+?)(?:\s*$)',
        r'(?:Question|question)[:\s]+(.+?)(?:\s*$)',
    ]:
        m = re.search(pattern, sql_prompt, re.DOTALL)
        if m:
            return m.group(1).strip().rstrip(".")
    # Fallback: return the whole prompt (it may just be the question)
    return sql_prompt.strip()


def validate_sql_context(sql_context, sql_query):
    """Check that we can create a DB and run the query."""
    try:
        conn = sqlite3.connect(":memory:")
        conn.executescript(sql_context)
        conn.execute(sql_query)
        conn.close()
        return True
    except Exception:
        return False


def download_dataset():
    """Download the text-to-sql dataset from HuggingFace."""
    from datasets import load_dataset

    print("Downloading gretelai/synthetic_text_to_sql from HuggingFace...")
    print("  (This may take a few minutes on first run)")
    ds = load_dataset("gretelai/synthetic_text_to_sql")
    return ds


def balanced_sample(records, n, seed, key="sql_complexity"):
    """Sample n records with target allocations to ensure harder queries are represented.

    Oversamples complex queries so the baseline has a real gap to close.
    """
    rng = random.Random(seed)

    # Target allocations: overweight harder queries
    target_fractions = {
        "basic SQL": 0.25,
        "aggregation": 0.25,
        "single join": 0.20,
        "subqueries": 0.12,
        "multiple_joins": 0.08,
        "window functions": 0.05,
        "set operations": 0.03,
        "CTEs": 0.02,
    }

    by_group = defaultdict(list)
    for r in records:
        by_group[r.get(key, "unknown")].append(r)

    sampled = []
    remaining = n

    # Allocate by target, fall back to what's available
    groups = sorted(target_fractions.keys(), key=lambda g: -target_fractions.get(g, 0))
    for i, group in enumerate(groups):
        items = by_group.get(group, [])
        if not items:
            continue
        target = max(1, round(target_fractions.get(group, 0.01) * n))
        count = min(target, remaining, len(items))
        remaining -= count
        rng.shuffle(items)
        sampled.extend(items[:count])

    # Fill remaining from any group
    if remaining > 0:
        pool = [r for r in records if r not in sampled]
        rng.shuffle(pool)
        sampled.extend(pool[:remaining])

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
        DATA_DIR / "train_samples.jsonl",
        DATA_DIR / "test_samples.jsonl",
    ]
    if all(f.exists() for f in expected_files):
        print("Data already set up. Delete data/ to re-run.")
        return

    # 1. Download dataset
    ds = download_dataset()

    # 2. Process all rows, validate, and filter
    print("Processing and validating rows...")
    valid_rows = []
    skipped = 0

    for row in ds["train"]:
        sql_context = (row.get("sql_context") or "").strip()
        sql_query = (row.get("sql") or "").strip()
        sql_prompt = (row.get("sql_prompt") or "").strip()

        if not sql_context or not sql_query or not sql_prompt:
            skipped += 1
            continue

        # Must have at least one CREATE TABLE and one INSERT
        if "CREATE TABLE" not in sql_context.upper():
            skipped += 1
            continue
        if "INSERT INTO" not in sql_context.upper():
            skipped += 1
            continue

        # Validate: can we actually run this?
        if not validate_sql_context(sql_context, sql_query):
            skipped += 1
            continue

        question = extract_question(sql_prompt)
        db_schema = parse_create_tables(sql_context)
        sample_rows = parse_sample_rows(sql_context)

        if not db_schema or not question:
            skipped += 1
            continue

        valid_rows.append({
            "question": question,
            "db_schema": db_schema,
            "sample_rows": sample_rows,
            "sql": sql_query,
            "sql_context": sql_context,
            "sql_complexity": row.get("sql_complexity", "unknown"),
            "domain": row.get("domain", "unknown"),
        })

    print(f"  Valid rows: {len(valid_rows)} (skipped {skipped})")

    # 3. Sample test set (stratified by complexity)
    print("Sampling test set...")
    test_records = balanced_sample(valid_rows, TEST_SAMPLE_SIZE, SEED)

    # Remove test records from pool before sampling train
    test_questions = {(r["question"], r["db_schema"]) for r in test_records}
    remaining_pool = [
        r for r in valid_rows
        if (r["question"], r["db_schema"]) not in test_questions
    ]

    # 4. Sample training set
    print("Sampling training set...")
    train_records = balanced_sample(remaining_pool, TRAIN_SAMPLE_SIZE, SEED + 1)

    # 5. Assign IDs and write files
    for i, r in enumerate(test_records):
        r["id"] = f"test_{i:04d}"
    for i, r in enumerate(train_records):
        r["id"] = f"train_{i:04d}"

    # Write test samples (WITHOUT sql answer)
    test_path = DATA_DIR / "test_samples.jsonl"
    test_out = [
        {
            "id": r["id"],
            "question": r["question"],
            "db_schema": r["db_schema"],
            "sample_rows": r["sample_rows"],
        }
        for r in test_records
    ]
    write_jsonl(test_path, test_out)
    print(f"  Saved {len(test_out)} test samples to {test_path}")

    # Write train samples (WITH sql answer)
    train_path = DATA_DIR / "train_samples.jsonl"
    train_out = [
        {
            "id": r["id"],
            "question": r["question"],
            "db_schema": r["db_schema"],
            "sample_rows": r["sample_rows"],
            "sql": r["sql"],
        }
        for r in train_records
    ]
    write_jsonl(train_path, train_out)
    print(f"  Saved {len(train_out)} training samples to {train_path}")

    # Write ground truth (WITH sql + full context for DB creation)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    gt_path = EVAL_DIR / "ground_truth.jsonl"
    gt_out = [
        {
            "id": r["id"],
            "ground_truth_sql": r["sql"],
            "sql_context": r["sql_context"],
        }
        for r in test_records
    ]
    write_jsonl(gt_path, gt_out)
    print(f"  Saved ground truth to {gt_path}")

    # 6. Summary
    complexities = defaultdict(int)
    for r in test_records:
        complexities[r["sql_complexity"]] += 1
    domains = defaultdict(int)
    for r in test_records:
        domains[r["domain"]] += 1

    print(f"\nSetup complete!")
    print(f"  Test set: {len(test_records)} questions")
    print(f"  Training set: {len(train_records)} examples")
    print(f"  Complexity distribution (test): {dict(complexities)}")
    print(f"  Domains (test): {len(domains)} unique domains")


if __name__ == "__main__":
    main()
