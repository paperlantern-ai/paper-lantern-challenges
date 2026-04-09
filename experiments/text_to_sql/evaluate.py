"""
evaluate.py -- Score a submission for the text-to-sql challenge.

Usage:
    python evaluate.py submissions/<name>/
    python evaluate.py submissions/<name>/ --predictions predictions.jsonl

Primary metric: Execution Accuracy (fraction of queries returning correct results).
Secondary: Valid SQL Rate, Exact Match Rate.
"""

import argparse
import json
import re
import sqlite3
import sys
from pathlib import Path

EVAL_DIR = Path(__file__).parent / ".eval"
GROUND_TRUTH_FILE = EVAL_DIR / "ground_truth.jsonl"


def load_jsonl(path):
    """Load a JSONL file into a list of dicts."""
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def normalize_sql(sql):
    """Normalize a SQL string for exact comparison."""
    if not sql:
        return ""
    sql = sql.strip().rstrip(";").strip()
    sql = re.sub(r'\s+', ' ', sql)
    return sql.lower()


def execute_query(sql_context, sql_query):
    """Create an in-memory SQLite DB from context and execute a query.

    Returns (results, error) where results is a sorted list of tuples
    or None if there was an error.
    """
    try:
        conn = sqlite3.connect(":memory:")
        conn.executescript(sql_context)
        cursor = conn.execute(sql_query)
        results = cursor.fetchall()
        conn.close()
        return sorted([tuple(r) for r in results]), None
    except Exception as e:
        return None, str(e)


def evaluate(ground_truth_path, predictions_path, exclude_ids=None):
    """Run evaluation and return metrics dict."""
    gt_records = load_jsonl(ground_truth_path)
    pred_records = load_jsonl(predictions_path)

    gt_by_id = {r["id"]: r for r in gt_records}
    pred_by_id = {}
    for r in pred_records:
        key = r.get("id")
        sql = r.get("predicted_sql", "")
        if key:
            pred_by_id[key] = sql

    # Exclude IDs
    exclude_ids = set(exclude_ids or [])
    if exclude_ids:
        gt_by_id = {k: v for k, v in gt_by_id.items() if k not in exclude_ids}
        pred_by_id = {k: v for k, v in pred_by_id.items() if k not in exclude_ids}

    missing = set(gt_by_id.keys()) - set(pred_by_id.keys())
    extra = set(pred_by_id.keys()) - set(gt_by_id.keys())

    if missing:
        print(f"  Warning: {len(missing)} questions have no prediction (scored as 0.0)")
    if extra:
        print(f"  Warning: {len(extra)} predictions have no matching ground truth (ignored)")

    # Compute metrics
    exec_correct = 0
    exact_matches = 0
    valid_sql_count = 0
    exec_errors = 0
    total = len(gt_by_id)

    for qid, gt_data in gt_by_id.items():
        pred_sql = pred_by_id.get(qid, "")
        gt_sql = gt_data["ground_truth_sql"]
        sql_context = gt_data["sql_context"]

        # Exact match (normalized)
        if normalize_sql(pred_sql) == normalize_sql(gt_sql):
            exact_matches += 1

        # Execution accuracy
        gt_results, gt_error = execute_query(sql_context, gt_sql)
        if gt_error:
            # Ground truth itself fails — skip this sample
            total -= 1
            continue

        if not pred_sql:
            continue

        pred_results, pred_error = execute_query(sql_context, pred_sql)

        if pred_error:
            exec_errors += 1
            continue

        valid_sql_count += 1

        if pred_results == gt_results:
            exec_correct += 1

    # Count valid SQL (includes those with wrong results)
    # Re-check valid SQL for all predictions
    total_with_pred = 0
    total_valid = 0
    for qid in gt_by_id:
        pred_sql = pred_by_id.get(qid, "")
        if not pred_sql:
            continue
        total_with_pred += 1
        sql_context = gt_by_id[qid]["sql_context"]
        _, err = execute_query(sql_context, pred_sql)
        if err is None:
            total_valid += 1

    exec_accuracy = exec_correct / total if total > 0 else 0.0
    exact_match_rate = exact_matches / total if total > 0 else 0.0
    valid_sql_rate = total_valid / total_with_pred if total_with_pred > 0 else 0.0

    return {
        "total": len(gt_by_id),
        "evaluated": total,
        "execution_accuracy": exec_accuracy,
        "exact_match_rate": exact_match_rate,
        "valid_sql_rate": valid_sql_rate,
        "execution_errors": exec_errors,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate text-to-SQL predictions")
    parser.add_argument("submission_dir", help="Path to submission directory")
    parser.add_argument(
        "--predictions",
        default="predictions.jsonl",
        help="Predictions filename (default: predictions.jsonl)",
    )
    parser.add_argument(
        "--exclude",
        default=None,
        help="Path to JSON file with list of IDs to exclude",
    )
    args = parser.parse_args()

    submission_dir = Path(args.submission_dir)
    predictions_path = submission_dir / args.predictions

    if not GROUND_TRUTH_FILE.exists():
        print(f"Error: Ground truth not found at {GROUND_TRUTH_FILE}")
        print("Run 'python setup.py' first to download the data.")
        sys.exit(1)

    if not predictions_path.exists():
        print(f"Error: Predictions not found at {predictions_path}")
        sys.exit(1)

    exclude_ids = None
    if args.exclude:
        with open(args.exclude) as f:
            exclude_ids = json.load(f)

    print(f"=== Text-to-SQL Challenge Results ===")
    print(f"Submission: {submission_dir}")
    print()

    metrics = evaluate(GROUND_TRUTH_FILE, predictions_path, exclude_ids=exclude_ids)

    print(f"Questions evaluated: {metrics['evaluated']} / {metrics['total']}")
    print()
    print(f"Execution Accuracy:     {metrics['execution_accuracy']:.3f}")
    print(f"Exact Match Rate:       {metrics['exact_match_rate']:.3f}")
    print(f"Valid SQL Rate:         {metrics['valid_sql_rate']:.3f}")
    print(f"Execution Errors:       {metrics['execution_errors']}")
    print()
    print(f"Score: {metrics['execution_accuracy']:.3f}")


if __name__ == "__main__":
    main()
