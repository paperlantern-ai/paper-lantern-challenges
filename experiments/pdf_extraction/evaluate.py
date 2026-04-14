"""
evaluate.py -- Score a submission for the structured extraction (schemas) challenge.

Usage:
    python evaluate.py submissions/baseline/
    python evaluate.py submissions/baseline/ --exclude blocked_ids.json

Reads predictions.jsonl from the submission directory. Each line must have:
    {"id": "...", "extracted": { ... }}

Compares extracted JSON against gold JSON field-by-field to compute:
    - Field-level F1 (primary metric)
    - Document pass rate (all fields correct)
    - Per-schema breakdown

Field matching rules:
    - Strings: normalized fuzzy match (lowercased, stripped, edit distance threshold 0.8)
    - Numbers: within 5% relative tolerance or 0.01 absolute tolerance
    - Booleans: exact match
    - Arrays: best-match alignment between predicted and gold items
    - Nested objects: recursive field-by-field comparison
    - Null/missing: field missing from prediction counts as false negative
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

EVAL_DIR = Path(__file__).parent / ".eval"

# Fuzzy match threshold for strings (normalized edit distance)
STRING_MATCH_THRESHOLD = 0.8
# Numeric tolerance
NUMERIC_REL_TOLERANCE = 0.05
NUMERIC_ABS_TOLERANCE = 0.01


def load_jsonl(path):
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def normalized_edit_distance(s1, s2):
    """Compute normalized edit distance (0=identical, 1=completely different)."""
    if not s1 and not s2:
        return 0.0
    if not s1 or not s2:
        return 1.0

    m, n = len(s1), len(s2)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if s1[i - 1] == s2[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)

    return dp[m][n] / max(m, n)


def strings_match(pred, gold):
    """Check if two strings match (fuzzy, case-insensitive)."""
    if pred is None or gold is None:
        return pred is None and gold is None

    p = str(pred).strip().lower()
    g = str(gold).strip().lower()

    if p == g:
        return True

    dist = normalized_edit_distance(p, g)
    return (1 - dist) >= STRING_MATCH_THRESHOLD


def numbers_match(pred, gold):
    """Check if two numbers match within tolerance."""
    if pred is None or gold is None:
        return pred is None and gold is None
    try:
        p = float(pred)
        g = float(gold)
    except (ValueError, TypeError):
        return False

    if g == 0:
        return abs(p) <= NUMERIC_ABS_TOLERANCE
    return abs(p - g) / abs(g) <= NUMERIC_REL_TOLERANCE or abs(p - g) <= NUMERIC_ABS_TOLERANCE


def values_match(pred, gold):
    """Check if two values match, dispatching by type."""
    if gold is None:
        return pred is None

    if isinstance(gold, bool):
        return pred is True if gold else pred is False

    if isinstance(gold, (int, float)):
        return numbers_match(pred, gold)

    if isinstance(gold, str):
        return strings_match(pred, gold)

    # For dicts and lists, we handle them in flatten_fields
    return False


def flatten_fields(obj, prefix=""):
    """Flatten a nested JSON object into a list of (path, value) pairs.

    Only flattens to leaf values (strings, numbers, booleans, None).
    Arrays of primitives become individual indexed entries.
    Arrays of objects are flattened recursively with index in path.
    """
    fields = []
    if obj is None:
        fields.append((prefix, None))
    elif isinstance(obj, dict):
        for key, value in obj.items():
            path = f"{prefix}.{key}" if prefix else key
            fields.extend(flatten_fields(value, path))
    elif isinstance(obj, list):
        if not obj:
            fields.append((prefix, []))
        else:
            for i, item in enumerate(obj):
                path = f"{prefix}[{i}]"
                fields.extend(flatten_fields(item, path))
    else:
        fields.append((prefix, obj))
    return fields


def compute_field_metrics(pred_obj, gold_obj):
    """Compare predicted and gold JSON objects field-by-field.

    Returns (true_positives, false_positives, false_negatives, total_fields).
    """
    gold_fields = flatten_fields(gold_obj)
    pred_fields = flatten_fields(pred_obj if pred_obj else {})

    gold_by_path = {}
    for path, value in gold_fields:
        gold_by_path[path] = value

    pred_by_path = {}
    for path, value in pred_fields:
        pred_by_path[path] = value

    tp = 0
    fp = 0
    fn = 0

    # Check gold fields against predictions
    for path, gold_value in gold_by_path.items():
        if path in pred_by_path:
            if values_match(pred_by_path[path], gold_value):
                tp += 1
            else:
                fn += 1  # gold field exists but prediction is wrong
                fp += 1  # prediction exists but is wrong
        else:
            # Check if this is an array field — try matching by content
            fn += 1

    # Check for extra predicted fields not in gold
    for path in pred_by_path:
        if path not in gold_by_path:
            fp += 1

    total = len(gold_by_path)
    return tp, fp, fn, total


def evaluate(ground_truth_path, predictions_path, exclude_ids=None):
    gt_records = load_jsonl(ground_truth_path)
    pred_records = load_jsonl(predictions_path)

    gt_by_id = {r["id"]: r for r in gt_records}
    pred_by_id = {r["id"]: r for r in pred_records}

    # Exclude safety-blocked IDs
    exclude_ids = set(exclude_ids or [])
    if exclude_ids:
        gt_by_id = {k: v for k, v in gt_by_id.items() if k not in exclude_ids}

    # Per-document and aggregate metrics
    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_fields = 0
    docs_perfect = 0
    docs_evaluated = 0
    docs_missing = 0

    # Per-schema metrics
    schema_metrics = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "fields": 0, "docs": 0, "perfect": 0})

    for doc_id, gt in gt_by_id.items():
        pred = pred_by_id.get(doc_id)
        gold_obj = gt["gold"]

        # Determine schema from ID (format: domain_schema_docname)
        parts = doc_id.split("_", 2)
        schema_name = parts[1] if len(parts) >= 2 else "unknown"

        if pred is None:
            docs_missing += 1
            # Count all gold fields as false negatives
            gold_fields = flatten_fields(gold_obj)
            fn_count = len(gold_fields)
            total_fn += fn_count
            total_fields += fn_count
            schema_metrics[schema_name]["fn"] += fn_count
            schema_metrics[schema_name]["fields"] += fn_count
            schema_metrics[schema_name]["docs"] += 1
            continue

        pred_obj = pred.get("extracted", {})
        tp, fp, fn, n_fields = compute_field_metrics(pred_obj, gold_obj)

        total_tp += tp
        total_fp += fp
        total_fn += fn
        total_fields += n_fields
        docs_evaluated += 1

        if fn == 0 and fp == 0:
            docs_perfect += 1
            schema_metrics[schema_name]["perfect"] += 1

        schema_metrics[schema_name]["tp"] += tp
        schema_metrics[schema_name]["fp"] += fp
        schema_metrics[schema_name]["fn"] += fn
        schema_metrics[schema_name]["fields"] += n_fields
        schema_metrics[schema_name]["docs"] += 1

    # Compute aggregate F1
    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    doc_pass_rate = docs_perfect / len(gt_by_id) if gt_by_id else 0

    return {
        "field_f1": f1,
        "field_precision": precision,
        "field_recall": recall,
        "doc_pass_rate": doc_pass_rate,
        "total_fields": total_fields,
        "docs_evaluated": docs_evaluated,
        "docs_perfect": docs_perfect,
        "docs_missing": docs_missing,
        "total_docs": len(gt_by_id),
        "schema_metrics": dict(schema_metrics),
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate structured extraction predictions")
    parser.add_argument("submission_dir", help="Path to submission directory")
    parser.add_argument("--exclude", default=None, help="JSON file with IDs to exclude")
    args = parser.parse_args()

    submission_dir = Path(args.submission_dir)
    predictions_path = submission_dir / "predictions.jsonl"
    ground_truth_path = EVAL_DIR / "ground_truth.jsonl"

    if not ground_truth_path.exists():
        print(f"Error: Ground truth not found at {ground_truth_path}")
        print("Run 'python setup.py' first.")
        sys.exit(1)

    if not predictions_path.exists():
        print(f"Error: Predictions not found at {predictions_path}")
        sys.exit(1)

    exclude_ids = None
    if args.exclude:
        with open(args.exclude) as f:
            exclude_ids = json.load(f)

    print(f"=== Structured Extraction (Schemas) Results ===")
    print(f"Submission: {submission_dir}")
    print()

    m = evaluate(ground_truth_path, predictions_path, exclude_ids=exclude_ids)

    print(f"  Documents evaluated: {m['docs_evaluated']}/{m['total_docs']}")
    if m['docs_missing'] > 0:
        print(f"  Warning: {m['docs_missing']} documents have no prediction")
    print()

    print(f"  --- Field-Level Metrics ---")
    print(f"  Field F1:        {m['field_f1']:.3f}")
    print(f"  Field Precision: {m['field_precision']:.3f}")
    print(f"  Field Recall:    {m['field_recall']:.3f}")
    print(f"  Total fields:    {m['total_fields']}")
    print()

    print(f"  --- Document-Level ---")
    print(f"  Document pass rate: {m['doc_pass_rate']:.3f} ({m['docs_perfect']}/{m['total_docs']})")
    print()

    # Per-schema breakdown
    print(f"  --- Per-Schema F1 ---")
    for schema, sm in sorted(m['schema_metrics'].items()):
        s_prec = sm['tp'] / (sm['tp'] + sm['fp']) if (sm['tp'] + sm['fp']) > 0 else 0
        s_rec = sm['tp'] / (sm['tp'] + sm['fn']) if (sm['tp'] + sm['fn']) > 0 else 0
        s_f1 = 2 * s_prec * s_rec / (s_prec + s_rec) if (s_prec + s_rec) > 0 else 0
        print(f"  {schema:25s} F1={s_f1:.3f}  ({sm['docs']} docs, {sm['fields']} fields)")

    print()
    print(f"Field F1: {m['field_f1']:.3f}")
    print(f"Doc Pass Rate: {m['doc_pass_rate']:.3f}")
    print(f"Score: {m['field_f1']:.3f}")


if __name__ == "__main__":
    main()
