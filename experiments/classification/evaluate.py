"""
evaluate.py -- Score a submission for the classification challenge.

Usage:
    python evaluate.py submissions/<name>/
    python evaluate.py submissions/<name>/ --predictions predictions.jsonl

Reads predictions from the submission directory and ground truth from data/.
Outputs hierarchical accuracy (primary metric) plus secondary metrics.
"""

import argparse
import json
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


def normalize_category(cat):
    """Normalize a category string for comparison."""
    if not cat:
        return []
    parts = [p.strip().lower() for p in cat.split(" > ")]
    return [p for p in parts if p]


def hierarchical_accuracy(true_parts, pred_parts):
    """
    Compute hierarchical accuracy for a single prediction.

    Score = number of matching levels from root / number of true levels.
    Matching stops at the first mismatch.
    """
    if not true_parts:
        return 1.0 if not pred_parts else 0.0

    matches = 0
    for t, p in zip(true_parts, pred_parts):
        if t == p:
            matches += 1
        else:
            break

    return matches / len(true_parts)


def evaluate(ground_truth_path, predictions_path, exclude_ids=None):
    """Run evaluation and return metrics dict."""
    # Load data
    gt_records = load_jsonl(ground_truth_path)
    pred_records = load_jsonl(predictions_path)

    # Index by ID
    gt_by_id = {r["id"]: r["ground_truth_category"] for r in gt_records}
    pred_by_id = {}
    for r in pred_records:
        key = r.get("id")
        cat = r.get("predicted_category", "")
        if key:
            pred_by_id[key] = cat

    # Exclude safety-blocked IDs
    exclude_ids = set(exclude_ids or [])
    if exclude_ids:
        gt_by_id = {k: v for k, v in gt_by_id.items() if k not in exclude_ids}
        pred_by_id = {k: v for k, v in pred_by_id.items() if k not in exclude_ids}

    # Check for missing predictions
    missing = set(gt_by_id.keys()) - set(pred_by_id.keys())
    extra = set(pred_by_id.keys()) - set(gt_by_id.keys())

    if missing:
        print(f"  Warning: {len(missing)} products have no prediction (scored as 0.0)")
    if extra:
        print(f"  Warning: {len(extra)} predictions have no matching ground truth (ignored)")

    # Compute metrics
    h_scores = []
    exact_matches = 0
    level_correct = {}  # level -> [correct count, total count]

    for pid, true_cat in gt_by_id.items():
        pred_cat = pred_by_id.get(pid, "")

        true_parts = normalize_category(true_cat)
        pred_parts = normalize_category(pred_cat)

        # Hierarchical accuracy
        h_score = hierarchical_accuracy(true_parts, pred_parts)
        h_scores.append(h_score)

        # Exact match
        if true_parts == pred_parts:
            exact_matches += 1

        # Per-level accuracy
        for level_idx in range(len(true_parts)):
            level = level_idx + 1
            if level not in level_correct:
                level_correct[level] = [0, 0]
            level_correct[level][1] += 1
            if level_idx < len(pred_parts) and true_parts[level_idx] == pred_parts[level_idx]:
                # Only count as correct if all previous levels also matched
                all_prev_match = all(
                    i < len(pred_parts) and true_parts[i] == pred_parts[i]
                    for i in range(level_idx)
                )
                if all_prev_match:
                    level_correct[level][0] += 1

    total = len(gt_by_id)
    h_accuracy = sum(h_scores) / total if total > 0 else 0.0
    exact_match_rate = exact_matches / total if total > 0 else 0.0

    level_accuracies = {}
    for level in sorted(level_correct.keys()):
        correct, count = level_correct[level]
        level_accuracies[level] = correct / count if count > 0 else 0.0

    level_counts = {level: count for level, (correct, count) in level_correct.items()}

    return {
        "total": total,
        "evaluated": total - len(missing),
        "hierarchical_accuracy": h_accuracy,
        "exact_match_rate": exact_match_rate,
        "level_accuracies": level_accuracies,
        "level_counts": level_counts,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate classification predictions")
    parser.add_argument("submission_dir", help="Path to submission directory")
    parser.add_argument(
        "--predictions",
        default="predictions.jsonl",
        help="Predictions filename (default: predictions.jsonl)",
    )
    parser.add_argument(
        "--exclude",
        default=None,
        help="Path to JSON file with list of IDs to exclude (e.g. blocked_ids.json)",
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

    print(f"=== Classification Challenge Results ===")
    print(f"Submission: {submission_dir}")
    print()

    metrics = evaluate(GROUND_TRUTH_FILE, predictions_path, exclude_ids=exclude_ids)

    print(f"Products evaluated: {metrics['evaluated']} / {metrics['total']}")
    print()
    print(f"Hierarchical Accuracy:  {metrics['hierarchical_accuracy']:.3f}")
    print(f"Exact Match Rate:       {metrics['exact_match_rate']:.3f}")

    # Show levels 1-3 individually, then aggregate 4+
    for level in range(1, 4):
        if level in metrics["level_accuracies"]:
            label = f"Level {level} Accuracy:"
            print(f"{label:24s}{metrics['level_accuracies'][level]:.3f}")

    # Aggregate level 4+
    deep_correct = sum(
        v * metrics["level_counts"].get(k, 0)
        for k, v in metrics["level_accuracies"].items()
        if k >= 4
    )
    deep_total = sum(
        metrics["level_counts"].get(k, 0)
        for k in metrics["level_accuracies"]
        if k >= 4
    )
    if deep_total > 0:
        print(f"{'Level 4+ Accuracy:':24s}{deep_correct / deep_total:.3f}")

    print()
    print(f"Score: {metrics['hierarchical_accuracy']:.3f}")


if __name__ == "__main__":
    main()
