"""
evaluate.py -- Score a single-dataset submission for the few-shot selection challenge.

Usage:
    python evaluate.py submissions/baseline/cfpb/
    python evaluate.py submissions/baseline/cwe/ --exclude blocked_ids.json

The dataset name is inferred from the submission directory name (last component).
Ground truth is loaded from .eval/<dataset>/ground_truth.jsonl.

Reports: Macro-F1, Accuracy, Score (= Macro-F1).
"""

import argparse
import json
import sys
from pathlib import Path

EVAL_DIR = Path(__file__).parent / ".eval"


def load_jsonl(path):
    """Load a JSONL file into a list of dicts."""
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def compute_macro_f1(true_labels, pred_labels):
    """Compute macro-F1 from parallel lists of true and predicted labels."""
    all_labels = set(true_labels) | set(pred_labels)

    f1_scores = []
    per_class = {}

    for label in sorted(all_labels):
        tp = sum(1 for t, p in zip(true_labels, pred_labels) if t == label and p == label)
        fp = sum(1 for t, p in zip(true_labels, pred_labels) if t != label and p == label)
        fn = sum(1 for t, p in zip(true_labels, pred_labels) if t == label and p != label)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        f1_scores.append(f1)
        per_class[label] = {"precision": precision, "recall": recall, "f1": f1, "support": tp + fn}

    macro_f1 = sum(f1_scores) / len(f1_scores) if f1_scores else 0.0
    return macro_f1, per_class


def compute_accuracy(true_labels, pred_labels):
    """Compute simple accuracy."""
    if not true_labels:
        return 0.0
    correct = sum(1 for t, p in zip(true_labels, pred_labels) if t == p)
    return correct / len(true_labels)


def evaluate(ground_truth_path, predictions_path, exclude_ids=None):
    """Run evaluation for a single dataset and return metrics dict."""
    gt_records = load_jsonl(ground_truth_path)
    pred_records = load_jsonl(predictions_path)

    # Index by ID
    gt_by_id = {r["id"]: r for r in gt_records}
    pred_by_id = {r["id"]: r.get("predicted_label", "") for r in pred_records}

    # Exclude safety-blocked IDs
    exclude_ids = set(exclude_ids or [])
    if exclude_ids:
        gt_by_id = {k: v for k, v in gt_by_id.items() if k not in exclude_ids}
        pred_by_id = {k: v for k, v in pred_by_id.items() if k not in exclude_ids}

    true_labels = []
    pred_labels = []

    for pid, gt_record in gt_by_id.items():
        true_label = gt_record["label"].strip()
        pred_label = pred_by_id.get(pid, "").strip()

        true_labels.append(true_label)
        pred_labels.append(pred_label)

    # Check for missing predictions
    total_predicted = sum(1 for p in pred_labels if p)
    missing = len(true_labels) - total_predicted
    if missing > 0:
        print(f"  Warning: {missing} items have no prediction (scored as wrong)")

    macro_f1, per_class = compute_macro_f1(true_labels, pred_labels)
    accuracy = compute_accuracy(true_labels, pred_labels)

    return {
        "macro_f1": macro_f1,
        "accuracy": accuracy,
        "total": len(true_labels),
        "per_class": per_class,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate few-shot selection predictions")
    parser.add_argument("submission_dir", help="Path to per-dataset submission directory (e.g. submissions/baseline/cfpb/)")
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

    # Infer dataset from submission directory name
    dataset = submission_dir.name
    ground_truth_path = EVAL_DIR / dataset / "ground_truth.jsonl"

    if not ground_truth_path.exists():
        print(f"Error: Ground truth not found at {ground_truth_path}")
        print(f"  (Inferred dataset '{dataset}' from submission dir)")
        print("Run 'python setup.py' first to download the data.")
        sys.exit(1)

    if not predictions_path.exists():
        print(f"Error: Predictions not found at {predictions_path}")
        sys.exit(1)

    exclude_ids = None
    if args.exclude:
        with open(args.exclude) as f:
            exclude_ids = json.load(f)

    print(f"=== Few-Shot Selection Challenge Results ===")
    print(f"Submission: {submission_dir}")
    print(f"Dataset:    {dataset}")
    print()

    metrics = evaluate(ground_truth_path, predictions_path, exclude_ids=exclude_ids)

    print(f"  Items evaluated:  {metrics['total']}")
    print(f"Macro-F1: {metrics['macro_f1']:.3f}")
    print(f"Accuracy: {metrics['accuracy']:.3f}")
    print()
    print(f"Score: {metrics['macro_f1']:.3f}")


if __name__ == "__main__":
    main()
