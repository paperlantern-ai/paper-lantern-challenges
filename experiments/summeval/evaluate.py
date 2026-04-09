"""
evaluate.py -- Score a submission for the SummEval challenge.

Usage:
    python evaluate.py submissions/<name>/
    python evaluate.py submissions/<name>/ --predictions predictions.jsonl

Primary metric: Average Spearman correlation across 4 dimensions.
"""

import argparse
import json
import sys
from pathlib import Path
from scipy import stats as scipy_stats

EVAL_DIR = Path(__file__).parent / ".eval"
GROUND_TRUTH_FILE = EVAL_DIR / "ground_truth.jsonl"
DIMENSIONS = ["coherence", "consistency", "fluency", "relevance"]


def load_jsonl(path):
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def evaluate(submission_dir, predictions_file="predictions.jsonl", exclude_ids=None):
    if not GROUND_TRUTH_FILE.exists():
        print(f"Error: ground truth not found at {GROUND_TRUTH_FILE}")
        print("Run setup.py first.")
        sys.exit(1)

    gt_records = load_jsonl(GROUND_TRUTH_FILE)
    gt_by_id = {r["id"]: r for r in gt_records}

    pred_path = Path(submission_dir) / predictions_file
    if not pred_path.exists():
        print(f"Error: predictions not found at {pred_path}")
        sys.exit(1)

    pred_records = load_jsonl(pred_path)
    pred_by_id = {r["id"]: r for r in pred_records}

    # Exclude safety-blocked IDs
    exclude_ids = set(exclude_ids or [])
    if exclude_ids:
        gt_by_id = {k: v for k, v in gt_by_id.items() if k not in exclude_ids}
        pred_by_id = {k: v for k, v in pred_by_id.items() if k not in exclude_ids}

    total = len(gt_by_id)

    # Collect paired scores per dimension
    paired = {dim: {"gold": [], "pred": []} for dim in DIMENSIONS}
    evaluated = 0

    for sid, gt in gt_by_id.items():
        pred = pred_by_id.get(sid)
        if pred is None:
            continue
        evaluated += 1
        for dim in DIMENSIONS:
            gold_val = gt.get(dim)
            pred_val = pred.get(dim)
            if gold_val is not None and pred_val is not None:
                paired[dim]["gold"].append(float(gold_val))
                paired[dim]["pred"].append(float(pred_val))

    # Compute Spearman correlation per dimension
    correlations = {}
    for dim in DIMENSIONS:
        gold = paired[dim]["gold"]
        pred = paired[dim]["pred"]
        if len(gold) >= 2:
            corr, pval = scipy_stats.spearmanr(gold, pred)
            # NaN when one variable is constant (zero variance)
            correlations[dim] = corr if corr == corr else 0.0
        else:
            correlations[dim] = 0.0

    avg_corr = sum(correlations.values()) / len(correlations)

    # Print results
    print(f"=== SummEval Challenge Results ===")
    print(f"Submission: {submission_dir}")
    print()
    print(f"Summaries evaluated: {evaluated} / {total}")
    if evaluated < total:
        print(f"  ({total - evaluated} summaries missing predictions)")
    print()
    for dim in DIMENSIONS:
        print(f"{dim.capitalize()} Correlation:    {correlations[dim]:.3f}")
    print()
    print(f"Avg Spearman Correlation:   {avg_corr:.3f}")
    print()
    print(f"Score: {avg_corr:.3f}")

    return {
        "total": total,
        "evaluated": evaluated,
        **{f"{dim.capitalize()} Correlation": correlations[dim] for dim in DIMENSIONS},
        "Avg Spearman Correlation": avg_corr,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate SummEval submission")
    parser.add_argument("submission_dir", help="Path to submission directory")
    parser.add_argument("--predictions", default="predictions.jsonl",
                        help="Name of predictions file (default: predictions.jsonl)")
    parser.add_argument("--exclude", default=None,
                        help="Path to JSON file with list of IDs to exclude (e.g. blocked_ids.json)")
    args = parser.parse_args()

    exclude_ids = None
    if args.exclude:
        with open(args.exclude) as f:
            exclude_ids = json.load(f)

    evaluate(args.submission_dir, args.predictions, exclude_ids=exclude_ids)


if __name__ == "__main__":
    main()
