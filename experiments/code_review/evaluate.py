"""
evaluate.py -- Score a submission for the Code Review challenge.

Usage:
    python evaluate.py submissions/<name>/
    python evaluate.py submissions/<name>/ --predictions predictions.jsonl

Primary metric: Comment-level F1 (location-based matching).

A predicted comment matches a reference comment if:
- Same file path (exact match)
- Line number within ±5 lines

Then:
- Precision = matched predictions / total predictions
- Recall = matched references / total references
- F1 = harmonic mean of precision and recall
"""

import argparse
import json
import sys
from pathlib import Path

EVAL_DIR = Path(__file__).parent / ".eval"
GROUND_TRUTH_FILE = EVAL_DIR / "ground_truth.jsonl"

LINE_TOLERANCE = 5


def load_jsonl(path):
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def match_comments(pred_comments, ref_comments, tolerance=LINE_TOLERANCE):
    """Match predicted comments to reference comments.

    Returns (num_matched_preds, num_matched_refs).
    Each reference can match at most one prediction and vice versa.
    Uses greedy matching: closest line distance first.
    """
    if not pred_comments or not ref_comments:
        return 0, 0

    # Build candidate matches: (distance, pred_idx, ref_idx)
    candidates = []
    for pi, pc in enumerate(pred_comments):
        for ri, rc in enumerate(ref_comments):
            if pc["path"] != rc["path"]:
                continue
            p_line = pc.get("line")
            r_line = rc.get("line")
            if p_line is None or r_line is None:
                continue
            dist = abs(int(p_line) - int(r_line))
            if dist <= tolerance:
                candidates.append((dist, pi, ri))

    # Greedy matching: pick closest first
    candidates.sort()
    matched_preds = set()
    matched_refs = set()
    for dist, pi, ri in candidates:
        if pi in matched_preds or ri in matched_refs:
            continue
        matched_preds.add(pi)
        matched_refs.add(ri)

    return len(matched_preds), len(matched_refs)


def evaluate(submission_dir, predictions_file="predictions.jsonl"):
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

    total_prs = len(gt_by_id)
    total_pred_comments = 0
    total_ref_comments = 0
    total_matched_preds = 0
    total_matched_refs = 0
    prs_evaluated = 0
    prs_with_matches = 0

    for pr_id, gt in gt_by_id.items():
        pred = pred_by_id.get(pr_id)
        if pred is None:
            total_ref_comments += len(gt.get("comments", []))
            continue

        prs_evaluated += 1
        pred_comments = pred.get("comments", [])
        ref_comments = gt.get("comments", [])

        total_pred_comments += len(pred_comments)
        total_ref_comments += len(ref_comments)

        matched_p, matched_r = match_comments(pred_comments, ref_comments)
        total_matched_preds += matched_p
        total_matched_refs += matched_r

        if matched_r > 0:
            prs_with_matches += 1

    # Compute metrics
    precision = total_matched_preds / total_pred_comments if total_pred_comments > 0 else 0.0
    recall = total_matched_refs / total_ref_comments if total_ref_comments > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    # Print results
    print(f"=== Code Review Challenge Results ===")
    print(f"Submission: {submission_dir}")
    print()
    print(f"PRs evaluated:           {prs_evaluated} / {total_prs}")
    if prs_evaluated < total_prs:
        print(f"  ({total_prs - prs_evaluated} PRs missing predictions)")
    print()
    print(f"Total predicted comments: {total_pred_comments}")
    print(f"Total reference comments: {total_ref_comments}")
    print(f"Matched predictions:      {total_matched_preds}")
    print(f"Matched references:       {total_matched_refs}")
    print()
    print(f"Precision:               {precision:.3f}")
    print(f"Recall:                  {recall:.3f}")
    print(f"F1:                      {f1:.3f}")
    print()
    print(f"PRs with ≥1 match:       {prs_with_matches} / {prs_evaluated}")
    print()
    print(f"Score: {f1:.3f}")

    return {
        "total": total_prs,
        "evaluated": prs_evaluated,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "Score": f1,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate Code Review submission")
    parser.add_argument("submission_dir", help="Path to submission directory")
    parser.add_argument("--predictions", default="predictions.jsonl",
                        help="Name of predictions file (default: predictions.jsonl)")
    args = parser.parse_args()

    evaluate(args.submission_dir, args.predictions)


if __name__ == "__main__":
    main()
