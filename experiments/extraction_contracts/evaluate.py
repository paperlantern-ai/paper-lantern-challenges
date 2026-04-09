"""
evaluate.py -- Score a submission for the contract clause extraction challenge.

Usage:
    python evaluate.py submissions/baseline/
    python evaluate.py submissions/baseline/ --exclude blocked_ids.json

Reads predictions.jsonl from the submission directory. Each line must have:
    {"id": "...", "answer": "extracted text", "is_impossible": false}

Computes SQuAD-style token-level F1 against gold answers.
"""

import argparse
import json
import re
import string
import sys
from collections import defaultdict
from pathlib import Path

EVAL_DIR = Path(__file__).parent / ".eval"


def load_jsonl(path):
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def normalize_answer(s):
    """Lower text, remove punctuation, articles, and extra whitespace."""
    def remove_articles(text):
        return re.sub(r'\b(a|an|the)\b', ' ', text)

    def white_space_fix(text):
        return ' '.join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return ''.join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def compute_f1(prediction, ground_truth):
    """Compute token-level F1 between prediction and gold answer."""
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(ground_truth).split()

    if not gold_tokens and not pred_tokens:
        return 1.0
    if not gold_tokens or not pred_tokens:
        return 0.0

    common = set(pred_tokens) & set(gold_tokens)
    num_same = sum(min(pred_tokens.count(w), gold_tokens.count(w)) for w in common)

    if num_same == 0:
        return 0.0

    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    f1 = 2 * precision * recall / (precision + recall)
    return f1


def compute_exact_match(prediction, ground_truth):
    """Check if prediction matches gold after normalization."""
    return normalize_answer(prediction) == normalize_answer(ground_truth)


def score_prediction(pred_answer, pred_impossible, gold_answers, gold_impossible):
    """Score a single prediction against gold standard.

    Returns (f1, exact_match, impossible_correct).
    """
    # Both say impossible
    if gold_impossible and pred_impossible:
        return 1.0, 1.0, True

    # Gold says impossible, prediction extracted something
    if gold_impossible and not pred_impossible:
        return 0.0, 0.0, False

    # Gold has answer, prediction says impossible
    if not gold_impossible and pred_impossible:
        return 0.0, 0.0, False

    # Both have answers — compare against all gold answers, take best
    if not gold_answers:
        return 0.0, 0.0, True

    best_f1 = 0.0
    best_em = 0.0
    for gold in gold_answers:
        f1 = compute_f1(pred_answer, gold)
        em = 1.0 if compute_exact_match(pred_answer, gold) else 0.0
        best_f1 = max(best_f1, f1)
        best_em = max(best_em, em)

    return best_f1, best_em, True  # impossible_correct=True (both say not impossible)


def evaluate(ground_truth_path, predictions_path, exclude_ids=None):
    gt_records = load_jsonl(ground_truth_path)
    pred_records = load_jsonl(predictions_path)

    gt_by_id = {r["id"]: r for r in gt_records}
    pred_by_id = {r["id"]: r for r in pred_records}

    # Exclude safety-blocked IDs
    exclude_ids = set(exclude_ids or [])
    if exclude_ids:
        gt_by_id = {k: v for k, v in gt_by_id.items() if k not in exclude_ids}

    total_f1 = 0.0
    total_em = 0.0
    total_impossible_correct = 0
    total_impossible = 0
    evaluated = 0
    missing = 0

    # Per-clause-type metrics
    clause_metrics = defaultdict(lambda: {"f1_sum": 0.0, "em_sum": 0.0, "count": 0})

    for doc_id, gt in gt_by_id.items():
        pred = pred_by_id.get(doc_id)

        gold_answers = gt.get("answers", [])
        gold_impossible = gt.get("is_impossible", False)

        # Extract clause type from ID (format: contractid__ClauseType)
        clause_type = "unknown"
        if "__" in doc_id:
            clause_type = doc_id.split("__", 1)[1].replace("_", " ")

        if gold_impossible:
            total_impossible += 1

        if pred is None:
            missing += 1
            # Score as 0
            clause_metrics[clause_type]["count"] += 1
            continue

        pred_answer = pred.get("answer", "")
        pred_impossible = pred.get("is_impossible", False)

        f1, em, imp_correct = score_prediction(
            pred_answer, pred_impossible, gold_answers, gold_impossible
        )

        total_f1 += f1
        total_em += em
        if imp_correct:
            total_impossible_correct += 1
        evaluated += 1

        clause_metrics[clause_type]["f1_sum"] += f1
        clause_metrics[clause_type]["em_sum"] += em
        clause_metrics[clause_type]["count"] += 1

    n = len(gt_by_id)
    avg_f1 = total_f1 / n if n > 0 else 0
    avg_em = total_em / n if n > 0 else 0
    impossible_acc = total_impossible_correct / n if n > 0 else 0

    return {
        "token_f1": avg_f1,
        "exact_match": avg_em,
        "impossible_accuracy": impossible_acc,
        "evaluated": evaluated,
        "missing": missing,
        "total": n,
        "total_impossible": total_impossible,
        "clause_metrics": dict(clause_metrics),
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate contract clause extraction predictions")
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

    print(f"=== Contract Clause Extraction Results ===")
    print(f"Submission: {submission_dir}")
    print()

    m = evaluate(ground_truth_path, predictions_path, exclude_ids=exclude_ids)

    print(f"  Items evaluated: {m['evaluated']}/{m['total']}")
    if m['missing'] > 0:
        print(f"  Warning: {m['missing']} items have no prediction (scored as 0)")
    print(f"  Impossible pairs: {m['total_impossible']}/{m['total']} ({m['total_impossible']/m['total']*100:.0f}%)")
    print()

    print(f"  --- Overall Metrics ---")
    print(f"  Token F1:            {m['token_f1']:.3f}")
    print(f"  Exact Match:         {m['exact_match']:.3f}")
    print(f"  Impossible Accuracy: {m['impossible_accuracy']:.3f}")
    print()

    # Per-clause-type breakdown (top 10 by count)
    print(f"  --- Per-Clause-Type F1 (top 15) ---")
    sorted_clauses = sorted(
        m['clause_metrics'].items(),
        key=lambda x: x[1]['count'],
        reverse=True
    )[:15]
    for clause, cm in sorted_clauses:
        avg_f1 = cm['f1_sum'] / cm['count'] if cm['count'] > 0 else 0
        print(f"  {clause:40s} F1={avg_f1:.3f}  (n={cm['count']})")

    print()
    print(f"Token F1: {m['token_f1']:.3f}")
    print(f"Exact Match: {m['exact_match']:.3f}")
    print(f"Score: {m['token_f1']:.3f}")


if __name__ == "__main__":
    main()
