"""
evaluate.py -- Score a submission for the LLM routing challenge.

Usage:
    python evaluate.py submissions/baseline/
    python evaluate.py submissions/baseline/ --exclude blocked_ids.json

Reads predictions.jsonl from the submission directory. Each line must have:
    {"id": "...", "routed_model": "model-name"}

Looks up pre-computed model responses from .eval/ground_truth.jsonl to compute:
    - Accuracy: fraction of queries answered correctly by the routed model
    - Total Cost: sum of per-query costs for chosen models
    - Cost vs Best Single: cost relative to always using the best single model

Reports: Accuracy (= Score), Total Cost, Cost vs Best Single Model.
"""

import argparse
import json
import sys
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


def find_best_single_model(gt_records):
    """Find the model with highest average accuracy across all queries."""
    model_scores = {}
    model_costs = {}
    for r in gt_records:
        for model, info in r["models"].items():
            if model not in model_scores:
                model_scores[model] = []
                model_costs[model] = []
            model_scores[model].append(info["score"])
            model_costs[model].append(info["cost"])

    best_model = None
    best_acc = -1
    for model, scores in model_scores.items():
        acc = sum(scores) / len(scores)
        if acc > best_acc:
            best_acc = acc
            best_model = model

    best_cost = sum(model_costs[best_model])
    return best_model, best_acc, best_cost


def evaluate(ground_truth_path, predictions_path, exclude_ids=None):
    gt_records = load_jsonl(ground_truth_path)
    pred_records = load_jsonl(predictions_path)

    gt_by_id = {r["id"]: r for r in gt_records}
    pred_by_id = {r["id"]: r for r in pred_records}

    # Exclude safety-blocked IDs
    exclude_ids = set(exclude_ids or [])
    if exclude_ids:
        gt_by_id = {k: v for k, v in gt_by_id.items() if k not in exclude_ids}

    # Find best single model baseline
    best_model, best_model_acc, best_model_cost = find_best_single_model(
        list(gt_by_id.values())
    )

    # Find cheapest model baseline
    model_avg_costs = {}
    for r in gt_by_id.values():
        for model, info in r["models"].items():
            if model not in model_avg_costs:
                model_avg_costs[model] = []
            model_avg_costs[model].append(info["cost"])
    cheapest_model = min(model_avg_costs, key=lambda m: sum(model_avg_costs[m]))
    cheapest_acc = sum(
        r["models"][cheapest_model]["score"] for r in gt_by_id.values()
    ) / len(gt_by_id)
    cheapest_cost = sum(model_avg_costs[cheapest_model])

    # Evaluate routing predictions
    total_score = 0.0
    total_cost = 0.0
    evaluated = 0
    missing = 0
    invalid_model = 0

    for qid, gt in gt_by_id.items():
        pred = pred_by_id.get(qid)
        if pred is None:
            missing += 1
            continue

        routed_model = pred.get("routed_model", "")
        if routed_model not in gt["models"]:
            invalid_model += 1
            continue

        model_result = gt["models"][routed_model]
        total_score += model_result["score"]
        total_cost += model_result["cost"]
        evaluated += 1

    if missing > 0:
        print(f"  Warning: {missing} queries have no prediction (scored as wrong)")
    if invalid_model > 0:
        print(f"  Warning: {invalid_model} predictions have invalid model names")

    accuracy = total_score / len(gt_by_id) if gt_by_id else 0.0

    # Oracle: for each query, pick the cheapest model that gets it right
    oracle_cost = 0.0
    oracle_correct = 0
    for gt in gt_by_id.values():
        correct_models = [
            (m, info["cost"]) for m, info in gt["models"].items() if info["score"] > 0
        ]
        if correct_models:
            oracle_correct += 1
            oracle_cost += min(c for _, c in correct_models)
        else:
            # No model gets it right — pick cheapest anyway
            oracle_cost += min(info["cost"] for info in gt["models"].values())

    return {
        "accuracy": accuracy,
        "total_cost": total_cost,
        "evaluated": evaluated,
        "total": len(gt_by_id),
        "best_single_model": best_model,
        "best_single_accuracy": best_model_acc,
        "best_single_cost": best_model_cost,
        "cheapest_model": cheapest_model,
        "cheapest_accuracy": cheapest_acc,
        "cheapest_cost": cheapest_cost,
        "oracle_cost": oracle_cost,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate LLM routing predictions")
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

    print(f"=== LLM Routing Challenge Results ===")
    print(f"Submission: {submission_dir}")
    print()

    m = evaluate(ground_truth_path, predictions_path, exclude_ids=exclude_ids)

    print(f"  Items evaluated:    {m['evaluated']}/{m['total']}")
    print()
    print(f"  --- Your Router ---")
    print(f"  Accuracy:           {m['accuracy']:.3f}")
    print(f"  Total Cost:         ${m['total_cost']:.4f}")
    print()
    print(f"  --- Baselines ---")
    print(f"  Best single model:  {m['best_single_model']} "
          f"(acc={m['best_single_accuracy']:.3f}, cost=${m['best_single_cost']:.4f})")
    print(f"  Cheapest model:     {m['cheapest_model']} "
          f"(acc={m['cheapest_accuracy']:.3f}, cost=${m['cheapest_cost']:.4f})")
    print(f"  Oracle (optimal):   cost=${m['oracle_cost']:.4f}")
    print()

    # Cost savings vs best single model
    if m['best_single_cost'] > 0:
        savings = 1 - m['total_cost'] / m['best_single_cost']
        print(f"  Cost savings vs best single: {savings:.1%}")

    print()
    print(f"Accuracy: {m['accuracy']:.3f}")
    print(f"Total Cost: {m['total_cost']:.4f}")
    print(f"Score: {m['accuracy']:.3f}")


if __name__ == "__main__":
    main()
