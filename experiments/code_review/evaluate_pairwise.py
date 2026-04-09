"""
evaluate_pairwise.py -- Pairwise comparison of two submission reviews using LLM judge.

For each PR, shows both reviews to the judge and asks: which is more useful?
Evaluates on: actionability, specificity, coverage, relevance, severity awareness.

Usage:
    python evaluate_pairwise.py submissions/baseline submissions/with_pl
"""

import argparse
import json
import random
import sys
from pathlib import Path

from shared.gemini import GeminiClient

EVAL_DIR = Path(__file__).parent / ".eval"
GROUND_TRUTH_FILE = EVAL_DIR / "ground_truth.jsonl"


def load_jsonl(path):
    return [json.loads(l) for l in open(path) if l.strip()]


JUDGE_PROMPT = """You are a senior software engineer evaluating two automated code reviews of the same pull request. Your job is to decide which review would be MORE USEFUL to the PR author.

## Pull Request
Title: {title}
Description: {body}

## Diff
{diff}

## Review A
{review_a}

## Review B
{review_b}

## Evaluation Criteria

Rate each review on these dimensions (1-5 scale), then pick an overall winner.

1. **Actionability**: Are comments specific enough that the developer knows exactly what to change? (vs vague "consider improving this")
2. **Relevance**: Do comments address real issues in the CHANGED code? (vs generic best practices or issues in unchanged code)
3. **Severity**: Does the review prioritize important issues (bugs, logic errors, breaking changes) over trivial ones (style nits)?
4. **Specificity**: Do comments reference exact lines and explain WHY something is wrong? (vs hand-wavy concerns)
5. **Signal-to-noise**: Is every comment worth reading? (vs flooding with marginal observations)

## Output Format

Output EXACTLY this format:

Review A scores: actionability=X relevance=X severity=X specificity=X signal_to_noise=X
Review B scores: actionability=X relevance=X severity=X specificity=X signal_to_noise=X
Winner: A or B or Tie
Reason: one sentence explaining why
"""


def format_review(comments):
    if not comments:
        return "(no comments)"
    lines = []
    for c in comments:
        lines.append(f"- {c['path']}:{c['line']} — {c['comment']}")
    return "\n".join(lines)


def parse_judge_response(response):
    """Parse structured judge output."""
    result = {"a_scores": {}, "b_scores": {}, "winner": "tie", "reason": ""}

    for line in response.strip().split("\n"):
        line = line.strip()
        if line.startswith("Review A scores:"):
            for pair in line.replace("Review A scores:", "").strip().split():
                if "=" in pair:
                    k, v = pair.split("=")
                    try:
                        result["a_scores"][k] = int(v)
                    except ValueError:
                        pass
        elif line.startswith("Review B scores:"):
            for pair in line.replace("Review B scores:", "").strip().split():
                if "=" in pair:
                    k, v = pair.split("=")
                    try:
                        result["b_scores"][k] = int(v)
                    except ValueError:
                        pass
        elif line.startswith("Winner:"):
            w = line.replace("Winner:", "").strip().lower()
            if "a" in w and "b" not in w:
                result["winner"] = "a"
            elif "b" in w and "a" not in w:
                result["winner"] = "b"
            else:
                result["winner"] = "tie"
        elif line.startswith("Reason:"):
            result["reason"] = line.replace("Reason:", "").strip()

    return result


def main():
    parser = argparse.ArgumentParser(description="Pairwise review comparison")
    parser.add_argument("submission_a", help="First submission directory")
    parser.add_argument("submission_b", help="Second submission directory")
    parser.add_argument("--predictions", default="predictions.jsonl")
    parser.add_argument("--sample", type=int, default=0, help="Sample N PRs (0=all)")
    args = parser.parse_args()

    # Load test samples for diff/title/body
    test_path = Path(__file__).parent / "data" / "test_samples.jsonl"
    test_samples = {s["id"]: s for s in load_jsonl(test_path)}

    preds_a = {p["id"]: p for p in load_jsonl(str(Path(args.submission_a) / args.predictions))}
    preds_b = {p["id"]: p for p in load_jsonl(str(Path(args.submission_b) / args.predictions))}

    # Only compare PRs where both have predictions
    common_ids = sorted(set(preds_a.keys()) & set(preds_b.keys()) & set(test_samples.keys()))

    if args.sample > 0 and args.sample < len(common_ids):
        random.seed(42)
        common_ids = random.sample(common_ids, args.sample)

    print(f"Comparing {len(common_ids)} PRs:")
    print(f"  A = {args.submission_a}")
    print(f"  B = {args.submission_b}")

    # Randomize which submission is shown as A vs B per PR to avoid position bias
    random.seed(123)
    swap_flags = {sid: random.random() < 0.5 for sid in common_ids}

    client = GeminiClient()

    # Build all prompts
    prompts = []
    for sid in common_ids:
        s = test_samples[sid]
        ca = preds_a[sid].get("comments", [])
        cb = preds_b[sid].get("comments", [])

        # Swap to remove position bias
        if swap_flags[sid]:
            review_a, review_b = format_review(cb), format_review(ca)
        else:
            review_a, review_b = format_review(ca), format_review(cb)

        diff = s["patch"]
        if len(diff) > 12000:
            diff = diff[:12000] + "\n... (truncated)"
        body = s.get("body", "") or ""
        if len(body) > 300:
            body = body[:300] + "..."

        prompt = JUDGE_PROMPT.format(
            title=s["title"],
            body=body,
            diff=diff,
            review_a=review_a,
            review_b=review_b,
        )
        prompts.append((sid, prompt))

    print(f"  Judging {len(prompts)} pairs (batched)...")
    responses = client.generate_batch(prompts, temperature=0, max_workers=25)

    # Parse results, un-swap
    a_wins = 0
    b_wins = 0
    ties = 0
    dim_totals_a = {}
    dim_totals_b = {}
    reasons = []

    for sid, response in responses:
        result = parse_judge_response(response)

        # Un-swap: if we swapped, "A" in judge output = submission B
        if swap_flags[sid]:
            actual_winner = {"a": "b", "b": "a", "tie": "tie"}[result["winner"]]
            actual_a_scores = result["b_scores"]
            actual_b_scores = result["a_scores"]
        else:
            actual_winner = result["winner"]
            actual_a_scores = result["a_scores"]
            actual_b_scores = result["b_scores"]

        if actual_winner == "a":
            a_wins += 1
        elif actual_winner == "b":
            b_wins += 1
        else:
            ties += 1

        for dim, score in actual_a_scores.items():
            dim_totals_a[dim] = dim_totals_a.get(dim, 0) + score
        for dim, score in actual_b_scores.items():
            dim_totals_b[dim] = dim_totals_b.get(dim, 0) + score

        if actual_winner != "tie":
            reasons.append((sid[:40], actual_winner, result["reason"]))

    n = len(common_ids)
    name_a = Path(args.submission_a).name
    name_b = Path(args.submission_b).name

    print(f"\n{'='*70}")
    print(f"PAIRWISE RESULTS: {name_a} vs {name_b}")
    print(f"{'='*70}")
    print(f"\n  {name_a} wins: {a_wins}/{n} ({100*a_wins/n:.0f}%)")
    print(f"  {name_b} wins: {b_wins}/{n} ({100*b_wins/n:.0f}%)")
    print(f"  Ties:          {ties}/{n} ({100*ties/n:.0f}%)")

    print(f"\nPer-dimension averages (1-5 scale):")
    dims = sorted(set(list(dim_totals_a.keys()) + list(dim_totals_b.keys())))
    print(f"  {'Dimension':20s}  {name_a:>8s}  {name_b:>8s}  {'Delta':>6s}")
    print(f"  {'-'*50}")
    for dim in dims:
        avg_a = dim_totals_a.get(dim, 0) / n
        avg_b = dim_totals_b.get(dim, 0) / n
        delta = avg_b - avg_a
        marker = "←" if delta < -0.1 else ("→" if delta > 0.1 else "=")
        print(f"  {dim:20s}  {avg_a:8.2f}  {avg_b:8.2f}  {delta:+5.2f} {marker}")

    print(f"\nSample reasons ({name_b} wins):")
    for sid, winner, reason in reasons:
        if winner == "b":
            print(f"  {sid}: {reason[:100]}")
        if sum(1 for _, w, _ in reasons if w == "b") >= 5:
            break

    print(f"\nSample reasons ({name_a} wins):")
    for sid, winner, reason in reasons:
        if winner == "a":
            print(f"  {sid}: {reason[:100]}")
        if sum(1 for _, w, _ in reasons if w == "a") >= 5:
            break

    print()
    client.save_stats("evaluate_pairwise_stats.json")


if __name__ == "__main__":
    main()
