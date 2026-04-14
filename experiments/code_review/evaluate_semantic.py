"""
evaluate_semantic.py -- Score submissions using location matching + LLM-as-judge semantic matching.

Adds semantic matching for predictions that miss on location but may cover the same issue.

Scoring:
- Location match (same file, ±5 lines) = 1.0 credit (same as original)
- Semantic match (LLM judges "same issue") = 1.0 credit
- Each ref/pred can match at most once; location matches take priority

Usage:
    python evaluate_semantic.py submissions/<name>/
    python evaluate_semantic.py submissions/<name>/ submissions/<other>/  # compare multiple
"""

import argparse
import json
import sys
from pathlib import Path

from shared.gemini import GeminiClient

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


def location_match(pred_comments, ref_comments, tolerance=LINE_TOLERANCE):
    """Original location-based matching. Returns (matched_pred_set, matched_ref_set)."""
    if not pred_comments or not ref_comments:
        return set(), set()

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

    candidates.sort()
    matched_preds = set()
    matched_refs = set()
    for dist, pi, ri in candidates:
        if pi in matched_preds or ri in matched_refs:
            continue
        matched_preds.add(pi)
        matched_refs.add(ri)

    return matched_preds, matched_refs


JUDGE_PROMPT = """You are evaluating whether two code review comments identify the SAME issue in a pull request, even if they describe it differently or point to slightly different lines.

Reference comment (what a human reviewer wrote):
- File: {ref_path}
- Line: {ref_line}
- Comment: {ref_text}

Predicted comment (what an automated reviewer wrote):
- File: {pred_path}
- Line: {pred_line}
- Comment: {pred_comment}

Do these two comments identify the SAME underlying issue or concern?

Rules:
- "Same issue" means they point to the same problem, even if worded differently
- Comments on different files are almost never the same issue
- A generic best-practice comment (e.g., "add error handling") does NOT match a specific issue (e.g., "rename this variable")
- A comment about a bug at line 50 and a style comment at line 55 are NOT the same issue even if nearby
- Be strict: only say Yes if they clearly address the same specific concern

Answer Yes or No on the first line, then a brief reason."""


def build_judge_pairs(pred_comments, ref_comments, matched_preds, matched_refs):
    """Build (pred_idx, ref_idx) pairs to judge semantically.
    Only pairs that weren't already matched by location."""
    pairs = []
    for pi, pc in enumerate(pred_comments):
        if pi in matched_preds:
            continue
        for ri, rc in enumerate(ref_comments):
            if ri in matched_refs:
                continue
            # Only judge if same file (cross-file matches are almost never valid)
            if pc["path"] == rc["path"]:
                pairs.append((pi, ri))
    return pairs


def semantic_match_batch(client, pred_comments, ref_comments, ref_texts, pairs):
    """Run LLM judge on pairs, return additional (matched_pred, matched_ref) sets."""
    if not pairs:
        return set(), set()

    prompts = []
    for pi, ri in pairs:
        pc = pred_comments[pi]
        rc = ref_comments[ri]
        rt = ref_texts[ri] if ri < len(ref_texts) else ""
        prompt = JUDGE_PROMPT.format(
            ref_path=rc["path"],
            ref_line=rc["line"],
            ref_text=rt[:500],
            pred_path=pc["path"],
            pred_line=pc["line"],
            pred_comment=pc["comment"][:500],
        )
        prompts.append((f"{pi}_{ri}", prompt))

    responses = client.generate_batch(prompts, temperature=0, max_workers=25)

    # Parse responses, greedy match (first Yes wins)
    yes_pairs = []
    for tag, response in responses:
        pi_str, ri_str = tag.split("_")
        pi, ri = int(pi_str), int(ri_str)
        first_line = (response or "").strip().split("\n")[0].strip().lower()
        if first_line.startswith("yes"):
            yes_pairs.append((pi, ri))

    # Greedy assignment (each pred/ref at most once)
    matched_preds = set()
    matched_refs = set()
    for pi, ri in yes_pairs:
        if pi not in matched_preds and ri not in matched_refs:
            matched_preds.add(pi)
            matched_refs.add(ri)

    return matched_preds, matched_refs


def evaluate_submission(submission_dir, gt_by_id, client, predictions_file="predictions.jsonl"):
    pred_path = Path(submission_dir) / predictions_file
    if not pred_path.exists():
        print(f"Error: predictions not found at {pred_path}")
        return None

    pred_records = load_jsonl(pred_path)
    pred_by_id = {r["id"]: r for r in pred_records}

    total_prs = len(gt_by_id)
    total_pred = 0
    total_ref = 0
    loc_matched_p = 0
    loc_matched_r = 0
    sem_matched_p = 0
    sem_matched_r = 0
    prs_evaluated = 0

    # Collect all judge prompts across all PRs for batching
    all_judge_work = []  # (pr_id, pred_comments, ref_comments, ref_texts, pairs, loc_mp, loc_mr)

    for pr_id, gt in gt_by_id.items():
        pred = pred_by_id.get(pr_id)
        ref_comments = gt.get("comments", [])
        total_ref += len(ref_comments)

        if pred is None:
            continue

        prs_evaluated += 1
        pred_comments = pred.get("comments", [])
        total_pred += len(pred_comments)

        # Step 1: Location match
        mp, mr = location_match(pred_comments, ref_comments)
        loc_matched_p += len(mp)
        loc_matched_r += len(mr)

        # Step 2: Build semantic judge pairs for unmatched
        ref_texts = [c.get("text", "") for c in ref_comments]
        pairs = build_judge_pairs(pred_comments, ref_comments, mp, mr)

        if pairs:
            all_judge_work.append((pr_id, pred_comments, ref_comments, ref_texts, pairs, mp, mr))

    # Run all semantic judging
    if all_judge_work:
        # Flatten all pairs into one big batch
        all_prompts = []
        pair_map = []  # tracks (work_idx, pi, ri) for each prompt

        for work_idx, (pr_id, pred_comments, ref_comments, ref_texts, pairs, mp, mr) in enumerate(all_judge_work):
            for pi, ri in pairs:
                pc = pred_comments[pi]
                rc = ref_comments[ri]
                rt = ref_texts[ri] if ri < len(ref_texts) else ""
                prompt = JUDGE_PROMPT.format(
                    ref_path=rc["path"],
                    ref_line=rc["line"],
                    ref_text=rt[:500],
                    pred_path=pc["path"],
                    pred_line=pc["line"],
                    pred_comment=pc["comment"][:500],
                )
                tag = f"{work_idx}_{pi}_{ri}"
                all_prompts.append((tag, prompt))
                pair_map.append((work_idx, pi, ri))

        print(f"  Semantic judging: {len(all_prompts)} pairs across {len(all_judge_work)} PRs...")
        responses = client.generate_batch(all_prompts, temperature=0, max_workers=25)

        # Parse responses
        yes_by_work = {}  # work_idx -> [(pi, ri)]
        for (tag, response) in responses:
            parts = tag.split("_")
            work_idx, pi, ri = int(parts[0]), int(parts[1]), int(parts[2])
            first_line = (response or "").strip().split("\n")[0].strip().lower()
            if first_line.startswith("yes"):
                yes_by_work.setdefault(work_idx, []).append((pi, ri))

        # Greedy assign per PR
        for work_idx, (pr_id, pred_comments, ref_comments, ref_texts, pairs, loc_mp, loc_mr) in enumerate(all_judge_work):
            sem_mp = set()
            sem_mr = set()
            for pi, ri in yes_by_work.get(work_idx, []):
                if pi not in loc_mp and pi not in sem_mp and ri not in loc_mr and ri not in sem_mr:
                    sem_mp.add(pi)
                    sem_mr.add(ri)
            sem_matched_p += len(sem_mp)
            sem_matched_r += len(sem_mr)

    # Compute metrics
    total_matched_p = loc_matched_p + sem_matched_p
    total_matched_r = loc_matched_r + sem_matched_r

    loc_precision = loc_matched_p / total_pred if total_pred else 0
    loc_recall = loc_matched_r / total_ref if total_ref else 0
    loc_f1 = 2 * loc_precision * loc_recall / (loc_precision + loc_recall) if (loc_precision + loc_recall) else 0

    precision = total_matched_p / total_pred if total_pred else 0
    recall = total_matched_r / total_ref if total_ref else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0

    return {
        "name": str(submission_dir),
        "preds": total_pred,
        "refs": total_ref,
        "loc_matched": loc_matched_r,
        "sem_matched": sem_matched_r,
        "total_matched": total_matched_r,
        "loc_P": loc_precision,
        "loc_R": loc_recall,
        "loc_F1": loc_f1,
        "P": precision,
        "R": recall,
        "F1": f1,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate with semantic matching")
    parser.add_argument("submission_dirs", nargs="+", help="Submission directories to evaluate")
    parser.add_argument("--predictions", default="predictions.jsonl")
    args = parser.parse_args()

    if not GROUND_TRUTH_FILE.exists():
        print(f"Error: ground truth not found at {GROUND_TRUTH_FILE}")
        sys.exit(1)

    gt_records = load_jsonl(GROUND_TRUTH_FILE)
    gt_by_id = {r["id"]: r for r in gt_records}

    client = GeminiClient()
    results = []

    for sub_dir in args.submission_dirs:
        print(f"\n=== Evaluating {sub_dir} ===")
        result = evaluate_submission(sub_dir, gt_by_id, client, args.predictions)
        if result:
            results.append(result)

    # Print comparison table
    print("\n" + "=" * 90)
    print(f"{'Submission':30s} | {'Preds':>5s} | {'Loc':>3s} | {'Sem':>3s} | {'Tot':>3s} | {'Loc_F1':>6s} | {'P':>5s} | {'R':>5s} | {'F1':>6s}")
    print("-" * 90)
    for r in results:
        name = Path(r["name"]).name
        print(f"{name:30s} | {r['preds']:5d} | {r['loc_matched']:3d} | {r['sem_matched']:3d} | {r['total_matched']:3d} | {r['loc_F1']:6.3f} | {r['P']:5.3f} | {r['R']:5.3f} | {r['F1']:6.3f}")

    print()
    client.save_stats("evaluate_semantic_stats.json")


if __name__ == "__main__":
    main()
