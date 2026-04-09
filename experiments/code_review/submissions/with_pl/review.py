"""
submissions/with_pl/review.py -- Consensus aggregation code review.

Approach (informed by Paper Lantern research):
- 3 independent review passes with the SAME comprehensive prompt
- Temperature=0.8 for stochastic diversity between passes
- Majority vote: keep only comments found by 2+ of 3 passes
- This boosts precision (false positives are random, true positives are consistent)

References:
- Benchmarking and Studying the LLM-based Code Review (2025) — arxiv:2509.01494
  Self-Agg with multiple passes: +43.67% F1, +118.83% recall
- Multi-role Consensus through LLMs Discussions (2024) — arxiv:2403.14274
"""

import argparse
import json
import re
from pathlib import Path

from shared.gemini import GeminiClient


def load_jsonl(path):
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def build_review_prompt(title, body, patch):
    """Build the review prompt — same comprehensive prompt used by baseline but refined."""
    return f"""You are an experienced code reviewer for open-source Python projects. Review the following pull request diff and identify specific issues that a human reviewer would flag.

## PR Title
{title}

## PR Description
{body or "(no description)"}

## Diff
```
{patch}
```

## Your Task

Identify concrete, actionable code review comments on the ADDED or MODIFIED code. Focus on:
- **Naming issues**: camelCase where snake_case is expected, misleading variable names (e.g. a variable named like a DataFrame but is actually a Series)
- **Code style**: missing pytest parametrize for repetitive tests, redundant variables, unnecessary complexity
- **Bugs or logic errors**: typos in identifiers, incorrect conditions, off-by-one errors, wrong arguments
- **Redundant code**: duplicate variables that could be consolidated, unnecessary intermediate values
- **Import style**: absolute vs relative imports where project convention differs
- **Design issues**: guard clauses preferred over deep nesting, poor separation of concerns
- **Stale artifacts**: TODO comments that are no longer relevant, outdated docstrings

For each issue, provide:
1. The exact file path as shown in the diff (e.g., `src/foo/bar.py`)
2. The line number in the NEW version of the file (the + side of the diff). Use the @@ hunk headers to calculate: new-side starts at the number after + in `@@ -X,Y +Z,W @@`. Context lines and additions increment; deletions do not.
3. A concise comment explaining the issue

Be selective: only flag issues that an experienced reviewer would actually comment on. Do NOT flag:
- Issues in deleted code (lines starting with -)
- Speculative concerns about code you cannot see in the diff
- Minor formatting or whitespace issues
- Things that are clearly intentional design choices

Respond with ONLY a JSON array of objects. Each object must have exactly these keys:
- "path": string (file path)
- "line": integer (new-side line number)
- "comment": string (review comment)

If there are no issues worth flagging, return an empty array: []

Respond with ONLY the JSON array, no other text."""


def parse_response(response_text):
    """Parse Gemini's response into a list of comment dicts."""
    if not response_text:
        return []

    text = response_text.strip()

    # Remove markdown code fences if present
    if text.startswith("```"):
        lines = text.split("\n")
        start = 1
        end = len(lines) - 1
        if end > start and lines[end].strip() == "```":
            text = "\n".join(lines[start:end])
        else:
            text = "\n".join(lines[start:])

    text = text.strip()
    if not text.startswith("["):
        match = re.search(r"\[.*\]", text, re.DOTALL)
        if match:
            text = match.group(0)
        else:
            return []

    try:
        comments = json.loads(text)
    except json.JSONDecodeError:
        try:
            text = re.sub(r",\s*\]", "]", text)
            text = re.sub(r",\s*}", "}", text)
            comments = json.loads(text)
        except json.JSONDecodeError:
            comments = []
            for m in re.finditer(
                r'\{[^{}]*"path"\s*:\s*"[^"]*"[^{}]*"line"\s*:\s*\d+[^{}]*"comment"\s*:\s*"[^"]*"[^{}]*\}',
                text,
            ):
                try:
                    obj = json.loads(m.group(0))
                    comments.append(obj)
                except json.JSONDecodeError:
                    continue
            if not comments:
                return []

    if not isinstance(comments, list):
        return []

    valid = []
    for c in comments:
        if isinstance(c, dict) and "path" in c and "line" in c and "comment" in c:
            try:
                valid.append(
                    {
                        "path": str(c["path"]),
                        "line": int(c["line"]),
                        "comment": str(c["comment"]),
                    }
                )
            except (ValueError, TypeError):
                continue
    return valid


def merge_comments(all_pass_comments, line_tolerance=5, min_votes=1):
    """Merge comments from multiple passes with vote counting.

    Deduplicates by (path, line±tolerance), tracks vote count.
    Only returns comments with >= min_votes appearances.
    """
    all_comments = []
    for pass_idx, pass_comments in enumerate(all_pass_comments):
        for c in pass_comments:
            c_copy = dict(c)
            c_copy["_pass"] = pass_idx
            all_comments.append(c_copy)

    if not all_comments:
        return []

    all_comments.sort(key=lambda c: (c["path"], c["line"]))

    merged = []
    for comment in all_comments:
        found_match = False
        for existing in merged:
            if (
                existing["path"] == comment["path"]
                and abs(existing["line"] - comment["line"]) <= line_tolerance
            ):
                existing["_votes"] = existing.get("_votes", 1) + 1
                existing["_passes"].add(comment["_pass"])
                if len(comment["comment"]) > len(existing["comment"]):
                    existing["comment"] = comment["comment"]
                    existing["line"] = comment["line"]
                found_match = True
                break
        if not found_match:
            comment["_votes"] = 1
            comment["_passes"] = {comment["_pass"]}
            merged.append(comment)

    # Filter by minimum votes and clean internal fields
    result = []
    for c in merged:
        if c.get("_votes", 1) >= min_votes:
            result.append({
                "path": c["path"],
                "line": c["line"],
                "comment": c["comment"],
            })
    return result


def main():
    parser = argparse.ArgumentParser(description="Review pull requests")
    parser.add_argument("--input", required=True, help="Path to test_samples.jsonl")
    parser.add_argument("--output", required=True, help="Path to write predictions.jsonl")
    args = parser.parse_args()

    client = GeminiClient()
    samples = load_jsonl(args.input)
    print(f"Loaded {len(samples)} PRs to review")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Resume support
    existing = set()
    if output_path.exists():
        for pred in load_jsonl(str(output_path)):
            existing.add(pred["id"])
        print(f"  Resuming: {len(existing)} already done")

    todo = [s for s in samples if s["id"] not in existing]
    print(f"  {len(todo)} PRs to process")

    if not todo:
        print("Nothing to do.")
        stats_path = output_path.parent / "stats.json"
        client.save_stats(stats_path)
        return

    NUM_PASSES = 3

    # Build all prompts: NUM_PASSES passes x N PRs (same prompt, different temperature samples)
    all_prompts = []
    for sample in todo:
        prompt = build_review_prompt(
            sample["title"],
            sample.get("body", ""),
            sample["patch"],
        )
        for pass_idx in range(NUM_PASSES):
            tag = f"{sample['id']}|||{pass_idx}"
            all_prompts.append((tag, prompt))

    print(f"  Sending {len(all_prompts)} prompts ({len(todo)} PRs x {NUM_PASSES} passes)")
    print(f"  Using 16 parallel workers, temperature=0.8")

    # Run all prompts in parallel with temperature=0.8 for diversity
    results = client.generate_batch(
        all_prompts,
        temperature=0.8,
        max_tokens=16384,
        max_workers=16,
    )

    # Group results by sample ID
    sample_results = {}
    for tag, response in results:
        sample_id, pass_idx_str = tag.split("|||")
        pass_idx = int(pass_idx_str)
        if sample_id not in sample_results:
            sample_results[sample_id] = {}
        sample_results[sample_id][pass_idx] = response

    # Process, merge, and write results
    with open(output_path, "a") as f:
        for sample in todo:
            sid = sample["id"]
            pass_responses = sample_results.get(sid, {})

            all_pass_comments = []
            for pass_idx in range(NUM_PASSES):
                response = pass_responses.get(pass_idx, "")
                comments = parse_response(response)
                all_pass_comments.append(comments)

            # Consensus merge: keep comments found by 2+ passes (majority vote)
            merged = merge_comments(all_pass_comments, line_tolerance=5, min_votes=2)

            pred = {"id": sid, "comments": merged}
            f.write(json.dumps(pred, ensure_ascii=False) + "\n")
            f.flush()

            total_raw = sum(len(pc) for pc in all_pass_comments)
            print(
                f"  {sid}: {total_raw} raw -> {len(merged)} merged "
                f"(passes: {[len(pc) for pc in all_pass_comments]})"
            )

    print(f"\nWrote predictions to {output_path}")
    stats_path = output_path.parent / "stats.json"
    client.save_stats(stats_path)


if __name__ == "__main__":
    main()
