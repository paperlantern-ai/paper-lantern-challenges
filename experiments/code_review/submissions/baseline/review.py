"""
submissions/baseline/review.py -- Code review using Gemini Flash 3.

Approach: Send each PR diff to Gemini with a detailed code review prompt.
Parse structured JSON output for file path, line number, and comment.
"""

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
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


def parse_diff_files(patch):
    """Extract the list of changed files and their new-side line ranges from a unified diff."""
    files = []
    current_file = None
    for line in patch.split("\n"):
        if line.startswith("diff --git"):
            # Extract b/ path
            m = re.search(r" b/(.+)$", line)
            if m:
                current_file = m.group(1)
                files.append(current_file)
    return files


def build_review_prompt(title, body, patch):
    """Build the prompt for Gemini to review a PR."""
    prompt = f"""You are an experienced code reviewer for open-source Python projects. Review the following pull request diff and identify specific issues that a human reviewer would flag.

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

    return prompt


def parse_response(response_text):
    """Parse Gemini's response into a list of comment dicts."""
    if not response_text:
        return []

    # Try to extract JSON array from the response
    text = response_text.strip()

    # Remove markdown code fences if present
    if text.startswith("```"):
        # Remove first line and last line
        lines = text.split("\n")
        # Find start and end of code block
        start = 1
        end = len(lines) - 1
        if lines[end].strip() == "```":
            text = "\n".join(lines[start:end])
        else:
            text = "\n".join(lines[start:])

    # Try to find JSON array in the text
    text = text.strip()
    if not text.startswith("["):
        # Try to find the array
        match = re.search(r"\[.*\]", text, re.DOTALL)
        if match:
            text = match.group(0)
        else:
            return []

    try:
        comments = json.loads(text)
    except json.JSONDecodeError:
        # Try to fix common issues
        try:
            text = re.sub(r",\s*\]", "]", text)
            text = re.sub(r",\s*}", "}", text)
            comments = json.loads(text)
        except json.JSONDecodeError:
            # Try to recover truncated JSON by extracting complete objects
            comments = []
            for m in re.finditer(r'\{[^{}]*"path"\s*:\s*"[^"]*"[^{}]*"line"\s*:\s*\d+[^{}]*"comment"\s*:\s*"[^"]*"[^{}]*\}', text):
                try:
                    obj = json.loads(m.group(0))
                    comments.append(obj)
                except json.JSONDecodeError:
                    continue
            if not comments:
                print(f"    Failed to parse JSON response")
                return []

    if not isinstance(comments, list):
        return []

    # Validate and clean comments
    valid = []
    for c in comments:
        if isinstance(c, dict) and "path" in c and "line" in c and "comment" in c:
            try:
                valid.append({
                    "path": str(c["path"]),
                    "line": int(c["line"]),
                    "comment": str(c["comment"]),
                })
            except (ValueError, TypeError):
                continue
    return valid


def review_pr(client, title, body, patch):
    """Review a PR and return a list of comments."""
    prompt = build_review_prompt(title, body, patch)
    response = client.generate(prompt, temperature=0, max_tokens=16384)
    comments = parse_response(response)
    return comments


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

    def process_one(sample):
        comments = review_pr(
            client,
            sample["title"],
            sample.get("body", ""),
            sample["patch"],
        )
        return {"id": sample["id"], "comments": comments}

    done = 0
    with open(output_path, "a") as f:
        with ThreadPoolExecutor(max_workers=8) as executor:
            futures = {executor.submit(process_one, s): s for s in todo}
            for future in as_completed(futures):
                pred = future.result()
                f.write(json.dumps(pred, ensure_ascii=False) + "\n")
                f.flush()
                done += 1
                print(f"  [{done}/{len(todo)}] {pred['id']}: {len(pred['comments'])} comments")

    print(f"Wrote predictions to {output_path}")

    stats_path = output_path.parent / "stats.json"
    client.save_stats(stats_path)


if __name__ == "__main__":
    main()
