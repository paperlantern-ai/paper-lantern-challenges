#!/usr/bin/env python3
"""
Test generation solution template.

Reads function source code from test_samples.jsonl, generates unit tests
using Gemini, and writes predictions to predictions.jsonl.
"""

import argparse
import json
from pathlib import Path

from shared.gemini import GeminiClient


def load_jsonl(path):
    records = []
    with open(path) as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


def build_prompt(sample: dict) -> str:
    """Build the LLM prompt for generating tests."""
    return f"""Write unit tests for this Python function. Output ONLY Python code, no explanations.

```python
{sample['source_code']}
```

Rules:
- Write test functions named test_*()
- The function is already in scope — do NOT import it, do NOT redefine it
- Use plain assert statements only
- Cover: happy paths, edge cases, boundary values, error handling, type edge cases
- Each test must be independent

Output ONLY Python test code. No markdown, no explanations, no comments outside the code.
"""


def parse_tests(response: str) -> str:
    """Extract test code from LLM response."""
    import re
    # Try to extract from markdown code fences first
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", response, re.DOTALL)
    if blocks:
        # Use the longest code block (most likely the full test suite)
        code = max(blocks, key=len)
        return code.strip()
    # Fallback: extract all def test_* function bodies
    code = response.strip()
    if code.startswith("```"):
        lines = code.split("\n")
        lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        code = "\n".join(lines)
    return code.strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to test_samples.jsonl")
    parser.add_argument("--output", required=True, help="Path to write predictions.jsonl")
    args = parser.parse_args()

    client = GeminiClient()
    samples = load_jsonl(args.input)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Resume support: skip already-processed IDs
    existing = set()
    if output_path.exists():
        for pred in load_jsonl(str(output_path)):
            existing.add(pred["id"])

    todo = [s for s in samples if s["id"] not in existing]
    done = len(existing)
    total = len(samples)

    print(f"Processing {len(todo)} functions ({done} already done, {total} total)")

    with open(output_path, "a") as f:
        for sample in todo:
            prompt = build_prompt(sample)
            response = client.generate(prompt, temperature=0, max_tokens=8192)
            test_code = parse_tests(response)

            prediction = {
                "id": sample["id"],
                "test_code": test_code,
            }

            f.write(json.dumps(prediction, ensure_ascii=False) + "\n")
            f.flush()

            done += 1
            # Count test functions
            test_count = sum(1 for line in test_code.split("\n")
                           if line.strip().startswith("def test_"))
            print(f"  [{done}/{total}] {sample['id']}: {test_count} tests")

    # Save API stats
    stats_path = output_path.parent / "stats.json"
    client.save_stats(str(stats_path))
    print(f"\nDone. Stats saved to {stats_path}")


if __name__ == "__main__":
    main()
