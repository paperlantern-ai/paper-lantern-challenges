"""
judge.py -- LLM-as-judge for summary evaluation on 4 dimensions.

Uses Gemini Flash 3 to score summaries on coherence, consistency, fluency, and relevance.
"""

import argparse
import json
import re
from pathlib import Path

from shared.gemini import GeminiClient, SafetyBlockedError


def load_jsonl(path):
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


JUDGE_PROMPT = """You are an expert summary evaluator. Score the following summary on four quality dimensions.

## Source Article
{source_text}

## Summary to Evaluate
{summary}

## Reference Summaries (for comparison)
{references}

## Scoring Rubric

Rate each dimension on a 1-5 scale (integers or one decimal like 3.5).

### Coherence (1-5): Structure and organization
- 1: Completely incoherent, no logical flow whatsoever
- 2: Poor structure — ideas are disjointed, repetitive, or sentences seem randomly ordered
- 3: Somewhat organized but with noticeable issues (repetition, awkward ordering, missing transitions)
- 4: Well-organized with only minor issues, mostly logical progression
- 5: Perfectly structured, smooth transitions, excellent logical flow

### Consistency (1-5): Factual alignment with the source article
IMPORTANT: Only penalize for CLEAR factual errors — statements that directly contradict or are not supported by the source article. If the summary only uses information from the source, it is consistent.
- 1: Mostly fabricated content or major contradictions with the source
- 2: Multiple clear factual errors or hallucinated claims not in the source
- 3: One or two factual inaccuracies or misleading statements
- 4: Very minor factual issues (e.g., slight imprecision in numbers/names)
- 5: All information in the summary is supported by the source article

### Fluency (1-5): Language quality and readability
IMPORTANT: Focus on grammar, spelling, and readability. Machine-generated text is usually grammatically correct. Only lower for CLEAR problems.
- 1: Incomprehensible text
- 2: Severe grammar/spelling issues making it hard to read
- 3: Multiple noticeable grammar issues or very awkward phrasing
- 4: Well-written with only minor issues (e.g., missing capitalization at start, minor awkwardness)
- 5: Natural, grammatical, easy to read

### Relevance (1-5): Coverage of important content from the source
Compare the summary against the source article and reference summaries. Does it capture the most important information?
- 1: Completely misses the main topic
- 2: Mentions the topic but misses most key information
- 3: Covers the main topic but misses several important details that references capture
- 4: Captures most important information, minor omissions compared to references
- 5: Comprehensively covers all key information from the source

## Calibration Guidelines
- Consistency scores are typically HIGH (4-5) for most machine summaries. ~85% of summaries are fully consistent (score 5). Reserve scores below 4 for clear factual errors only.
- Fluency scores are typically HIGH (4-5). ~80% of summaries are fluent (score 5). Reserve scores below 4 for clear grammar/readability problems.
- Coherence has the widest range. Many summaries have structural problems (repetition, poor ordering). Typical range is 2-5.
- Relevance typically ranges 2-5. Compare carefully against what the reference summaries chose to include.

## Instructions
Analyze each dimension carefully. Then provide your final scores.

You MUST end your response with EXACTLY this format:
SCORES: coherence=X, consistency=X, fluency=X, relevance=X"""


def parse_scores(response_text):
    """Extract scores from the model response."""
    # Look for the SCORES: line
    match = re.search(
        r'SCORES:\s*coherence\s*=\s*([0-9.]+)\s*,\s*consistency\s*=\s*([0-9.]+)\s*,\s*fluency\s*=\s*([0-9.]+)\s*,\s*relevance\s*=\s*([0-9.]+)',
        response_text,
        re.IGNORECASE
    )
    if match:
        return {
            "coherence": float(match.group(1)),
            "consistency": float(match.group(2)),
            "fluency": float(match.group(3)),
            "relevance": float(match.group(4)),
        }
    return None


def clamp(val, lo=1.0, hi=5.0):
    return max(lo, min(hi, val))


def judge_summary(client, source_text, summary, references):
    """Score a summary on 4 dimensions using Gemini."""
    refs_text = "\n".join(f"- {r}" for r in references[:5])  # limit to 5 refs

    prompt = JUDGE_PROMPT.format(
        source_text=source_text,
        summary=summary,
        references=refs_text,
    )

    try:
        response = client.generate(prompt, temperature=0)
    except SafetyBlockedError:
        print(f"    WARNING: Safety blocked, using defaults")
        return {"coherence": 3.0, "consistency": 5.0, "fluency": 5.0, "relevance": 3.5}

    scores = parse_scores(response)
    if scores is None:
        # Retry once with explicit instruction
        try:
            response = client.generate(
                prompt + "\n\nIMPORTANT: You must include the SCORES: line at the end.",
                temperature=0,
            )
        except SafetyBlockedError:
            print(f"    WARNING: Safety blocked on retry, using defaults")
            return {"coherence": 3.0, "consistency": 5.0, "fluency": 5.0, "relevance": 3.5}
        scores = parse_scores(response)

    if scores is None:
        print(f"    WARNING: Could not parse scores, using defaults")
        return {"coherence": 3.0, "consistency": 5.0, "fluency": 5.0, "relevance": 3.5}

    # Clamp to valid range
    return {k: clamp(v) for k, v in scores.items()}


def main():
    parser = argparse.ArgumentParser(description="Judge summary quality")
    parser.add_argument("--input", required=True, help="Path to test_samples.jsonl")
    parser.add_argument("--output", required=True, help="Path to write predictions.jsonl")
    args = parser.parse_args()

    client = GeminiClient()
    samples = load_jsonl(args.input)
    print(f"Loaded {len(samples)} summaries to judge")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Resume support
    existing = set()
    if output_path.exists():
        for pred in load_jsonl(str(output_path)):
            existing.add(pred["id"])
        print(f"  Resuming: {len(existing)} already done")

    with open(output_path, "a") as f:
        for i, sample in enumerate(samples):
            if sample["id"] in existing:
                continue

            scores = judge_summary(
                client,
                sample["source_text"],
                sample["summary"],
                sample.get("references", []),
            )

            pred = {"id": sample["id"], **scores}
            f.write(json.dumps(pred, ensure_ascii=False) + "\n")
            f.flush()

            if (i + 1) % 10 == 0:
                print(f"  Judged {i + 1} / {len(samples)}")

    print(f"Wrote predictions to {output_path}")

    stats_path = output_path.parent / "stats.json"
    client.save_stats(stats_path)


if __name__ == "__main__":
    main()
