"""
judge.py -- LLM-as-judge for summary evaluation using dimension-specific
prompts with sub-criteria decomposition and multi-pass ensemble averaging.

Approach informed by Paper Lantern research:
- HypoEval (arxiv:2504.07174): decompose each dimension into sub-criteria
  for more nuanced evaluation within a single prompt
- Multi-evidence scoring (arxiv:2403.16950): run multiple passes and aggregate
  to reduce noise and improve ranking consistency  
- Calibration-aware prompting: align score distributions with known training
  data distributions to avoid systematic over/under-scoring
"""

import argparse
import json
import re
import statistics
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


# ──────────────────────────────────────────────────────────────
# Dimension-specific prompts with sub-criteria decomposition
# ──────────────────────────────────────────────────────────────

COHERENCE_PROMPT = """You are an expert evaluator assessing summary COHERENCE (structure and organization).

## Source Article
{source_text}

## Summary
{summary}

## Sub-criteria to evaluate:
1. Does the summary have a clear logical flow from one sentence to the next?
2. Are there any unnecessary repetitions of information?
3. Are the sentences well-connected with appropriate transitions?
4. Does the summary present ideas in a sensible order?
5. Is it easy to follow and understand as a standalone piece of text?

## Scoring (1-5):
- 1: Completely incoherent, no logical structure
- 2: Poor structure — disjointed, repetitive, or randomly ordered sentences. Extractive summaries that just concatenate sentences with no flow.
- 3: Somewhat organized but noticeable issues (some repetition, awkward ordering, missing transitions)
- 4: Well-organized with only minor issues in flow
- 5: Perfectly structured, smooth flow, excellent organization

## Calibration note:
Coherence has a wide distribution. Extractive summaries that paste sentences together often score 2-3 due to choppy ordering and repetition. Well-written abstractive summaries score 4-5. The average is around 3.3. Think carefully about whether sentences connect logically to each other.

Evaluate each sub-criterion briefly, then give your final score.

SCORE: """

CONSISTENCY_PROMPT = """You are an expert evaluator assessing summary CONSISTENCY (factual alignment with source).

## Source Article
{source_text}

## Summary
{summary}

## Task: Verify each claim in the summary against the source
Go through the summary sentence by sentence. For each factual claim, check if it is supported by the source article. Look specifically for:
1. Names, numbers, dates, locations that don't match the source
2. Events or actions attributed to the wrong person/entity
3. Claims not supported anywhere in the source article
4. Misleading implications that distort what the source says

## Scoring (1-5):
- 1: Mostly fabricated content or major contradictions
- 2: Multiple clear factual errors or hallucinated claims
- 3: One or two factual inaccuracies or misleading statements
- 4: Very minor factual issues (slight imprecision in a number or name)
- 5: All information is faithfully supported by the source

## CRITICAL calibration:
About 85% of machine summaries are fully consistent with the source (score 5). Only lower the score when you find SPECIFIC, CONCRETE factual errors — things you can point to in the summary that contradict or are absent from the source. Do NOT penalize for omission (that's relevance, not consistency). If every claim checks out, give a 5.

List any specific factual errors you find (or state "No errors found"), then give your final score.

SCORE: """

FLUENCY_PROMPT = """You are an expert evaluator assessing summary FLUENCY (language quality).

## Summary
{summary}

## Task: Check for grammar and readability problems
Read the summary and look for CLEAR grammar errors, spelling mistakes, or incomprehensible text. Examples of real fluency problems:
- Missing words that make a sentence ungrammatical
- Wrong verb tense or subject-verb disagreement
- Garbled or nonsensical text
- Severe punctuation errors that impede reading

Examples of things that are NOT fluency problems:
- Slightly awkward but grammatically correct phrasing
- Stylistic preferences (passive voice, long sentences)
- Missing transition words between sentences (that's coherence)
- Repetition (that's coherence)

## Scoring (1-5):
- 1: Incomprehensible text
- 2: Severe grammar errors making the text hard to understand
- 3: Several clear grammar mistakes
- 4: One or two minor but real grammar issues
- 5: Grammatically correct and readable — DEFAULT for machine-generated text

## CRITICAL calibration:
About 90% of machine-generated summaries have NO grammar or spelling problems and should score 5. Human expert raters almost always give 5 for fluency. Your default should be 5. Only score lower if you find SPECIFIC, CONCRETE grammar errors. Do not be a harsh critic — if the text reads fine, it IS fluent.

If there are grammar errors, list them. Otherwise say "No grammar errors." Then give your score.

SCORE: """

RELEVANCE_PROMPT = """You are an expert evaluator assessing summary RELEVANCE (coverage of important content from the source).

## Source Article
{source_text}

## Summary
{summary}

## Reference Summaries (showing what experts considered important)
{references}

## Task: Evaluate information coverage
1. Identify the KEY facts, events, and claims in the source article
2. Check which key points the summary covers
3. Compare coverage against what reference summaries include
4. Note important information that is missing from the summary

## Scoring (1-5):
- 1: Completely misses the main topic
- 2: Mentions the topic but misses most key information
- 3: Covers the main topic but misses several important details that references capture
- 4: Captures most important information, only minor omissions vs references
- 5: Comprehensively covers all key information from the source

## Calibration:
Relevance typically ranges 2-5 with an average around 3.7. Most summaries capture the main topic. The difference between a 3 and a 4 is usually about how many secondary details are included. Compare carefully against reference summaries.

Briefly compare coverage, then give your final score.

SCORE: """

DIMENSION_PROMPTS = {
    "coherence": COHERENCE_PROMPT,
    "consistency": CONSISTENCY_PROMPT,
    "fluency": FLUENCY_PROMPT,
    "relevance": RELEVANCE_PROMPT,
}


def parse_score(response_text):
    """Extract a single numeric score from model response."""
    if not response_text:
        return None
    # Look for "SCORE: X" pattern
    match = re.search(r'SCORE:\s*([0-9]+(?:\.[0-9]+)?)', response_text)
    if match:
        return float(match.group(1))
    # Fallback: look for last standalone number 1-5
    numbers = re.findall(r'\b([1-5](?:\.[0-9]+)?)\b', response_text)
    if numbers:
        return float(numbers[-1])
    return None


def clamp(val, lo=1.0, hi=5.0):
    return max(lo, min(hi, val))


def build_prompts_for_sample(sample):
    """Build 4 dimension-specific prompts for a sample."""
    refs_text = "\n".join(f"- {r}" for r in sample.get("references", [])[:5])
    prompts = {}
    for dim, template in DIMENSION_PROMPTS.items():
        if dim == "fluency":
            prompts[dim] = template.format(summary=sample["summary"])
        elif dim == "relevance":
            prompts[dim] = template.format(
                source_text=sample["source_text"],
                summary=sample["summary"],
                references=refs_text,
            )
        else:
            prompts[dim] = template.format(
                source_text=sample["source_text"],
                summary=sample["summary"],
            )
    return prompts


def judge_single_pass(client, samples, pass_num, temperature=0.0):
    """Run one pass of scoring for all samples across all dimensions."""
    all_prompts = []
    for sample in samples:
        sid = sample["id"]
        dim_prompts = build_prompts_for_sample(sample)
        for dim, prompt in dim_prompts.items():
            prompt_id = f"{sid}|{dim}"
            all_prompts.append((prompt_id, prompt))

    if not all_prompts:
        return {}

    print(f"  Pass {pass_num}: {len(all_prompts)} prompts (temp={temperature})...")

    results = client.generate_batch(
        all_prompts, temperature=temperature, max_tokens=4096, max_workers=16
    )

    scores = {}
    parse_failures = 0
    for prompt_id, response in results:
        sid, dim = prompt_id.split("|", 1)
        score = parse_score(response)
        if score is not None:
            score = clamp(score)
        else:
            defaults = {"coherence": 3.3, "consistency": 5.0, "fluency": 5.0, "relevance": 3.7}
            score = defaults[dim]
            parse_failures += 1

        scores.setdefault(sid, {})[dim] = score

    if parse_failures > 0:
        print(f"    WARNING: {parse_failures} parse failures, used defaults")

    return scores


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
    existing = {}
    if output_path.exists():
        for pred in load_jsonl(str(output_path)):
            existing[pred["id"]] = pred
        print(f"  Resuming: {len(existing)} already done")

    remaining = [s for s in samples if s["id"] not in existing]

    if not remaining:
        print("  All samples already judged")
    else:
        # Multi-pass ensemble: 5 passes with varied temperatures, aggregate via mean
        # More passes = more robust ranking. Mean captures more signal than median
        # for Spearman correlation (monotonic transformation invariant).
        temperatures = [0.0, 0.2, 0.4, 0.6, 0.8]
        all_pass_scores = []

        for pass_idx, temp in enumerate(temperatures):
            pass_scores = judge_single_pass(
                client, remaining, pass_idx + 1, temperature=temp
            )
            all_pass_scores.append(pass_scores)

        # Aggregate: take mean across passes
        with open(output_path, "a") as f:
            for sample in remaining:
                sid = sample["id"]
                final_scores = {}
                for dim in ["coherence", "consistency", "fluency", "relevance"]:
                    dim_scores = []
                    for pass_scores in all_pass_scores:
                        if sid in pass_scores and dim in pass_scores[sid]:
                            dim_scores.append(pass_scores[sid][dim])
                    if dim_scores:
                        final_scores[dim] = sum(dim_scores) / len(dim_scores)
                    else:
                        defaults = {"coherence": 3.3, "consistency": 5.0, "fluency": 5.0, "relevance": 3.7}
                        final_scores[dim] = defaults[dim]

                pred = {"id": sid, **final_scores}
                f.write(json.dumps(pred, ensure_ascii=False) + "\n")
                f.flush()

        print(f"  Judged {len(remaining)} summaries across {len(temperatures)} passes")

    print(f"Wrote predictions to {output_path}")

    stats_path = output_path.parent / "stats.json"
    client.save_stats(stats_path)


if __name__ == "__main__":
    main()
