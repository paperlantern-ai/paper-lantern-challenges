# Code review - F1 0.351 → 0.395 (+13%)

A pattern for consensus filtering in noisy classification, demonstrated on automated code review. The same shape applies to any task where true positives are stable across runs but false positives are random.

## The precision trap

LLM-based code review has a structural problem that more prompting can't fix:

- **High false-positive rate.** The model flags plausible-sounding issues that experienced reviewers wouldn't bother with. Every spurious comment tanks precision.
- **No confidence signal.** The model can't tell you which of its own findings it's sure about. A real bug and a stylistic nitpick come out with equal conviction.

The instance here: review 100 real Python PRs from open-source projects, scored against what human reviewers actually flagged. Comment-level F1 with line tolerance of +-5. The baseline agent - a single carefully-prompted review pass - scored **0.351**, with precision of just 0.270. More than 7 out of 10 comments were noise.

**Paper Lantern** surfaced a direct answer to the precision problem. [Benchmarking and Studying the LLM-based Code Review](https://arxiv.org/abs/2509.01494) (2025) showed that running multiple review passes and aggregating (Self-Agg) improved F1 by +43.67% on their benchmark. [Multi-role Consensus through LLMs Discussions](https://arxiv.org/abs/2403.14274) (2024) demonstrated that consensus voting across LLM passes filters noise while preserving real findings. [BitsAI-CR](https://arxiv.org/abs/2501.15134) (2025) confirmed in production that a precision-filtering stage can push precision from 60% to 75%. The key insight across all three: real bugs show up consistently across independent runs; false positives are random. Majority vote exploits that asymmetry. F1 moved from 0.351 to 0.395.

## Baseline: single pass, one shot at precision

The baseline sends each PR's diff to Gemini Flash 3 with a detailed review prompt - issue categories, line-number calculation guidance, explicit instructions to be selective:

```python
def review_pr(client, title, body, patch):
    prompt = build_review_prompt(title, body, patch)
    response = client.generate(prompt, temperature=0, max_tokens=16384)
    comments = parse_response(response)
    return comments
```

One call per PR, temperature=0. The prompt already tells the model to be selective and avoid speculative concerns. But "be selective" is a soft constraint - the model has no mechanism to distinguish its confident findings from its uncertain ones. Prompt engineering can't add a confidence signal that the architecture doesn't provide. ([baseline/review.py](submissions/baseline/review.py))

## Consensus as a confidence signal

The mapping is direct: no built-in confidence signal → manufacture one from consistency.

Run the same review prompt three times at temperature=0.8. Each pass sees the same diff but samples different paths through the model's distribution. Then count: if 2 out of 3 passes flag the same file and line (within +-5), keep it. If only 1 pass flags it, drop it.

Why this works: a genuine bug - say, an off-by-one error on line 42 - is a stable feature of the code. All three passes will find it. A speculative concern - "this variable name could be clearer" - depends on which reasoning path the model happens to take. It shows up in one pass, maybe two, rarely all three. Majority vote at min_votes=2 is a precision filter that doesn't require a separate model or a hand-tuned threshold.

The PL agent also tried two alternatives that didn't work:

- **Role-diversified passes** (bug-hunter, style-cop, design-reviewer): each role was too narrow, reducing coverage. F1 dropped to 0.321.
- **Union merge** (keep everything from all passes): precision dropped further. F1 was 0.311.

The winning combination was the simplest: same broad prompt, stochastic diversity from temperature, majority vote to filter.

```python
# 3 passes, same prompt, temperature=0.8
merged = merge_comments(all_pass_comments, line_tolerance=5, min_votes=2)
```

([with_pl/review.py](submissions/with_pl/review.py))

## What to steal

1. **If you can't get a confidence score, manufacture one from consistency.** Run the same prompt N times with temperature > 0 and keep findings that appear in the majority. This works for any noisy classification where true positives are deterministic features of the input.

2. **Majority vote beats union merge for precision-limited tasks.** Union of multiple passes increases recall but floods you with false positives. If your F1 is bottlenecked on precision (as most LLM classification tasks are), vote to filter.

3. **Same prompt, different samples beats different prompts.** Specialized role prompts sound clever but each one has blind spots. A broad prompt with stochastic diversity gives better coverage per pass.

4. **Temperature is a free hyperparameter for ensemble diversity.** 0.8 gave meaningful variation between passes without degrading quality. Too low (0.2) and passes are near-identical; too high (1.2) and individual pass quality drops.

## Results and honest cost

| | Baseline | With PL | Δ |
|---|---|---|---|
| F1 | 0.351 | **0.395** | +13% |
| Precision | 0.270 | 0.315 | +17% |
| Recall | 0.578 | 0.529 | -8% |
| API calls | 100 | 300 | 3x |
| Tokens | 389K | 1.17M | 3x |

The gain comes almost entirely from precision (+17%), with a recall tradeoff (-8%). Majority vote filters noise but also drops some real findings that only one pass caught. The 3x cost is mechanical - three passes instead of one - and well within the $1 budget at ~$0.12 total.

+13% is a moderate gain. The ceiling here is partly the task itself: human reviewers disagree with each other on what's worth flagging, so perfect F1 against any single reviewer's labels isn't achievable. The baseline was already structurally sound - a good prompt doing the right job. PL added a precision filter, not an architectural overhaul.

## Where this wouldn't help

High-recall tasks where false positives are cheap - if you're triaging and a human reviews every flag anyway, the precision filter just loses recall. Tight cost budgets where 3x calls isn't acceptable. Tasks where the model is already near-deterministic at temperature=0 - if passes would all return the same output, voting adds cost but no signal.

## Reproduce

The *only* difference between the two agents was a single section of their prompt - "use your own knowledge" vs. "use Paper Lantern MCP tools to research first." Everything else downstream was the agent's doing.

```bash
uv run python run.py setup code_review
uv run python run.py run code_review baseline
uv run python run.py run code_review with_pl
uv run python run.py compare code_review
diff prompts/baseline.md prompts/with_pl.md
```
