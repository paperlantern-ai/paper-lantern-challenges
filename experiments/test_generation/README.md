# Test generation - Mutation Score 0.625 → 0.870 (+39%)

A pattern for generating tests that catch real bugs, demonstrated on mutation testing across 37 Python functions. The same shape applies to any task where the model needs to anticipate specific failure modes rather than guess at general coverage.

## The two hard properties

LLM-generated tests have a structural blind spot: they test what the code *does*, not what it could do *wrong*. Two properties make mutation testing especially punishing:

- **The search space is combinatorial.** Each function has dozens of mutation points - operator swaps, boundary shifts, negated conditions. A test suite that covers every branch can still miss most of them.
- **Generic prompting plateaus early.** Asking for "edge cases" and "boundary values" produces tests that cluster around obvious inputs. The model has no signal about *which* boundaries matter for *which* operators.

The instance: generate unit tests for 37 Python functions drawn from real open-source projects, scored against 635 injected mutants (swap `<` to `<=`, change `0` to `1`, negate a condition). The baseline - a single "write thorough tests" prompt - scored **0.625**. Reasonable, but it leaves a third of mutations undetected.

**Paper Lantern** surfaced research showing that telling the model *exactly what to kill* changes the game. [MuTAP](https://arxiv.org/abs/2308.16557) (2023) demonstrated that feeding specific mutant descriptions to an LLM yields far higher kill rates than asking for general coverage - but requires execution feedback. [Code-Aware Prompting](https://arxiv.org/abs/2402.00097) (2024) showed that extracting path constraints from code via static analysis and prompting per-path tests doubles coverage. [MUTGEN](https://arxiv.org/abs/2506.02954) (2025) confirmed the pattern: mutation-guided generation reaches 89.5% mutation score. The PL agent combined these ideas - statically enumerate mutants via AST, feed descriptions into the prompt - and reached **0.870**.

## Baseline: one prompt, generic instructions

```python
prompt = f"""Write unit tests for this Python function.
```python
{sample['source_code']}
```
Rules:
- Cover: happy paths, edge cases, boundary values, error handling, type edge cases
- Each test must be independent

Output ONLY Python test code."""

response = client.generate(prompt, temperature=0, max_tokens=8192)
```

One call per function, one generic instruction set. The model generates reasonable tests - it covers branches, tries empty inputs, checks return types. But it has no way to know that the *specific* boundary between `<` and `<=` on line 12 matters, or that swapping `and` for `or` in a compound condition would slip past every test it wrote. The prompt asks for coverage without defining what coverage means for this code. ([baseline/solve.py](submissions/baseline/solve.py))

## Tell the model what to kill

The research points to one move: replace "write good tests" with "here are the specific bugs - write a test that catches each one."

MuTAP showed this works with execution feedback, but the constraint here is prompt-only generation (no running code between passes). Code-Aware Prompting's insight fills the gap: you can extract the mutation targets *statically* from the AST, no execution needed. Walk the tree, find every comparison operator, boolean connective, numeric literal, and conditional branch, then describe each possible mutation in plain language.

The PL agent's `enumerate_mutants()` function does exactly this - it parses the source, walks every node, and generates descriptions like "In `len(parts) != 4`, change `!=` to `==`" or "Change 0 to 1 in: `if count == 0`". Each function gets 10-30 mutation descriptions, capped at 30 to stay within token budgets.

The prompt then becomes targeted:

```
The mutation testing tool will make these specific changes to the code.
Write a test that DETECTS each one (passes on original, fails on mutant):

  1. In `len(parts) != 4`, change operator to ==
  2. Change `and` to `or` in: valid and in_range
  3. Change 0 to 1 in: if count == 0
  ...

For each mutation, find an input where the original code gives one result
but the mutated code would give a DIFFERENT result.
```

This reframes test generation from "explore the input space" to "solve 30 specific puzzles." The model is good at puzzles.

## The pipeline

```
source code
  ↓
AST walk: enumerate mutation points        (10-30 per function)
  ↓
Pass 1: mutant-targeted prompt, temp=0     (precision)
  ↓
Pass 2: general coverage prompt, temp=0.3  (branch diversity)
  ↓
Pass 3: mutant-targeted prompt, temp=0.5   (test diversity)
  ↓
Pass 4: retry for functions with <15 tests
  ↓
merge and deduplicate by function name
  ↓
test suite
```

Multi-pass generation with increasing temperature adds diversity. Pass 1 nails the obvious mutations. Pass 3 at higher temperature finds different inputs that catch the same mutations through different paths. Pass 2 adds general coverage that catches mutations the AST walk missed. ([with_pl/solve.py](submissions/with_pl/solve.py))

## What to steal

1. **Enumerate what the tests need to catch, not just what the code does.** Static analysis of mutation points gives the model concrete targets instead of vague instructions. This applies to any test generation task - even without a mutation framework, listing "what could go wrong" in the prompt beats "be thorough."

2. **Use AST analysis to bridge the gap between execution-dependent techniques and prompt-only settings.** MuTAP needs a feedback loop; static enumeration gets you most of the benefit in a single pass. Whenever a paper requires runtime feedback you don't have, ask whether the information can be approximated statically.

3. **Multi-pass with rising temperature beats single-pass at any temperature.** Temperature 0 is precise but repetitive across mutations. Temperature 0.5 finds creative inputs but is noisier. Merging both - deduplicated by test name - captures complementary strengths.

4. **Cap your prompt additions to stay in budget.** The 30-mutant cap per function kept total cost under $1 while still covering the highest-value mutation points. Unbounded enumeration on complex functions would blow the token budget for marginal gains.

## Results and honest cost

| | Baseline | With PL | Delta |
|---|---|---|---|
| Mutation Score | 0.625 | **0.870** | +39% |
| API calls | 27 | 86 | 3.2x |
| Tokens | 28K | 153K | 5.4x |

The token cost is 5.4x - modest for a 39% improvement. The AST enumeration step itself is free (pure Python, no API calls). Most of the extra tokens go to the mutant descriptions in the prompt and the additional generation passes. Total cost stayed well under $1.

## Where this wouldn't help

Trivial functions (no branching, no comparisons) - there's nothing to enumerate. Languages without mature AST libraries - the static enumeration step depends on easy tree walking. Tasks where the model already achieves >95% mutation score - diminishing returns on explicit enumeration.

## Reproduce

The *only* difference between the two agents was a single section of their prompt - "use your own knowledge" vs. "use Paper Lantern MCP tools to research first." Everything else downstream was the agent's doing.

```bash
uv run python run.py setup test_generation
uv run python run.py run test_generation baseline
uv run python run.py run test_generation with_pl
uv run python run.py compare test_generation
diff prompts/baseline.md prompts/with_pl.md
```
