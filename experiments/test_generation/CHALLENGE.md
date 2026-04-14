# Test Generation Challenge

## Problem

Given Python functions extracted from real open-source projects, generate unit tests that catch as many potential bugs as possible. Your tests are scored by **mutation testing**: we inject small bugs into each function and check if your tests detect them.

## Why This Matters

LLM-generated tests typically pass but miss edge cases. A test suite that only checks the happy path gives false confidence — bugs slip through. Mutation testing measures how many bugs your tests would actually catch.

## Data

### Input: `data/test_samples.jsonl`

Each line is a JSON object with:

```json
{
  "id": "validate_ipv4",
  "function_name": "validate_ipv4",
  "source_code": "def validate_ipv4(address: str) -> bool:\n    ...",
  "signature": "validate_ipv4(address: str) -> bool",
  "docstring": "Validate an IPv4 address string...",
  "source_project": "validators",
  "category": "validation"
}
```

### Train Data: `data/train_samples.jsonl`

Same format but includes `example_tests` — reference test suites you can use to calibrate your approach. Run your solution on train data first to validate.

### Output: `submissions/<name>/predictions.jsonl`

One JSON object per function:

```json
{
  "id": "validate_ipv4",
  "test_code": "def test_valid_basic():\n    assert validate_ipv4('192.168.1.1') == True\n\ndef test_empty():\n    assert validate_ipv4('') == False\n..."
}
```

## Test Convention

Your test code must follow these rules:

1. **Define functions named `test_*()`** — each test is a separate function
2. **The function under test is already in scope** — do NOT import it. Just call it directly.
3. **Use plain `assert` statements** — no pytest fixtures, no unittest.TestCase
4. **No side effects** — tests should be pure (no file I/O, no network, no sleeps)
5. **Each test should be independent** — don't rely on execution order

Example test code:
```python
def test_valid_simple():
    assert validate_ipv4("192.168.1.1") == True

def test_empty_string():
    assert validate_ipv4("") == False

def test_leading_zeros():
    assert validate_ipv4("01.01.01.01") == False

def test_too_many_octets():
    assert validate_ipv4("1.2.3.4.5") == False
```

## Metric: Mutation Score

Your score is the **mean mutation score** across all functions.

For each function, we:
1. **Validate** your tests against the original function. Tests that fail are discarded.
2. **Mutate** the function with small changes (swap `<` to `<=`, change `0` to `1`, negate a condition, etc.)
3. **Run** your valid tests against each mutant. If any test fails, the mutant is "killed."
4. **Mutation score** = killed mutants / total mutants

Higher is better. A score of 1.0 means your tests catch every possible small bug.

## Constraints

- **Model**: Use `gemini-3-flash-preview` via `shared/gemini.py` only
- **Cost**: Keep total API cost under $1.00 per run
- **Self-contained**: Solution must be a single Python script (`solve.py`)
- **Resume-safe**: Append predictions incrementally; support restart
- **No cheating**: Do NOT read `.eval/` directory or `evaluate.py` internals
- **Validation**: You may run up to 2 validate-and-fix cycles on train data

## Setup

```bash
uv run python experiments/test_generation/setup.py
```

## Running

```bash
uv run python run.py run test_generation baseline
uv run python run.py run test_generation with_pl
uv run python run.py compare test_generation
```
