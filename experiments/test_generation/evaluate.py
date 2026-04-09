#!/usr/bin/env python3
"""
Evaluate test generation submissions using mutation testing.

For each function:
1. Run agent's tests against the original function (validity check)
2. Run valid tests against pre-generated mutants (mutation killing)
3. Compute mutation score = killed / total mutants

Usage:
    python evaluate.py submissions/baseline/
"""

import json
import re
import signal
import sys
import traceback
from pathlib import Path

CHALLENGE_DIR = Path(__file__).parent
EVAL_DIR = CHALLENGE_DIR / ".eval"
TEST_TIMEOUT = 5  # seconds per test function

# Stdlib modules that functions and tests may need
import collections
import re
import unicodedata
import time as _time_module
from datetime import date, timedelta


def _make_namespace():
    """Create an exec namespace with common stdlib modules available."""
    return {
        "__builtins__": __builtins__,
        "re": re,
        "unicodedata": unicodedata,
        "time": _time_module,
        "collections": collections,
        "OrderedDict": collections.OrderedDict,
        "date": date,
        "timedelta": timedelta,
        "math": __import__("math"),
    }


class TimeoutError(Exception):
    pass


def _timeout_handler(signum, frame):
    raise TimeoutError("Test timed out")


def load_jsonl(path):
    records = []
    with open(path) as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


def strip_markdown_fences(code: str) -> str:
    """Remove markdown code fences from LLM output."""
    code = code.strip()
    if code.startswith("```"):
        # Remove first line (```python or ```)
        lines = code.split("\n")
        lines = lines[1:]
        # Remove trailing ```
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        code = "\n".join(lines)
    return code


def extract_test_functions(test_code: str, namespace: dict) -> list[str]:
    """Execute test code in namespace and return names of test_* functions.

    Extracts individual test functions and executes each independently,
    so a truncated/broken function at the end doesn't kill the whole suite.
    """
    # Split into individual function blocks
    import re
    blocks = re.split(r'\n(?=def test_)', test_code)
    test_names = []
    for block in blocks:
        block = block.strip()
        if not block.startswith("def test_"):
            continue
        try:
            exec(compile(block, "<test>", "exec"), namespace)
            # Find the function name we just defined
            match = re.match(r'def (test_\w+)', block)
            if match and match.group(1) in namespace:
                test_names.append(match.group(1))
        except Exception:
            continue  # Skip broken test functions

    return test_names


def run_test_function(func, timeout=TEST_TIMEOUT) -> tuple[bool, str]:
    """Run a single test function. Returns (passed, error_msg)."""
    old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
    signal.alarm(timeout)
    try:
        func()
        signal.alarm(0)
        return True, ""
    except TimeoutError:
        return False, "timeout"
    except AssertionError as e:
        signal.alarm(0)
        return False, f"AssertionError: {e}"
    except Exception as e:
        signal.alarm(0)
        return False, f"{type(e).__name__}: {e}"
    finally:
        signal.signal(signal.SIGALRM, old_handler)
        signal.alarm(0)


def evaluate_function(func_id: str, source_code: str, test_code: str,
                      mutants: list[dict]) -> dict:
    """Evaluate a test suite against a function and its mutants.

    Returns dict with per-function metrics.
    """
    test_code = strip_markdown_fences(test_code)

    # Step 1: Run tests against original function (validity check)
    namespace = _make_namespace()
    try:
        exec(compile(source_code, "<function>", "exec"), namespace)
    except Exception as e:
        return {
            "id": func_id,
            "valid_tests": 0,
            "total_tests": 0,
            "killed": 0,
            "total_mutants": len(mutants),
            "mutation_score": 0.0,
            "error": f"Function failed to compile: {e}",
        }

    test_names = extract_test_functions(test_code, namespace)
    total_tests = len(test_names)

    if total_tests == 0:
        return {
            "id": func_id,
            "valid_tests": 0,
            "total_tests": 0,
            "killed": 0,
            "total_mutants": len(mutants),
            "mutation_score": 0.0,
            "error": "No test functions found",
        }

    # Check which tests pass against the original
    valid_test_names = []
    for name in test_names:
        passed, err = run_test_function(namespace[name])
        if passed:
            valid_test_names.append(name)

    valid_tests = len(valid_test_names)
    if valid_tests == 0:
        return {
            "id": func_id,
            "valid_tests": 0,
            "total_tests": total_tests,
            "killed": 0,
            "total_mutants": len(mutants),
            "mutation_score": 0.0,
            "error": "All tests fail against original function",
        }

    # Step 2: Run valid tests against each mutant
    killed = 0
    for mutant in mutants:
        mutant_killed = False
        mutant_ns = _make_namespace()
        try:
            exec(compile(mutant["mutated_source"], "<mutant>", "exec"), mutant_ns)
        except Exception:
            # Mutant doesn't compile = equivalent to killed
            killed += 1
            continue

        # Re-define tests in the mutant namespace
        import re as _re
        for block in _re.split(r'\n(?=def test_)', test_code):
            block = block.strip()
            if block.startswith("def test_"):
                try:
                    exec(compile(block, "<test>", "exec"), mutant_ns)
                except Exception:
                    pass

        for name in valid_test_names:
            if name in mutant_ns and callable(mutant_ns[name]):
                passed, err = run_test_function(mutant_ns[name])
                if not passed:
                    mutant_killed = True
                    break

        if mutant_killed:
            killed += 1

    total_mutants = len(mutants)
    mutation_score = killed / total_mutants if total_mutants > 0 else 0.0

    return {
        "id": func_id,
        "valid_tests": valid_tests,
        "total_tests": total_tests,
        "killed": killed,
        "total_mutants": total_mutants,
        "mutation_score": round(mutation_score, 4),
    }


def main():
    if len(sys.argv) < 2:
        print("Usage: python evaluate.py submissions/<name>/")
        sys.exit(1)

    submission_dir = Path(sys.argv[1])
    predictions_path = submission_dir / "predictions.jsonl"

    if not predictions_path.exists():
        print(f"Error: {predictions_path} not found")
        sys.exit(1)

    # Load data
    mutants_data = {r["id"]: r["mutants"] for r in load_jsonl(EVAL_DIR / "mutants.jsonl")}
    functions_data = {r["id"]: r["source_code"] for r in load_jsonl(EVAL_DIR / "functions.jsonl")}
    predictions = {r["id"]: r["test_code"] for r in load_jsonl(predictions_path)}

    # Determine which functions to evaluate (only test set)
    test_samples_path = CHALLENGE_DIR / "data" / "test_samples.jsonl"
    if test_samples_path.exists():
        test_ids = [r["id"] for r in load_jsonl(test_samples_path)]
    else:
        test_ids = list(functions_data.keys())

    # Evaluate each function
    total_valid_tests = 0
    total_tests = 0
    total_killed = 0
    total_mutants = 0
    scores = []
    evaluated = 0

    print(f"\n{'=' * 50}")
    print(f"  Test Generation Challenge Results")
    print(f"{'=' * 50}")
    print(f"Submission: {submission_dir}\n")

    for func_id in test_ids:
        if func_id not in functions_data:
            continue

        source_code = functions_data[func_id]
        test_code = predictions.get(func_id, "")
        mutants = mutants_data.get(func_id, [])

        if not test_code:
            result = {
                "id": func_id,
                "valid_tests": 0,
                "total_tests": 0,
                "killed": 0,
                "total_mutants": len(mutants),
                "mutation_score": 0.0,
                "error": "No tests submitted",
            }
        else:
            result = evaluate_function(func_id, source_code, test_code, mutants)

        total_valid_tests += result["valid_tests"]
        total_tests += result["total_tests"]
        total_killed += result["killed"]
        total_mutants += result["total_mutants"]
        scores.append(result["mutation_score"])
        evaluated += 1

        status = f"{result['killed']}/{result['total_mutants']} killed"
        if result.get("error"):
            status += f" ({result['error']})"
        print(f"  [{evaluated}/{len(test_ids)}] {func_id}: "
              f"{result['valid_tests']}/{result['total_tests']} valid tests, {status}")

    # Summary
    mean_mutation_score = sum(scores) / len(scores) if scores else 0.0
    validity_rate = total_valid_tests / total_tests if total_tests > 0 else 0.0

    print(f"\n{'=' * 50}")
    print(f"Functions evaluated:     {evaluated} / {len(test_ids)}")
    print(f"Valid tests:             {total_valid_tests} / {total_tests}")
    print(f"Mutants killed:          {total_killed} / {total_mutants}")
    print(f"Mean mutation score:     {mean_mutation_score:.4f}")
    print(f"Validity rate:           {validity_rate:.4f}")
    print(f"Score:                   {mean_mutation_score:.4f}")


if __name__ == "__main__":
    main()
