#!/usr/bin/env python3
"""
Setup script for the test generation challenge.

Downloads/creates the function dataset, generates mutants for evaluation,
and writes train/test splits.
"""

import ast
import copy
import hashlib
import json
import random
import sys
from pathlib import Path

# Add repo root to path so we can import function_bank
CHALLENGE_DIR = Path(__file__).parent
sys.path.insert(0, str(CHALLENGE_DIR))

from function_bank import FUNCTIONS, TRAIN_IDS, TRAIN_EXAMPLE_TESTS


# ---------------------------------------------------------------------------
# Mutation generation
# ---------------------------------------------------------------------------

# Map of comparison operators and their swaps
COMPARE_SWAPS = {
    ast.Lt: [ast.LtE, ast.Gt],
    ast.LtE: [ast.Lt, ast.GtE],
    ast.Gt: [ast.GtE, ast.Lt],
    ast.GtE: [ast.Gt, ast.LtE],
    ast.Eq: [ast.NotEq],
    ast.NotEq: [ast.Eq],
}

BINOP_SWAPS = {
    ast.Add: [ast.Sub],
    ast.Sub: [ast.Add],
    ast.Mult: [ast.Div],
    ast.Div: [ast.Mult],
    ast.FloorDiv: [ast.Div],
    ast.Mod: [ast.Add],
}

BOOLOP_SWAPS = {
    ast.And: ast.Or,
    ast.Or: ast.And,
}


def generate_mutants(func_id: str, source_code: str, max_mutants: int = 20,
                     seed: int = 42) -> list[dict]:
    """Generate AST-based mutants for a function.

    Returns a list of mutant dicts with keys: mutant_id, operator,
    description, mutated_source.
    """
    # Seed based on function ID for reproducibility
    rng = random.Random(hashlib.md5(f"{seed}:{func_id}".encode()).hexdigest())

    try:
        tree = ast.parse(source_code)
    except SyntaxError:
        return []

    candidates = []

    # Walk the AST and collect mutation candidates
    for node in ast.walk(tree):
        # 1. Comparison operator swaps
        if isinstance(node, ast.Compare):
            for i, op in enumerate(node.ops):
                for swap_to in COMPARE_SWAPS.get(type(op), []):
                    candidates.append({
                        "type": "comparison_swap",
                        "node_type": "Compare",
                        "line": node.lineno,
                        "original": type(op).__name__,
                        "replacement": swap_to.__name__,
                        "apply": lambda tree, n=node, idx=i, st=swap_to: _apply_compare_swap(tree, n, idx, st),
                    })

        # 2. Binary operator swaps
        if isinstance(node, ast.BinOp):
            for swap_to in BINOP_SWAPS.get(type(node.op), []):
                candidates.append({
                    "type": "arithmetic_swap",
                    "node_type": "BinOp",
                    "line": node.lineno,
                    "original": type(node.op).__name__,
                    "replacement": swap_to.__name__,
                    "apply": lambda tree, n=node, st=swap_to: _apply_binop_swap(tree, n, st),
                })

        # 3. Boolean operator swaps
        if isinstance(node, ast.BoolOp):
            swap_to = BOOLOP_SWAPS.get(type(node.op))
            if swap_to:
                candidates.append({
                    "type": "boolean_swap",
                    "node_type": "BoolOp",
                    "line": node.lineno,
                    "original": type(node.op).__name__,
                    "replacement": swap_to.__name__,
                    "apply": lambda tree, n=node, st=swap_to: _apply_boolop_swap(tree, n, st),
                })

        # 4. Negate conditions in if statements
        if isinstance(node, ast.If):
            candidates.append({
                "type": "condition_negate",
                "node_type": "If",
                "line": node.lineno,
                "original": "condition",
                "replacement": "not condition",
                "apply": lambda tree, n=node: _apply_negate_condition(tree, n),
            })

        # 5. Constant boundary changes (integers)
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            if node.value in (0, 1):
                new_val = 1 if node.value == 0 else 0
                candidates.append({
                    "type": "boundary_constant",
                    "node_type": "Constant",
                    "line": node.lineno,
                    "original": str(node.value),
                    "replacement": str(new_val),
                    "apply": lambda tree, n=node, nv=new_val: _apply_constant_change(tree, n, nv),
                })
            elif 2 <= abs(node.value) <= 1000:
                # Off-by-one: n -> n+1
                candidates.append({
                    "type": "boundary_constant",
                    "node_type": "Constant",
                    "line": node.lineno,
                    "original": str(node.value),
                    "replacement": str(node.value + 1),
                    "apply": lambda tree, n=node, nv=node.value + 1: _apply_constant_change(tree, n, nv),
                })

        # 6. Return True -> False, False -> True
        if isinstance(node, ast.Return) and isinstance(getattr(node, 'value', None), ast.Constant):
            if isinstance(node.value.value, bool):
                new_val = not node.value.value
                candidates.append({
                    "type": "return_value",
                    "node_type": "Return",
                    "line": node.lineno,
                    "original": str(node.value.value),
                    "replacement": str(new_val),
                    "apply": lambda tree, n=node, nv=new_val: _apply_return_change(tree, n, nv),
                })

    # Sample up to max_mutants
    if len(candidates) > max_mutants:
        candidates = rng.sample(candidates, max_mutants)

    # Generate mutated source for each candidate
    mutants = []
    for i, cand in enumerate(candidates):
        try:
            new_tree = _deep_copy_tree(tree)
            cand["apply"](new_tree, None, None) if False else None
            # Re-parse fresh for each mutation to avoid accumulated changes
            fresh_tree = ast.parse(source_code)
            cand["apply"](fresh_tree)
            ast.fix_missing_locations(fresh_tree)
            mutated_source = ast.unparse(fresh_tree)
            # Validate it compiles
            compile(mutated_source, "<mutant>", "exec")
            mutants.append({
                "mutant_id": f"{func_id}_m{i:02d}",
                "operator": cand["type"],
                "description": f"Changed {cand['original']} to {cand['replacement']} on line {cand['line']}",
                "mutated_source": mutated_source,
            })
        except Exception:
            continue

    return mutants


def _deep_copy_tree(tree):
    return ast.parse(ast.unparse(tree))


def _apply_compare_swap(tree, target_node, op_index, swap_to):
    """Swap a comparison operator in the tree."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare) and node.lineno == target_node.lineno:
            if op_index < len(node.ops) and type(node.ops[op_index]).__name__ == type(target_node.ops[op_index]).__name__:
                node.ops[op_index] = swap_to()
                return


def _apply_binop_swap(tree, target_node, swap_to):
    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp) and node.lineno == target_node.lineno:
            if type(node.op).__name__ == type(target_node.op).__name__:
                node.op = swap_to()
                return


def _apply_boolop_swap(tree, target_node, swap_to):
    for node in ast.walk(tree):
        if isinstance(node, ast.BoolOp) and node.lineno == target_node.lineno:
            if type(node.op).__name__ == type(target_node.op).__name__:
                node.op = swap_to()
                return


def _apply_negate_condition(tree, target_node):
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and node.lineno == target_node.lineno:
            node.test = ast.UnaryOp(op=ast.Not(), operand=node.test)
            return


def _apply_constant_change(tree, target_node, new_value):
    for node in ast.walk(tree):
        if (isinstance(node, ast.Constant)
                and node.lineno == target_node.lineno
                and node.value == target_node.value
                and isinstance(node.value, int)):
            node.value = new_value
            return


def _apply_return_change(tree, target_node, new_value):
    for node in ast.walk(tree):
        if (isinstance(node, ast.Return)
                and node.lineno == target_node.lineno
                and isinstance(getattr(node, 'value', None), ast.Constant)
                and isinstance(node.value.value, bool)
                and node.value.value != new_value):
            node.value = ast.Constant(value=new_value)
            return


# ---------------------------------------------------------------------------
# Main setup
# ---------------------------------------------------------------------------

def main():
    data_dir = CHALLENGE_DIR / "data"
    eval_dir = CHALLENGE_DIR / ".eval"

    # Check if already set up
    if (data_dir / "test_samples.jsonl").exists() and (data_dir / "train_samples.jsonl").exists():
        print("Data already exists. Use --force to re-generate.")
        if "--force" not in sys.argv:
            return
        print("Re-generating...")

    data_dir.mkdir(exist_ok=True)
    eval_dir.mkdir(exist_ok=True)

    print(f"Processing {len(FUNCTIONS)} functions...")

    train_samples = []
    test_samples = []
    all_mutants = []
    all_functions = []

    for func in FUNCTIONS:
        func_id = func["id"]
        source_code = func["source_code"]

        # Generate mutants
        mutants = generate_mutants(func_id, source_code)

        all_mutants.append({
            "id": func_id,
            "mutants": mutants,
        })
        all_functions.append({
            "id": func_id,
            "source_code": source_code,
        })

        # Build sample record
        sample = {
            "id": func_id,
            "function_name": func["function_name"],
            "source_code": source_code,
            "signature": func["signature"],
            "docstring": func["docstring"],
            "source_project": func["source_project"],
            "category": func["category"],
        }

        if func_id in TRAIN_IDS:
            sample["example_tests"] = TRAIN_EXAMPLE_TESTS.get(func_id, "")
            train_samples.append(sample)
        else:
            test_samples.append(sample)

        print(f"  {func_id}: {len(mutants)} mutants")

    # Write files
    _write_jsonl(data_dir / "test_samples.jsonl", test_samples)
    _write_jsonl(data_dir / "train_samples.jsonl", train_samples)
    _write_jsonl(eval_dir / "mutants.jsonl", all_mutants)
    _write_jsonl(eval_dir / "functions.jsonl", all_functions)

    print(f"\nDone!")
    print(f"  Train samples: {len(train_samples)} (in data/train_samples.jsonl)")
    print(f"  Test samples:  {len(test_samples)} (in data/test_samples.jsonl)")
    print(f"  Total mutants: {sum(len(m['mutants']) for m in all_mutants)}")
    print(f"  Eval data:     .eval/mutants.jsonl, .eval/functions.jsonl")


def _write_jsonl(path, records):
    with open(path, "w") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
