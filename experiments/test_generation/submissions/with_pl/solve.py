#!/usr/bin/env python3
"""
Mutation-aware test generation with explicit mutant enumeration.
Research-informed by Paper Lantern:
- Code-Aware Prompting (arxiv:2402.00097)
- MuTAP mutation-guided generation (arxiv:2308.16557)

Key technique: enumerate actual mutants from the source code and ask the model
to write a test that would distinguish the original from each specific mutant.
"""

import argparse
import ast
import json
import re
import textwrap
from pathlib import Path

from shared.gemini import GeminiClient


def load_jsonl(path):
    records = []
    with open(path) as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


# ---------------------------------------------------------------------------
# Mutant enumeration via AST
# ---------------------------------------------------------------------------

def enumerate_mutants(source_code: str) -> list[dict]:
    """Generate descriptions of specific mutants for a function."""
    try:
        tree = ast.parse(textwrap.dedent(source_code))
    except SyntaxError:
        return []
    
    lines = source_code.split("\n")
    mutants = []
    
    for node in ast.walk(tree):
        # Comparison operator mutations
        if isinstance(node, ast.Compare):
            for i, op in enumerate(node.ops):
                line_no = node.lineno
                line_text = lines[line_no - 1].strip() if line_no <= len(lines) else ""
                expr = ""
                try: expr = ast.unparse(node)
                except: pass
                
                mutations = {
                    ast.Lt: [("<=", "Lt->LtE"), (">", "Lt->Gt"), (">=", "Lt->GtE")],
                    ast.LtE: [("<", "LtE->Lt"), (">", "LtE->Gt"), (">=", "LtE->GtE")],
                    ast.Gt: [(">=", "Gt->GtE"), ("<", "Gt->Lt"), ("<=", "Gt->LtE")],
                    ast.GtE: [(">", "GtE->Gt"), ("<", "GtE->Lt"), ("<=", "GtE->LtE")],
                    ast.Eq: [("!=", "Eq->NotEq")],
                    ast.NotEq: [("==", "NotEq->Eq")],
                    ast.Is: [("is not", "Is->IsNot")],
                    ast.IsNot: [("is", "IsNot->Is")],
                    ast.In: [("not in", "In->NotIn")],
                    ast.NotIn: [("in", "NotIn->In")],
                }
                for new_op, desc in mutations.get(type(op), []):
                    mutants.append({
                        "type": "comparison",
                        "line": line_text,
                        "expr": expr,
                        "change": desc,
                        "description": f"In `{expr}`, change operator to {new_op}"
                    })
        
        # Boolean operator mutations
        if isinstance(node, ast.BoolOp):
            try: expr = ast.unparse(node)
            except: expr = ""
            if isinstance(node.op, ast.And):
                mutants.append({
                    "type": "boolean",
                    "expr": expr,
                    "change": "And->Or",
                    "description": f"Change `and` to `or` in: {expr[:80]}"
                })
            elif isinstance(node.op, ast.Or):
                mutants.append({
                    "type": "boolean",
                    "expr": expr,
                    "change": "Or->And",
                    "description": f"Change `or` to `and` in: {expr[:80]}"
                })
        
        # Numeric literal mutations
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            val = node.value
            line_no = node.lineno
            line_text = lines[line_no - 1].strip() if line_no <= len(lines) else ""
            if isinstance(val, int):
                for new_val in [val + 1, val - 1]:
                    if new_val != val:
                        mutants.append({
                            "type": "literal",
                            "line": line_text,
                            "change": f"{val}->{new_val}",
                            "description": f"Change {val} to {new_val} in line: {line_text[:80]}"
                        })
            if val == 0:
                mutants.append({
                    "type": "literal",
                    "line": line_text,
                    "change": "0->1",
                    "description": f"Change 0 to 1 in: {line_text[:80]}"
                })
        
        # Arithmetic operator mutations
        if isinstance(node, ast.BinOp):
            line_no = node.lineno
            line_text = lines[line_no - 1].strip() if line_no <= len(lines) else ""
            try: expr = ast.unparse(node)
            except: expr = ""
            swap_map = {
                ast.Add: [("-", "Add->Sub")],
                ast.Sub: [("+", "Sub->Add")],
                ast.Mult: [("/", "Mult->Div")],
                ast.Div: [("*", "Div->Mult")],
                ast.FloorDiv: [("/", "FloorDiv->Div")],
                ast.Mod: [("//", "Mod->FloorDiv")],
            }
            for new_op, desc in swap_map.get(type(node.op), []):
                mutants.append({
                    "type": "arithmetic",
                    "expr": expr[:80],
                    "line": line_text,
                    "change": desc,
                    "description": f"Change operator in `{expr[:60]}` ({desc})"
                })
        
        # Negate condition mutations (for if statements)
        if isinstance(node, ast.If):
            try: cond = ast.unparse(node.test)
            except: cond = ""
            if cond:
                mutants.append({
                    "type": "negate",
                    "expr": cond,
                    "change": "negate",
                    "description": f"Negate condition: `{cond[:80]}` -> `not ({cond[:80]})`"
                })
        
        # Return value mutations
        if isinstance(node, ast.Return) and node.value is not None:
            try: ret_val = ast.unparse(node.value)
            except: ret_val = ""
            if ret_val in ("True", "False"):
                opposite = "False" if ret_val == "True" else "True"
                mutants.append({
                    "type": "return",
                    "change": f"{ret_val}->{opposite}",
                    "description": f"Change return {ret_val} to return {opposite}"
                })
            elif ret_val == "None":
                mutants.append({
                    "type": "return",
                    "change": "None->0",
                    "description": "Change return None to return 0"
                })
    
    # Deduplicate by description
    seen = set()
    unique = []
    for m in mutants:
        if m["description"] not in seen:
            seen.add(m["description"])
            unique.append(m)
    
    return unique[:30]  # Cap to avoid oversized prompts


def build_mutant_prompt(sample: dict, mutants: list[dict]) -> str:
    """Build a prompt with explicit mutant descriptions."""
    fn = sample["function_name"]
    
    mutant_list = "\n".join(
        f"  {i+1}. {m['description']}" 
        for i, m in enumerate(mutants)
    )
    
    return f"""Write unit tests for `{fn}` that will catch specific code mutations.

```python
{sample['source_code']}
```

The mutation testing tool will make these specific changes to the code. Write a test that DETECTS each one (passes on original, fails on mutant):

{mutant_list}

For each mutation, find an input where the original code gives one result but the mutated code would give a DIFFERENT result. Then assert the original's result.

RULES:
- `{fn}` is already in scope. No imports. No helpers.
- Only def test_*() with assert.
- Write at least one test per mutation above, plus edge case tests.
- Total: 25+ tests.

Output ONLY test functions:"""


def build_coverage_prompt(sample: dict) -> str:
    """Build a general coverage prompt."""
    fn = sample["function_name"]
    return f"""Write comprehensive unit tests for `{fn}`.

```python
{sample['source_code']}
```

Cover: every branch, every error path, empty inputs, boundary values, type edge cases, single-element collections, large inputs.

RULES: `{fn}` is in scope. No imports. No helpers. Only def test_*() with assert. 25+ tests.

Output ONLY test functions:"""


def extract_tests(response: str) -> str:
    if not response:
        return ""
    text = response.strip()
    # Remove ALL markdown fences aggressively
    text = re.sub(r'```(?:python)?\s*\n?', '', text)
    text = text.strip()
    
    lines = text.split("\n")
    result = []
    in_test = False
    in_skip = False
    
    for line in lines:
        s = line.strip()
        if s.startswith("import ") or s.startswith("from "):
            continue
        if re.match(r'^def\s+test_\w+\s*\(', s):
            in_test = True
            in_skip = False
            result.append(line)
        elif re.match(r'^def\s+', s) or re.match(r'^class\s+', s):
            in_test = False
            in_skip = True
        elif in_skip:
            if s and not line[0:1] in (" ", "\t"):
                in_skip = False
                if re.match(r'^def\s+test_', s):
                    in_test = True
                    result.append(line)
        elif in_test:
            result.append(line)
    
    return "\n".join(result).strip()


def merge_test_codes(*codes):
    seen = set()
    funcs = []
    for code in codes:
        if not code:
            continue
        lines = code.split("\n")
        cur_name = None
        cur_lines = []
        for line in lines:
            m = re.match(r'^def\s+(test_\w+)', line.strip())
            if m:
                if cur_name and cur_name not in seen:
                    seen.add(cur_name)
                    funcs.append("\n".join(cur_lines))
                cur_name = m.group(1)
                cur_lines = [line]
            elif cur_name is not None:
                cur_lines.append(line)
        if cur_name and cur_name not in seen:
            seen.add(cur_name)
            funcs.append("\n".join(cur_lines))
    return "\n\n".join(funcs)


def count_tests(code: str) -> int:
    return sum(1 for l in code.split("\n") if l.strip().startswith("def test_"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    client = GeminiClient()
    samples = load_jsonl(args.input)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    existing = set()
    if output_path.exists():
        for pred in load_jsonl(str(output_path)):
            existing.add(pred["id"])

    todo = [s for s in samples if s["id"] not in existing]
    done = len(existing)
    total = len(samples)
    print(f"Processing {len(todo)} functions ({done} already done, {total} total)")

    if not todo:
        stats_path = output_path.parent / "stats.json"
        client.save_stats(str(stats_path))
        return

    # Enumerate mutants for each function
    mutant_map = {}
    for s in todo:
        mutants = enumerate_mutants(s["source_code"])
        mutant_map[s["id"]] = mutants
        print(f"  {s['id']}: {len(mutants)} mutation points")

    all_tests = {s["id"]: "" for s in todo}

    # Pass 1: Mutant-targeted tests (temp=0)
    print("\n=== Pass 1: Mutant-targeted (temp=0) ===")
    p1 = [(s["id"], build_mutant_prompt(s, mutant_map[s["id"]])) for s in todo]
    r1 = client.generate_batch(p1, temperature=0.0, max_tokens=8192, max_workers=16)
    for sid, resp in r1:
        parsed = extract_tests(resp)
        cnt = count_tests(parsed)
        all_tests[sid] = merge_test_codes(all_tests[sid], parsed)
        print(f"  {sid}: {cnt} tests")

    # Pass 2: General coverage (temp=0.3)
    print("\n=== Pass 2: Coverage (temp=0.3) ===")
    p2 = [(s["id"], build_coverage_prompt(s)) for s in todo]
    r2 = client.generate_batch(p2, temperature=0.3, max_tokens=8192, max_workers=16)
    for sid, resp in r2:
        parsed = extract_tests(resp)
        cnt = count_tests(parsed)
        all_tests[sid] = merge_test_codes(all_tests[sid], parsed)
        print(f"  {sid}: +{cnt} (total: {count_tests(all_tests[sid])})")

    # Pass 3: Diverse mutant-targeted (temp=0.5)
    print("\n=== Pass 3: Diverse mutant-targeted (temp=0.5) ===")
    p3 = [(s["id"], build_mutant_prompt(s, mutant_map[s["id"]])) for s in todo]
    r3 = client.generate_batch(p3, temperature=0.5, max_tokens=8192, max_workers=16)
    for sid, resp in r3:
        parsed = extract_tests(resp)
        cnt = count_tests(parsed)
        all_tests[sid] = merge_test_codes(all_tests[sid], parsed)
        print(f"  {sid}: +{cnt} (total: {count_tests(all_tests[sid])})")

    # Pass 4: retry for low-test functions
    low_fns = [s for s in todo if count_tests(all_tests[s["id"]]) < 15]
    if low_fns:
        print(f"\n=== Pass 4: Retry for {len(low_fns)} low-test functions ===")
        retry_prompts = [(s["id"], build_coverage_prompt(s)) for s in low_fns]
        r4 = client.generate_batch(retry_prompts, temperature=0.2, max_tokens=8192, max_workers=16)
        for sid, resp in r4:
            parsed = extract_tests(resp)
            cnt = count_tests(parsed)
            all_tests[sid] = merge_test_codes(all_tests[sid], parsed)
            print(f"  {sid}: +{cnt} (total: {count_tests(all_tests[sid])})")

    # Write results
    print("\n=== Writing predictions ===")
    with open(output_path, "a") as f:
        for sample in todo:
            sid = sample["id"]
            merged = all_tests[sid]
            if not merged.strip():
                merged = f'def test_{sample["function_name"]}_placeholder():\n    pass'
            pred = {"id": sid, "test_code": merged}
            f.write(json.dumps(pred, ensure_ascii=False) + "\n")
            f.flush()
            done += 1
            print(f"  [{done}/{total}] {sid}: {count_tests(merged)} tests")

    stats_path = output_path.parent / "stats.json"
    client.save_stats(str(stats_path))
    print(f"\nDone.")


if __name__ == "__main__":
    main()
