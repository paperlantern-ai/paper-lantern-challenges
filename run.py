#!/usr/bin/env python3
"""
CLI runner for Paper Lantern Challenges.

Usage:
    python run.py list                                      # Show available challenges
    python run.py setup prompt_examples                     # Download data
    python run.py run prompt_examples baseline --dataset cfpb  # Run classify.py + evaluate for one dataset
    python run.py run prompt_examples baseline              # Run all datasets (if multi-dataset challenge)
    python run.py compare prompt_examples                   # Side-by-side comparison
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

REPO_ROOT = Path(__file__).parent
EXPERIMENTS_DIR = REPO_ROOT / "experiments"


def discover_challenges():
    """Find all challenges by scanning for CHALLENGE.md files."""
    challenges = {}
    if not EXPERIMENTS_DIR.exists():
        return challenges
    for challenge_md in sorted(EXPERIMENTS_DIR.glob("*/CHALLENGE.md")):
        name = challenge_md.parent.name
        challenges[name] = challenge_md.parent
    return challenges


def detect_datasets(challenge_dir):
    """Return list of dataset names if multi-dataset, else empty list.

    A multi-dataset challenge has subdirectories under data/ that each
    contain a test_samples.jsonl file.
    """
    data_dir = challenge_dir / "data"
    if not data_dir.exists():
        return []
    datasets = []
    for subdir in sorted(data_dir.iterdir()):
        if subdir.is_dir() and (subdir / "test_samples.jsonl").exists():
            datasets.append(subdir.name)
    return datasets


def cmd_list(args):
    """List available challenges."""
    challenges = discover_challenges()
    if not challenges:
        print("No challenges found.")
        return
    print("Available challenges:\n")
    for name, path in challenges.items():
        desc = ""
        challenge_md = path / "CHALLENGE.md"
        with open(challenge_md) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    desc = line
                    break
                if line.startswith("# "):
                    desc = line[2:]
                    break
        print(f"  {name:30s} {desc}")


def cmd_setup(args):
    """Run setup for a challenge."""
    challenges = discover_challenges()
    name = args.challenge
    if name not in challenges:
        print(f"Unknown challenge: {name}")
        print(f"Available: {', '.join(challenges)}")
        sys.exit(1)

    challenge_dir = challenges[name]
    setup_py = challenge_dir / "setup.py"
    setup_sh = challenge_dir / "setup.sh"

    if setup_py.exists():
        print(f"Running setup for '{name}'...")
        result = subprocess.run(
            [sys.executable, str(setup_py)],
            cwd=challenge_dir,
        )
        sys.exit(result.returncode)
    elif setup_sh.exists():
        print(f"Running setup for '{name}'...")
        result = subprocess.run(
            ["bash", str(setup_sh)],
            cwd=challenge_dir,
        )
        sys.exit(result.returncode)
    else:
        print(f"No setup script found for '{name}'. Data may already be included.")


def _find_solution_script(directory):
    """Find the solution script in a directory."""
    for name in ("classify.py", "solve.py", "judge.py", "route.py", "review.py", "extract.py"):
        script = directory / name
        if script.exists():
            return script
    return None


def cmd_run(args):
    """Run solution script for a submission, then evaluate."""
    challenges = discover_challenges()
    name = args.challenge
    if name not in challenges:
        print(f"Unknown challenge: {name}")
        print(f"Available: {', '.join(challenges)}")
        sys.exit(1)

    challenge_dir = challenges[name]
    submission_name = args.submission
    submission_dir = challenge_dir / "submissions" / submission_name

    datasets = detect_datasets(challenge_dir)

    if datasets:
        # Multi-dataset challenge
        if args.dataset:
            if args.dataset not in datasets:
                print(f"Unknown dataset: {args.dataset}")
                print(f"Available: {', '.join(datasets)}")
                sys.exit(1)
            _run_single_dataset(challenge_dir, submission_dir, submission_name, args.dataset, args.force)
        else:
            # Run all datasets
            for ds in datasets:
                print(f"\n{'#' * 60}")
                print(f"  Dataset: {ds}")
                print(f"{'#' * 60}\n")
                _run_single_dataset(challenge_dir, submission_dir, submission_name, ds, args.force)
    else:
        # Single-dataset challenge (legacy behavior)
        _run_single_flat(challenge_dir, submission_dir, submission_name, args.force)


def _run_single_dataset(challenge_dir, submission_dir, submission_name, dataset, force):
    """Run a solution script for one dataset in a multi-dataset challenge."""
    dataset_submission_dir = submission_dir / dataset
    script = _find_solution_script(dataset_submission_dir)
    if script is None:
        print(f"Error: no solution script (classify.py or solve.py) in {dataset_submission_dir}")
        sys.exit(1)

    # Check API key (skip for challenges that don't require it)
    gemini_optional = (challenge_dir / "data" / "models.json").exists()  # routing challenge
    if not gemini_optional and not os.environ.get("GEMINI_API_KEY"):
        print("Error: GEMINI_API_KEY is not set.")
        print("  export GEMINI_API_KEY=your_key_here")
        sys.exit(1)

    predictions = dataset_submission_dir / "predictions.jsonl"
    input_file = challenge_dir / "data" / dataset / "test_samples.jsonl"

    if predictions.exists() and not force:
        print(f"predictions.jsonl already exists for {dataset}. Showing results (use --force to re-run).\n")
        run_eval(challenge_dir, submission_name, dataset)
        return

    print(f"{'=' * 60}")
    print(f"  Challenge:    {challenge_dir.name}")
    print(f"  Submission:   {submission_name}")
    print(f"  Dataset:      {dataset}")
    print(f"  Script:       {script.name}")
    print(f"  Task model:   Gemini Flash 3 (per CHALLENGE.md)")
    print(f"{'=' * 60}")
    print()

    # Run solution script with live output and timing
    print(f"Running {script.name} for {dataset} ...\n")
    import time
    start_time = time.time()

    run_cmd = [
        sys.executable, str(script),
        "--input", str(input_file),
        "--output", str(predictions),
    ]
    run_result = subprocess.run(
        run_cmd,
        cwd=challenge_dir,
        env={**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONPATH": str(REPO_ROOT)},
    )

    elapsed = time.time() - start_time

    if run_result.returncode != 0:
        print(f"\n{script.name} failed with exit code {run_result.returncode}")
        sys.exit(1)

    print(f"\nCompleted in {elapsed:.1f}s")

    # Save timing metadata
    meta_path = dataset_submission_dir / "meta.json"
    meta = {}
    if meta_path.exists():
        with open(meta_path) as f:
            meta = json.load(f)
    meta["elapsed_seconds"] = round(elapsed, 1)
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    # Run evaluation
    if predictions.exists():
        print(f"\n{'=' * 60}")
        print("  Evaluation")
        print(f"{'=' * 60}\n")
        run_eval(challenge_dir, submission_name, dataset)
    else:
        print(f"\n{script.name} finished but no predictions.jsonl was produced.")
        sys.exit(1)


def _run_single_flat(challenge_dir, submission_dir, submission_name, force):
    """Run a solution script for a single-dataset (flat) challenge."""
    script = _find_solution_script(submission_dir)
    if script is None:
        print(f"Error: no solution script (classify.py or solve.py) in {submission_dir}")
        sys.exit(1)

    # Check API key (skip for challenges that don't require it)
    gemini_optional = (challenge_dir / "data" / "models.json").exists()  # routing challenge
    if not gemini_optional and not os.environ.get("GEMINI_API_KEY"):
        print("Error: GEMINI_API_KEY is not set.")
        print("  export GEMINI_API_KEY=your_key_here")
        sys.exit(1)

    predictions = submission_dir / "predictions.jsonl"

    if predictions.exists() and not force:
        print(f"predictions.jsonl already exists. Showing results (use --force to re-run).\n")
        run_eval(challenge_dir, submission_name)
        return

    print(f"{'=' * 60}")
    print(f"  Challenge:    {challenge_dir.name}")
    print(f"  Submission:   {submission_name}")
    print(f"  Script:       {script.name}")
    print(f"  Task model:   Gemini Flash 3 (per CHALLENGE.md)")
    print(f"{'=' * 60}")
    print()

    # Run solution script with live output and timing
    print(f"Running {script.name} ...\n")
    import time
    start_time = time.time()

    run_cmd = [
        sys.executable, str(script),
        "--input", str(challenge_dir / "data" / "test_samples.jsonl"),
        "--output", str(predictions),
    ]
    run_result = subprocess.run(
        run_cmd,
        cwd=challenge_dir,
        env={**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONPATH": str(REPO_ROOT)},
    )

    elapsed = time.time() - start_time

    if run_result.returncode != 0:
        print(f"\n{script.name} failed with exit code {run_result.returncode}")
        sys.exit(1)

    print(f"\nCompleted in {elapsed:.1f}s")

    # Save timing metadata
    meta_path = submission_dir / "meta.json"
    meta = {}
    if meta_path.exists():
        with open(meta_path) as f:
            meta = json.load(f)
    meta["elapsed_seconds"] = round(elapsed, 1)
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    # Run evaluation
    if predictions.exists():
        print(f"\n{'=' * 60}")
        print("  Evaluation")
        print(f"{'=' * 60}\n")
        run_eval(challenge_dir, submission_name)
    else:
        print(f"\n{script.name} finished but no predictions.jsonl was produced.")
        sys.exit(1)


def run_eval(challenge_dir, submission_name, dataset=None):
    """Run evaluate.py for a submission and return parsed metrics.

    For multi-dataset challenges, dataset must be specified.
    For flat challenges, dataset is None and submission_dir is passed directly.
    """
    eval_py = challenge_dir / "evaluate.py"

    if dataset:
        submission_dir = challenge_dir / "submissions" / submission_name / dataset
    else:
        submission_dir = challenge_dir / "submissions" / submission_name

    if not eval_py.exists():
        print(f"Error: {eval_py} not found")
        return None

    if not submission_dir.exists():
        print(f"Error: submission not found at {submission_dir}")
        return None

    predictions = submission_dir / "predictions.jsonl"
    if not predictions.exists():
        print(f"Error: no predictions.jsonl in {submission_dir}")
        return None

    cmd = [sys.executable, str(eval_py), str(submission_dir)]
    blocked_path = submission_dir / "blocked_ids.json"
    if blocked_path.exists():
        cmd += ["--exclude", str(blocked_path)]

    result = subprocess.run(
        cmd,
        cwd=challenge_dir,
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        print(f"Evaluation failed:\n{result.stderr}")
        return None

    print(result.stdout)
    return _parse_metrics(result.stdout)


def _parse_metrics(output):
    """Parse metric values from evaluate.py output."""
    metrics = {}
    for line in output.splitlines():
        line = line.strip()
        if ":" in line and not line.startswith("=") and not line.startswith("Submission") and not line.startswith("Dataset"):
            parts = line.split(":")
            if len(parts) == 2:
                key = parts[0].strip()
                try:
                    value = float(parts[1].strip())
                    metrics[key] = value
                except ValueError:
                    pass
    return metrics


def cmd_eval(args):
    """Evaluate a submission."""
    challenges = discover_challenges()
    name = args.challenge
    if name not in challenges:
        print(f"Unknown challenge: {name}")
        print(f"Available: {', '.join(challenges)}")
        sys.exit(1)

    challenge_dir = challenges[name]
    datasets = detect_datasets(challenge_dir)

    if datasets and args.dataset:
        result = run_eval(challenge_dir, args.submission, args.dataset)
    elif datasets and not args.dataset:
        # Evaluate all datasets
        for ds in datasets:
            print(f"\n--- {ds} ---")
            run_eval(challenge_dir, args.submission, ds)
        return
    else:
        result = run_eval(challenge_dir, args.submission)

    if result is None:
        sys.exit(1)


def cmd_compare(args):
    """Compare baseline vs with_pl submissions."""
    challenges = discover_challenges()
    name = args.challenge
    if name not in challenges:
        print(f"Unknown challenge: {name}")
        print(f"Available: {', '.join(challenges)}")
        sys.exit(1)

    challenge_dir = challenges[name]
    datasets = detect_datasets(challenge_dir)

    if datasets:
        _compare_multi_dataset(challenge_dir, name, datasets)
    else:
        _compare_flat(challenge_dir, name)


def _compare_multi_dataset(challenge_dir, name, datasets):
    """Compare submissions across multiple datasets."""
    # Check both submissions have predictions for all datasets
    for sub in ("baseline", "with_pl"):
        for ds in datasets:
            predictions = challenge_dir / "submissions" / sub / ds / "predictions.jsonl"
            if not predictions.exists():
                print(f"Missing: {predictions}")
                sys.exit(1)

    # Collect blocked IDs across all dataset submissions
    blocked = set()
    for sub in ("baseline", "with_pl"):
        for ds in datasets:
            blocked_path = challenge_dir / "submissions" / sub / ds / "blocked_ids.json"
            if blocked_path.exists():
                with open(blocked_path) as f:
                    blocked.update(json.load(f))

    exclude_file = None
    if blocked:
        exclude_file = challenge_dir / ".eval" / "excluded_ids.json"
        exclude_file.parent.mkdir(parents=True, exist_ok=True)
        with open(exclude_file, "w") as f:
            json.dump(sorted(blocked), f, indent=2)
        print(f"  Excluding {len(blocked)} safety-blocked examples from both submissions")

    # Evaluate per-dataset
    baseline_per_ds = {}
    with_pl_per_ds = {}
    for ds in datasets:
        baseline_per_ds[ds] = _eval_quiet_dataset(challenge_dir, "baseline", ds, exclude_file)
        with_pl_per_ds[ds] = _eval_quiet_dataset(challenge_dir, "with_pl", ds, exclude_file)

    if any(v is None for v in baseline_per_ds.values()) or any(v is None for v in with_pl_per_ds.values()):
        print("Could not evaluate one or both submissions for all datasets.")
        sys.exit(1)

    # Print comparison table
    print(f"\n{'=' * 60}")
    print(f"  {name} — Comparison")
    print(f"{'=' * 60}\n")

    print(f"  {'Dataset / Metric':<28s} {'baseline':>10s} {'with_pl':>10s} {'Δ':>10s}")
    print(f"  {'-' * 58}")

    # Per-dataset rows
    baseline_scores = []
    with_pl_scores = []
    for ds in datasets:
        b_metrics = baseline_per_ds[ds]
        w_metrics = with_pl_per_ds[ds]

        b_score = b_metrics.get("Score", b_metrics.get("Macro-F1", 0))
        w_score = w_metrics.get("Score", w_metrics.get("Macro-F1", 0))
        baseline_scores.append(b_score)
        with_pl_scores.append(w_score)

        delta = w_score - b_score
        sign = "+" if delta >= 0 else ""
        print(f"  {ds + ' Macro-F1':<28s} {b_score:>10.3f} {w_score:>10.3f} {sign}{delta:>9.3f}")

        b_acc = b_metrics.get("Accuracy", 0)
        w_acc = w_metrics.get("Accuracy", 0)
        delta_acc = w_acc - b_acc
        sign_acc = "+" if delta_acc >= 0 else ""
        print(f"  {ds + ' Accuracy':<28s} {b_acc:>10.3f} {w_acc:>10.3f} {sign_acc}{delta_acc:>9.3f}")

    # Combined row
    print(f"  {'-' * 58}")
    b_combined = sum(baseline_scores) / len(baseline_scores)
    w_combined = sum(with_pl_scores) / len(with_pl_scores)
    delta_combined = w_combined - b_combined
    sign_combined = "+" if delta_combined >= 0 else ""
    print(f"  {'Combined Macro-F1':<28s} {b_combined:>10.3f} {w_combined:>10.3f} {sign_combined}{delta_combined:>9.3f}")

    # Show efficiency stats
    _print_efficiency_multi(challenge_dir, datasets)

    # Show approach.md references
    print()
    for sub in ("baseline", "with_pl"):
        for ds in datasets:
            approach = challenge_dir / "submissions" / sub / ds / "approach.md"
            if approach.exists():
                print(f"  {sub}/{ds} approach: see submissions/{sub}/{ds}/approach.md")

    print()


def _compare_flat(challenge_dir, name):
    """Compare submissions for a flat (single-dataset) challenge."""
    # Check both submissions exist
    for sub in ("baseline", "with_pl"):
        predictions = challenge_dir / "submissions" / sub / "predictions.jsonl"
        if not predictions.exists():
            print(f"Missing submission: {sub}")
            print(f"Expected: {predictions}")
            sys.exit(1)

    # Union blocked IDs from both submissions so comparison is on the same examples
    blocked = _collect_blocked_ids(challenge_dir, ["baseline", "with_pl"])
    exclude_file = None
    if blocked:
        exclude_file = challenge_dir / ".eval" / "excluded_ids.json"
        exclude_file.parent.mkdir(parents=True, exist_ok=True)
        with open(exclude_file, "w") as f:
            json.dump(sorted(blocked), f, indent=2)
        print(f"  Excluding {len(blocked)} safety-blocked examples from both submissions")

    metrics_baseline = _eval_quiet(challenge_dir, "baseline", exclude_file)
    metrics_with_pl = _eval_quiet(challenge_dir, "with_pl", exclude_file)

    if metrics_baseline is None or metrics_with_pl is None:
        print("Could not evaluate one or both submissions.")
        sys.exit(1)

    # Print comparison table
    print(f"\n{'=' * 60}")
    print(f"  {name} — Comparison")
    print(f"{'=' * 60}\n")

    all_keys = list(dict.fromkeys(
        list(metrics_baseline.keys()) + list(metrics_with_pl.keys())
    ))

    print(f"  {'Metric':<28s} {'baseline':>10s} {'with_pl':>10s} {'Δ':>10s}")
    print(f"  {'-' * 58}")

    for key in all_keys:
        b = metrics_baseline.get(key)
        w = metrics_with_pl.get(key)
        if b is not None and w is not None:
            delta = w - b
            sign = "+" if delta >= 0 else ""
            print(f"  {key:<28s} {b:>10.3f} {w:>10.3f} {sign}{delta:>9.3f}")
        elif b is not None:
            print(f"  {key:<28s} {b:>10.3f} {'—':>10s} {'—':>10s}")
        elif w is not None:
            print(f"  {key:<28s} {'—':>10s} {w:>10.3f} {'—':>10s}")

    # Show efficiency stats if available
    stats_b = _load_stats_flat(challenge_dir, "baseline")
    stats_w = _load_stats_flat(challenge_dir, "with_pl")
    meta_b = _load_meta_flat(challenge_dir, "baseline")
    meta_w = _load_meta_flat(challenge_dir, "with_pl")

    has_efficiency = any([
        meta_b.get("elapsed_seconds"), meta_w.get("elapsed_seconds"),
        stats_b, stats_w,
    ])

    if has_efficiency:
        print()
        print(f"  {'— Efficiency —':<28s} {'baseline':>10s} {'with_pl':>10s}")

        t_b = meta_b.get("elapsed_seconds")
        t_w = meta_w.get("elapsed_seconds")
        if t_b is not None or t_w is not None:
            line = f"  {'Runtime':<28s} {_fmt_time(t_b):>10s} {_fmt_time(t_w):>10s}"
            if t_b and t_w:
                line += f" {'':>4s}{t_w / t_b:.1f}x"
            print(line)

        calls_b = stats_b.get("api_calls")
        calls_w = stats_w.get("api_calls")
        if calls_b is not None or calls_w is not None:
            line = f"  {'API calls':<28s} {_fmt_int(calls_b):>10s} {_fmt_int(calls_w):>10s}"
            print(line)

        tokens_b = stats_b.get("total_tokens")
        tokens_w = stats_w.get("total_tokens")
        if tokens_b is not None or tokens_w is not None:
            line = f"  {'Total tokens':<28s} {_fmt_int(tokens_b):>10s} {_fmt_int(tokens_w):>10s}"
            print(line)

    # Show approach.md summaries if they exist
    print()
    for sub in ("baseline", "with_pl"):
        approach = challenge_dir / "submissions" / sub / "approach.md"
        if approach.exists():
            print(f"  {sub} approach: see submissions/{sub}/approach.md")

    print()


def _print_efficiency_multi(challenge_dir, datasets):
    """Print efficiency stats for multi-dataset comparison."""
    # Aggregate stats across datasets for each submission
    for sub_label, sub_name in [("baseline", "baseline"), ("with_pl", "with_pl")]:
        pass  # Just collecting data below

    has_any = False
    time_b = 0.0
    time_w = 0.0
    calls_b = 0
    calls_w = 0
    tokens_b = 0
    tokens_w = 0

    for ds in datasets:
        for sub, accum in [("baseline", "b"), ("with_pl", "w")]:
            meta = _load_meta_dataset(challenge_dir, sub, ds)
            stats = _load_stats_dataset(challenge_dir, sub, ds)
            t = meta.get("elapsed_seconds", 0) or 0
            c = stats.get("api_calls", 0) or 0
            tok = stats.get("total_tokens", 0) or 0
            if accum == "b":
                time_b += t
                calls_b += c
                tokens_b += tok
            else:
                time_w += t
                calls_w += c
                tokens_w += tok
            if t or c or tok:
                has_any = True

    if has_any:
        print()
        print(f"  {'— Efficiency (total) —':<28s} {'baseline':>10s} {'with_pl':>10s}")

        if time_b or time_w:
            line = f"  {'Runtime':<28s} {_fmt_time(time_b):>10s} {_fmt_time(time_w):>10s}"
            if time_b and time_w:
                line += f" {'':>4s}{time_w / time_b:.1f}x"
            print(line)

        if calls_b or calls_w:
            print(f"  {'API calls':<28s} {_fmt_int(calls_b):>10s} {_fmt_int(calls_w):>10s}")

        if tokens_b or tokens_w:
            print(f"  {'Total tokens':<28s} {_fmt_int(tokens_b):>10s} {_fmt_int(tokens_w):>10s}")


def _load_stats_flat(challenge_dir, submission_name):
    """Load stats.json for a flat submission, or return empty dict."""
    stats_path = challenge_dir / "submissions" / submission_name / "stats.json"
    if stats_path.exists():
        with open(stats_path) as f:
            return json.load(f)
    return {}


def _load_meta_flat(challenge_dir, submission_name):
    """Load meta.json for a flat submission, or return empty dict."""
    meta_path = challenge_dir / "submissions" / submission_name / "meta.json"
    if meta_path.exists():
        with open(meta_path) as f:
            return json.load(f)
    return {}


def _load_stats_dataset(challenge_dir, submission_name, dataset):
    """Load stats.json for a per-dataset submission."""
    stats_path = challenge_dir / "submissions" / submission_name / dataset / "stats.json"
    if stats_path.exists():
        with open(stats_path) as f:
            return json.load(f)
    return {}


def _load_meta_dataset(challenge_dir, submission_name, dataset):
    """Load meta.json for a per-dataset submission."""
    meta_path = challenge_dir / "submissions" / submission_name / dataset / "meta.json"
    if meta_path.exists():
        with open(meta_path) as f:
            return json.load(f)
    return {}


def _fmt_int(val):
    """Format an integer with commas, or dash if None."""
    if val is None:
        return "—"
    return f"{int(val):,}"


def _fmt_time(seconds):
    """Format seconds as a readable string."""
    if seconds is None or seconds == 0:
        return "—"
    if seconds < 60:
        return f"{seconds:.0f}s"
    m, s = divmod(seconds, 60)
    return f"{int(m)}m{int(s)}s"


def _collect_blocked_ids(challenge_dir, submission_names):
    """Union blocked_ids.json from all submissions (flat layout). Returns set of IDs."""
    blocked = set()
    for name in submission_names:
        blocked_path = challenge_dir / "submissions" / name / "blocked_ids.json"
        if blocked_path.exists():
            with open(blocked_path) as f:
                blocked.update(json.load(f))
    return blocked


def _eval_quiet(challenge_dir, submission_name, exclude_file=None):
    """Run evaluate.py for a flat submission and return metrics dict without printing."""
    eval_py = challenge_dir / "evaluate.py"
    submission_dir = challenge_dir / "submissions" / submission_name
    predictions = submission_dir / "predictions.jsonl"

    if not eval_py.exists() or not submission_dir.exists() or not predictions.exists():
        return None

    cmd = [sys.executable, str(eval_py), str(submission_dir)]
    if exclude_file:
        cmd += ["--exclude", str(exclude_file)]

    result = subprocess.run(
        cmd,
        cwd=challenge_dir,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return None

    return _parse_metrics(result.stdout)


def _eval_quiet_dataset(challenge_dir, submission_name, dataset, exclude_file=None):
    """Run evaluate.py for a per-dataset submission and return metrics dict."""
    eval_py = challenge_dir / "evaluate.py"
    submission_dir = challenge_dir / "submissions" / submission_name / dataset
    predictions = submission_dir / "predictions.jsonl"

    if not eval_py.exists() or not submission_dir.exists() or not predictions.exists():
        return None

    cmd = [sys.executable, str(eval_py), str(submission_dir)]
    if exclude_file:
        cmd += ["--exclude", str(exclude_file)]

    result = subprocess.run(
        cmd,
        cwd=challenge_dir,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return None

    return _parse_metrics(result.stdout)


def main():
    parser = argparse.ArgumentParser(
        description="Paper Lantern Challenges",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # list
    subparsers.add_parser("list", help="List available challenges")

    # setup
    p_setup = subparsers.add_parser("setup", help="Run data setup for a challenge")
    p_setup.add_argument("challenge", help="Challenge name")

    # run
    p_run = subparsers.add_parser("run", help="Run classify.py + evaluate for a submission")
    p_run.add_argument("challenge", help="Challenge name")
    p_run.add_argument("submission", help="Submission name (e.g. baseline, with_pl, my_attempt)")
    p_run.add_argument("--dataset", help="Dataset to run (e.g. cfpb, cwe). Omit to run all.")
    p_run.add_argument("--force", action="store_true", help="Re-run even if predictions.jsonl exists")

    # eval
    p_eval = subparsers.add_parser("eval", help="Evaluate a submission (no re-run)")
    p_eval.add_argument("challenge", help="Challenge name")
    p_eval.add_argument("submission", help="Submission name")
    p_eval.add_argument("--dataset", help="Dataset to evaluate (for multi-dataset challenges)")

    # compare
    p_compare = subparsers.add_parser("compare", help="Compare baseline vs with_pl")
    p_compare.add_argument("challenge", help="Challenge name")

    args = parser.parse_args()

    commands = {
        "list": cmd_list,
        "setup": cmd_setup,
        "run": cmd_run,
        "eval": cmd_eval,
        "compare": cmd_compare,
    }
    commands[args.command](args)


if __name__ == "__main__":
    main()
