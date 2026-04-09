"""
In-depth analysis of SummEval baseline vs with_pl predictions.
"""
import json
import numpy as np
from scipy.stats import spearmanr
from collections import defaultdict

DIMS = ["coherence", "consistency", "fluency", "relevance"]

# ── Load data ──────────────────────────────────────────────────────────────
def load_jsonl(path):
    with open(path) as f:
        return {r["id"]: r for r in (json.loads(l) for l in f)}

gt = load_jsonl("submissions/../.eval/ground_truth.jsonl")
baseline = load_jsonl("submissions/baseline/predictions.jsonl")
with_pl = load_jsonl("submissions/with_pl/predictions.jsonl")

with open("submissions/with_pl/blocked_ids.json") as f:
    blocked = json.load(f)

# Shared IDs (all three have predictions)
shared_ids = sorted(set(gt) & set(baseline) & set(with_pl))
print(f"Ground truth: {len(gt)} | Baseline: {len(baseline)} | With_PL: {len(with_pl)}")
print(f"Blocked IDs: {blocked}")
print(f"Shared IDs for analysis: {len(shared_ids)}")
print()

# ── 1. Per-dimension stats and correlations ────────────────────────────────
print("=" * 80)
print("1. PER-DIMENSION STATISTICS AND SPEARMAN CORRELATIONS")
print("=" * 80)

for dim in DIMS:
    gt_vals = np.array([gt[i][dim] for i in shared_ids])
    bl_vals = np.array([baseline[i][dim] for i in shared_ids])
    pl_vals = np.array([with_pl[i][dim] for i in shared_ids])

    rho_bl, p_bl = spearmanr(gt_vals, bl_vals)
    rho_pl, p_pl = spearmanr(gt_vals, pl_vals)

    print(f"\n--- {dim.upper()} ---")
    print(f"  {'':20s} {'Mean':>8s} {'Std':>8s} {'Min':>8s} {'Max':>8s}")
    for name, vals in [("Ground Truth", gt_vals), ("Baseline", bl_vals), ("With_PL", pl_vals)]:
        print(f"  {name:20s} {vals.mean():8.3f} {vals.std():8.3f} {vals.min():8.3f} {vals.max():8.3f}")
    print(f"  Spearman (baseline vs gt): {rho_bl:.4f}  (p={p_bl:.4e})")
    print(f"  Spearman (with_pl vs gt):  {rho_pl:.4f}  (p={p_pl:.4e})")
    print(f"  Delta (with_pl - baseline): {rho_pl - rho_bl:+.4f}")

# ── 2. Largest residuals per dimension ─────────────────────────────────────
print()
print("=" * 80)
print("2. LARGEST RESIDUALS (absolute error) PER DIMENSION — TOP 5")
print("=" * 80)

for dim in DIMS:
    print(f"\n--- {dim.upper()} ---")
    rows = []
    for i in shared_ids:
        g = gt[i][dim]
        b = baseline[i][dim]
        p = with_pl[i][dim]
        rows.append((i, g, b, p, abs(b - g), abs(p - g)))
    # Sort by max residual across either submission
    rows.sort(key=lambda r: max(r[4], r[5]), reverse=True)
    print(f"  {'ID':20s} {'GT':>7s} {'BL':>7s} {'PL':>7s} {'|BL-GT|':>8s} {'|PL-GT|':>8s}")
    for i, g, b, p, rb, rp in rows[:5]:
        print(f"  {i:20s} {g:7.3f} {b:7.3f} {p:7.3f} {rb:8.3f} {rp:8.3f}")

# ── 3. Rounding behavior analysis ─────────────────────────────────────────
print()
print("=" * 80)
print("3. ROUNDING BEHAVIOR ANALYSIS")
print("=" * 80)

# Collect all unique score values per submission
for label, data in [("Baseline", baseline), ("With_PL", with_pl), ("Ground Truth", gt)]:
    all_vals = set()
    for i in shared_ids:
        for dim in DIMS:
            all_vals.add(round(data[i][dim], 6))
    sorted_vals = sorted(all_vals)
    print(f"\n{label} unique score values ({len(sorted_vals)}):")
    print(f"  {sorted_vals}")

# Check if rounding with_pl to 0.5 increments would help
print("\n--- What if with_pl scores were rounded to nearest 0.5? ---")
def round_to_half(x):
    return round(x * 2) / 2

for dim in DIMS:
    gt_vals = np.array([gt[i][dim] for i in shared_ids])
    pl_vals = np.array([with_pl[i][dim] for i in shared_ids])
    pl_rounded = np.array([round_to_half(with_pl[i][dim]) for i in shared_ids])

    rho_orig, _ = spearmanr(gt_vals, pl_vals)
    rho_rounded, _ = spearmanr(gt_vals, pl_rounded)
    print(f"  {dim:12s}: original rho={rho_orig:.4f}, rounded-to-0.5 rho={rho_rounded:.4f}, delta={rho_rounded - rho_orig:+.4f}")

# Check if rounding baseline to 1/3 increments would hurt
print("\n--- What if baseline scores were rounded to nearest 1/3? ---")
def round_to_third(x):
    return round(x * 3) / 3

for dim in DIMS:
    gt_vals = np.array([gt[i][dim] for i in shared_ids])
    bl_vals = np.array([baseline[i][dim] for i in shared_ids])
    bl_rounded = np.array([round_to_third(baseline[i][dim]) for i in shared_ids])

    rho_orig, _ = spearmanr(gt_vals, bl_vals)
    rho_rounded, _ = spearmanr(gt_vals, bl_rounded)
    print(f"  {dim:12s}: original rho={rho_orig:.4f}, rounded-to-1/3 rho={rho_rounded:.4f}, delta={rho_rounded - rho_orig:+.4f}")

# ── 4. Variance compression analysis ──────────────────────────────────────
print()
print("=" * 80)
print("4. VARIANCE / COMPRESSION ANALYSIS")
print("=" * 80)

print(f"\n  {'Dimension':12s} {'GT std':>8s} {'BL std':>8s} {'PL std':>8s} {'BL/GT':>8s} {'PL/GT':>8s}")
for dim in DIMS:
    gt_std = np.std([gt[i][dim] for i in shared_ids])
    bl_std = np.std([baseline[i][dim] for i in shared_ids])
    pl_std = np.std([with_pl[i][dim] for i in shared_ids])
    print(f"  {dim:12s} {gt_std:8.3f} {bl_std:8.3f} {pl_std:8.3f} {bl_std/gt_std:8.3f} {pl_std/gt_std:8.3f}")

print("\n  Ratio < 1 means compressed (less spread than GT). Ratio > 1 means more spread.")

# Also check correlation between GT scores and absolute errors
print(f"\n  Score-dependent errors (does accuracy depend on GT score level)?")
for dim in DIMS:
    gt_vals = np.array([gt[i][dim] for i in shared_ids])
    bl_errs = np.array([abs(baseline[i][dim] - gt[i][dim]) for i in shared_ids])
    pl_errs = np.array([abs(with_pl[i][dim] - gt[i][dim]) for i in shared_ids])
    rho_bl, _ = spearmanr(gt_vals, bl_errs)
    rho_pl, _ = spearmanr(gt_vals, pl_errs)
    print(f"  {dim:12s}: corr(GT, |BL error|)={rho_bl:+.3f}, corr(GT, |PL error|)={rho_pl:+.3f}")

# ── 5. Where baseline and with_pl disagree most ───────────────────────────
print()
print("=" * 80)
print("5. LARGEST DISAGREEMENTS BETWEEN BASELINE AND WITH_PL — TOP 10")
print("=" * 80)

disagree = []
for i in shared_ids:
    total_diff = sum(abs(baseline[i][d] - with_pl[i][d]) for d in DIMS)
    disagree.append((i, total_diff))
disagree.sort(key=lambda x: x[1], reverse=True)

print(f"\n  {'ID':20s} {'Dim':12s} {'GT':>7s} {'BL':>7s} {'PL':>7s} {'BL-GT':>7s} {'PL-GT':>7s}")
for i, total_diff in disagree[:10]:
    first = True
    for dim in DIMS:
        g = gt[i][dim]
        b = baseline[i][dim]
        p = with_pl[i][dim]
        if abs(b - p) >= 0.5:  # only show dims where they disagree
            prefix = f"  {i:20s}" if first else f"  {'':20s}"
            print(f"{prefix} {dim:12s} {g:7.3f} {b:7.3f} {p:7.3f} {b-g:+7.3f} {p-g:+7.3f}")
            first = False
    if not first:
        print(f"  {'':20s} (total |BL-PL| = {total_diff:.3f})")
    print()

# ── 6. Counterfactual: with_pl + baseline's fluency ───────────────────────
print("=" * 80)
print("6. COUNTERFACTUAL: WITH_PL USING BASELINE'S FLUENCY SCORES")
print("=" * 80)

rhos_original = {}
rhos_counterfactual = {}

for dim in DIMS:
    gt_vals = np.array([gt[i][dim] for i in shared_ids])

    # Original with_pl
    pl_vals = np.array([with_pl[i][dim] for i in shared_ids])
    rhos_original[dim], _ = spearmanr(gt_vals, pl_vals)

    # Counterfactual: use baseline fluency, with_pl for rest
    if dim == "fluency":
        cf_vals = np.array([baseline[i][dim] for i in shared_ids])
    else:
        cf_vals = pl_vals
    rhos_counterfactual[dim], _ = spearmanr(gt_vals, cf_vals)

avg_orig = np.mean(list(rhos_original.values()))
avg_cf = np.mean(list(rhos_counterfactual.values()))

# Also compute baseline averages for reference
rhos_baseline = {}
for dim in DIMS:
    gt_vals = np.array([gt[i][dim] for i in shared_ids])
    bl_vals = np.array([baseline[i][dim] for i in shared_ids])
    rhos_baseline[dim], _ = spearmanr(gt_vals, bl_vals)
avg_bl = np.mean(list(rhos_baseline.values()))

print(f"\n  {'Dimension':12s} {'Baseline':>10s} {'With_PL':>10s} {'CF(PL+BL_flu)':>14s}")
for dim in DIMS:
    print(f"  {dim:12s} {rhos_baseline[dim]:10.4f} {rhos_original[dim]:10.4f} {rhos_counterfactual[dim]:14.4f}")
print(f"  {'AVERAGE':12s} {avg_bl:10.4f} {avg_orig:10.4f} {avg_cf:14.4f}")
print(f"\n  Counterfactual avg vs baseline avg: {avg_cf - avg_bl:+.4f}")
print(f"  Counterfactual avg vs with_pl avg:  {avg_cf - avg_orig:+.4f}")
print(f"  => Replacing fluency alone {'would' if avg_cf > avg_orig else 'would NOT'} close the gap.")

# ── 7. Bonus: per-example total Spearman contribution analysis ─────────────
print()
print("=" * 80)
print("7. BONUS: FLUENCY DEEP DIVE — SCORE DISTRIBUTIONS")
print("=" * 80)

from collections import Counter

bl_flu = [baseline[i]["fluency"] for i in shared_ids]
pl_flu = [with_pl[i]["fluency"] for i in shared_ids]
gt_flu = [gt[i]["fluency"] for i in shared_ids]

print("\nFluency score frequency distributions:")
for label, vals in [("GT", gt_flu), ("Baseline", bl_flu), ("With_PL", pl_flu)]:
    c = Counter(round(v, 4) for v in vals)
    sorted_items = sorted(c.items())
    print(f"\n  {label}:")
    for val, count in sorted_items:
        bar = "#" * count
        print(f"    {val:7.3f}: {count:3d} {bar}")

# Fluency: check if with_pl has too many mid-range scores
print(f"\nFluency mean absolute error:")
bl_mae = np.mean([abs(baseline[i]["fluency"] - gt[i]["fluency"]) for i in shared_ids])
pl_mae = np.mean([abs(with_pl[i]["fluency"] - gt[i]["fluency"]) for i in shared_ids])
print(f"  Baseline MAE: {bl_mae:.4f}")
print(f"  With_PL MAE:  {pl_mae:.4f}")

print()
print("=" * 80)
print("DONE")
print("=" * 80)
