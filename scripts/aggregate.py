"""Combine seeds and compare methods as curves at matched perplexity.

Each method is a family of runs swept along one knob (pruning ratio, ternary
threshold, proxy weight, allowed-set size). For every seed, a family's
(perplexity, gates/weight) points are reduced to their Pareto front and linearly
interpolated; the family is then read at shared target perplexities. Means and
standard deviations are over seeds.

    python scripts/aggregate.py runs_s0 runs_s1 runs_s2 --out results/v2
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

# name pattern -> (family label, color, marker); fixed order = legend order
FAMILIES = [
    ("Int4 + adder proxy (ours)",        "#1baf7a", "o", r"^(proxy_int4_lam[\d.]+|qat_int4)$"),
    ("Allowed-value set, int8 (Xu et al.)", "#2a78d6", "s", r"^allowed_k\d+$"),
    ("Allowed-value set, int4",          "#eda100", "P", r"^(allowed4_k\d+|qat_int4)$"),
    ("Int4 + magnitude pruning",         "#eb6834", "D", r"^(qat_int4_prune[\d.]+|qat_int4)$"),
    ("Ternary (threshold sweep)",        "#e87ba4", "v", r"^ternary_ts[\d.]+$"),
]
NO_TRAIN = {"ptq_int4", "csdround_int4"}


def knob(name: str) -> float:
    """Sweep value encoded in a run name (qat_int4 is the knob=0 end of its sweeps)."""
    m = re.search(r"(lam|prune|ts|k)([\d.]+)$", name)
    if name == "qat_int4":
        return 0.0
    return float(m.group(2)) if m else 0.0


def gates(run: Path) -> float:
    s = json.loads((run / "synth.json").read_text())["summary"]
    return s.get("cells_per_w_cse", s["adders_per_w_cse"])


def collect(seed_dirs):
    """{run_name: {seed_dir: {"ppl":..,"ppl_c4":..,"gates":..}}}"""
    data = defaultdict(dict)
    for sd in map(Path, seed_dirs):
        for run in sorted(p for p in sd.iterdir() if (p / "metrics.json").exists() and (p / "synth.json").exists()):
            m = json.loads((run / "metrics.json").read_text())
            data[run.name][sd.name] = dict(ppl=m["ppl"], ppl_c4=m.get("ppl_c4", np.nan), gates=gates(run))
    return data


def pareto(points):
    """Lower-left front of (ppl, gates) points, sorted by ppl."""
    front, best = [], np.inf
    for p, g in sorted(points):
        if g < best:
            front.append((p, g)); best = g
    return front


def interp(front, x):
    """Gates at perplexity x, or NaN outside the measured range (below: unreachable; above: sweep ends)."""
    if len(front) == 0 or x < front[0][0]:
        return np.nan
    ps, gs = zip(*front)
    return float(np.interp(x, ps, gs)) if x <= ps[-1] else np.inf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seed_dirs", nargs="+")
    ap.add_argument("--out", default="results/v2")
    ap.add_argument("--metric", default="ppl_c4", choices=["ppl", "ppl_c4"])
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    data = collect(a.seed_dirs)
    seeds = sorted({s for r in data.values() for s in r})

    # 1. per-run mean +/- sd over seeds
    rows = []
    for name, per in sorted(data.items()):
        arr = lambda k: np.array([v[k] for v in per.values()], float)
        rows.append(dict(run=name, n_seeds=len(per),
                         **{f"{k}_{st}": round(float(f(arr(k), **kw)), 3)
                            for k in ("ppl", "ppl_c4", "gates")
                            for st, f, kw in (("mean", np.mean, {}), ("sd", np.std, {"ddof": 1 if len(per) > 1 else 0}))}))
    with open(out / "runs_mean_sd.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)

    # 2. matched-perplexity comparison
    fam_runs = {lab: [n for n in data if re.match(pat, n)] for lab, _, _, pat in FAMILIES}
    fronts = {lab: {s: pareto([(data[n][s][a.metric], data[n][s]["gates"]) for n in runs if s in data[n]])
                    for s in seeds} for lab, runs in fam_runs.items()}
    all_ppl = [data[n][s][a.metric] for n in data for s in data[n] if n not in NO_TRAIN]
    targets = np.round(np.linspace(np.percentile(all_ppl, 10), np.percentile(all_ppl, 90), 6), 2)
    matched = []
    for t in targets:
        rec = {"target_" + a.metric: float(t)}
        for lab in fam_runs:
            vals = np.array([interp(fronts[lab][s], t) for s in seeds])
            if np.isinf(vals).any():
                rec[lab] = "beyond sweep"; continue
            vals = vals[~np.isnan(vals)]
            rec[lab] = (f"{vals.mean():.2f} ± {vals.std(ddof=1):.2f} (n={len(vals)})" if len(vals) > 1
                        else (f"{vals[0]:.2f} (n=1)" if len(vals) else "unreachable"))
        matched.append(rec)
    with open(out / f"matched_{a.metric}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=matched[0].keys()); w.writeheader(); w.writerows(matched)
    print(f"gates/weight at matched {a.metric} (mean ± sd over seeds):")
    for r in matched:
        print("  " + " | ".join(f"{k}: {v}" for k, v in r.items()))

    plot(data, fam_runs, out, seeds)


def plot(data, fam_runs, out, seeds):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    ink, muted, grid = "#1f1f1e", "#6b6a64", "#e4e3dd"
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, metric, title in zip(axes, ("ppl_c4", "ppl"), ("C4 validation (held-out, same domain)",
                                                           "WikiText-2 test (other domain)")):
        for lab, color, marker, _ in FAMILIES:
            pts = []
            for n in sorted(fam_runs[lab], key=lambda n: 7.0 if (n == "qat_int4" and "int4" in lab and "Allowed" in lab) else knob(n)):
                per = data[n]
                x = np.array([v[metric] for v in per.values()]); y = np.array([v["gates"] for v in per.values()])
                pts.append((x.mean(), y.mean(), x.std(ddof=1) if len(x) > 1 else 0, y.std(ddof=1) if len(y) > 1 else 0))
            if not pts:
                continue
            xs, ys, xe, ye = map(np.array, zip(*pts))
            ax.plot(xs, ys, color=color, lw=2, zorder=1)
            ax.errorbar(xs, ys, xerr=xe, yerr=ye, fmt=marker, ms=8, color=color, mec="white", mew=1.2,
                        elinewidth=1, capsize=0, label=lab, zorder=3)
        for n in NO_TRAIN & set(data):
            v = list(data[n].values())
            ax.scatter(np.mean([q[metric] for q in v]), np.mean([q["gates"] for q in v]),
                       marker="x", color=muted, s=50, zorder=2)
            ax.annotate(n, (np.mean([q[metric] for q in v]), np.mean([q["gates"] for q in v])),
                        fontsize=8, color=muted, xytext=(5, -3), textcoords="offset points")
        ax.set_title(title, color=ink, loc="left", fontsize=10)
        ax.set_xlabel("Perplexity (lower is better)", color=ink)
        ax.grid(color=grid, lw=0.8); ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(muted); ax.tick_params(colors=muted)
    axes[0].set_ylabel("Logic cells per weight, Yosys (lower is better)", color=ink)
    fig.suptitle(f"Gates per weight vs accuracy, mean ± sd over {len(seeds)} seed(s)", color=ink, x=0.01, ha="left")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=9, loc="lower center", ncol=5)
    fig.tight_layout(rect=(0, 0.07, 1, 0.96))
    fig.savefig(out / "gates_vs_ppl_seeds.png", dpi=160)
    print(f"plot -> {out / 'gates_vs_ppl_seeds.png'}")


if __name__ == "__main__":
    main()
