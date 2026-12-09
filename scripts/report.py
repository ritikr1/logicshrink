"""Collect runs into a table and plot gates/weight vs perplexity.

    python scripts/report.py runs/*  --out results
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    rows = []
    for run in map(Path, a.runs):
        if not (run / "metrics.json").exists() or not (run / "synth.json").exists():
            continue
        m = json.loads((run / "metrics.json").read_text())
        s = json.loads((run / "synth.json").read_text())["summary"]
        rows.append(dict(run=run.name, bits=m["bits"], steps=m["steps"], lam=m["lam"], cb=m["cb"],
                         prune=m["prune"], ppl_fp=round(m["ppl_fp"], 3), ppl=round(m["ppl"], 3),
                         ppl_c4=round(m.get("ppl_c4", float("nan")), 3),
                         density=round(m["density"], 3), csd_per_w=round(m["csd_per_weight"], 3),
                         adders_per_w_flat=round(s["adders_per_w_flat"], 3),
                         adders_per_w_cse=round(s["adders_per_w_cse"], 3),
                         cells_per_w_flat=round(s.get("cells_per_w_flat", float("nan")), 2),
                         cells_per_w_cse=round(s.get("cells_per_w_cse", float("nan")), 2)))
    if not rows:
        raise SystemExit("no runs with both metrics.json and synth.json")
    rows.sort(key=lambda r: r["ppl"])
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)

    keys = list(rows[0].keys())
    widths = [max(len(k), *(len(str(r[k])) for r in rows)) for k in keys]
    print("  ".join(k.ljust(w) for k, w in zip(keys, widths)))
    for r in rows:
        print("  ".join(str(r[k]).ljust(w) for k, w in zip(keys, widths)))

    plot(rows, out)


# Run families, in fixed categorical order (validated reference palette, light mode).
FAMILIES = [
    ("No training (rounding only)", "#2a78d6", "s", lambda n: n in ("ptq_int4", "csdround_int4")),
    ("Int4 fine-tune baselines",    "#eb6834", "D", lambda n: n.startswith("qat_int4") or n.startswith("csdinit")),
    ("Int4 + adder proxy",          "#1baf7a", "o", lambda n: n.startswith("proxy_int4")),
    ("Int4 + proxy + sharing loss", "#eda100", "^", lambda n: n.startswith("proxy_cb") and "ternary" not in n),
    ("Ternary",                     "#e87ba4", "v", lambda n: "ternary" in n),
]
LABEL = {"ptq_int4", "csdround_int4", "qat_int4_prune50", "qat_ternary",
         "proxy_int4_lam1", "proxy_int4_lam3", "proxy_int4_lam10", "proxy_cb30_k4"}

OFFSET = {"qat_ternary": (-8, -3)}


def family(name):
    return next((f for f in FAMILIES if f[3](name)), FAMILIES[1])


def plot(rows, out):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    ykey = "cells_per_w_cse" if rows[0]["cells_per_w_cse"] == rows[0]["cells_per_w_cse"] else "adders_per_w_cse"
    ink, muted, grid = "#1f1f1e", "#6b6a64", "#e4e3dd"
    fig, ax = plt.subplots(figsize=(8, 5.2))
    # adder-proxy sweep as a connected line, ordered by lam
    sweep = sorted((r for r in rows if r["run"].startswith("proxy_int4_lam")), key=lambda r: r["lam"])
    if len(sweep) > 1:
        ax.plot([r["ppl"] for r in sweep], [r[ykey] for r in sweep], color="#1baf7a", lw=2, zorder=1)
    for name, color, marker, _ in FAMILIES:
        fr = [r for r in rows if family(r["run"])[0] == name]
        if fr:
            ax.scatter([r["ppl"] for r in fr], [r[ykey] for r in fr], s=95 if marker in "^v" else 70, color=color, marker=marker,
                       edgecolor="white", linewidth=1.2, label=name, zorder=3)
    for r in rows:
        if r["run"] in LABEL:
            ax.annotate(r["run"], (r["ppl"], r[ykey]), fontsize=8.5, color=ink,
                        xytext=OFFSET.get(r["run"], (7, -3)), textcoords="offset points",
                        ha="right" if r["run"] in OFFSET else "left")
    q = next((r for r in rows if r["run"] == "qat_int4"), None)
    if q:  # crowded corner: label with a leader line
        ax.annotate("qat_int4", (q["ppl"], q[ykey]), xytext=(45, -2), textcoords="offset points", fontsize=8.5, color=ink,
                    arrowprops=dict(arrowstyle="-", color=muted, lw=0.8))
    fp = rows[0]["ppl_fp"]
    ax.axvline(fp, color=muted, ls="--", lw=1, zorder=0)
    ax.text(fp, ax.get_ylim()[1], " original fp32 model", color=muted, fontsize=8.5, va="top")
    ax.set_xlabel("WikiText-2 perplexity (lower is better)", color=ink)
    ax.set_ylabel("Logic cells per weight, Yosys (lower is better)" if ykey.startswith("cells")
                  else "Adders per weight (lower is better)", color=ink)
    ax.set_title("Gates per weight vs accuracy (single seed)", color=ink, loc="left")
    ax.grid(color=grid, lw=0.8); ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(muted); ax.tick_params(colors=muted)
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3)
    fig.tight_layout()
    fig.savefig(out / "gates_vs_ppl.png", dpi=160)
    print(f"plot -> {out / 'gates_vs_ppl.png'}")


if __name__ == "__main__":
    main()
