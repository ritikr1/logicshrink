"""Step 0: check that the proxies track real Yosys gate counts before training.

Generates random and structured integer tiles, computes
  - csd:        total CSD nonzeros (what adder_proxy estimates, per weight)
  - adders:     adder count with no sharing
  - adders_cse: adder count with chunk sharing (what the codebook loss targets)
and synthesises each tile (flat and shared Verilog) with Yosys + ABC.

    python scripts/calibrate_proxy.py --n 200 --rows 32 --cols 32
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from logicshrink import acc_bits, build_ir, csd_cost, emit_verilog  # noqa: E402
from logicshrink.synth import have_yosys, synth_verilog  # noqa: E402

FAMILIES = ["uniform", "gaussian", "sparse", "ternary", "codebook", "low_csd"]


def make(family: str, R: int, C: int, rng: np.random.Generator) -> np.ndarray:
    if family == "uniform":
        return rng.integers(-7, 8, (R, C))
    if family == "gaussian":
        return np.clip(np.round(rng.normal(0, rng.uniform(1, 3), (R, C))), -7, 7).astype(int)
    if family == "sparse":
        W = rng.integers(-7, 8, (R, C))
        return W * (rng.random((R, C)) < rng.uniform(0.1, 0.7))
    if family == "ternary":
        return rng.choice([-1, 0, 1], (R, C), p=[(1 - (p := rng.uniform(0.2, 0.8))) / 2, p, (1 - p) / 2])
    if family == "codebook":  # rows assembled from a few chunk patterns -> high sharing
        k, K = 8, int(rng.integers(2, 32))
        cb = rng.integers(-7, 8, (C // k, K, k))
        idx = rng.integers(0, K, (R, C // k))
        sign = rng.choice([-1, 1], (R, C // k, 1))
        return (cb[np.arange(C // k), idx] * sign).reshape(R, C)
    if family == "low_csd":  # only powers of two (1 CSD digit each)
        return rng.choice([-4, -2, -1, 0, 1, 2, 4], (R, C))
    raise ValueError(family)


def measure(args):
    i, family, W, use_yosys, chunk = args
    ob = acc_bits(W, 8)
    flat, cse = build_ir(W), build_ir(W, chunk=chunk)
    row = dict(id=i, family=family, density=float((W != 0).mean()),
               csd=int(csd_cost(W).sum()), adders=flat.adders(), adders_cse=cse.adders())
    if use_yosys:
        row["cells_flat"] = synth_verilog(emit_verilog(flat, 8, ob))["cells"]
        row["cells_cse"] = synth_verilog(emit_verilog(cse, 8, ob))["cells"]
    return row


def corr(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    rank = lambda v: np.argsort(np.argsort(v))
    return float(np.corrcoef(a, b)[0, 1]), float(np.corrcoef(rank(a), rank(b))[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--rows", type=int, default=32)
    ap.add_argument("--cols", type=int, default=32)
    ap.add_argument("--chunk", type=int, default=8)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--out", default="results/calibration")
    ap.add_argument("--no-yosys", action="store_true")
    a = ap.parse_args()

    use_yosys = have_yosys() and not a.no_yosys
    if not use_yosys:
        print("! yosys not used: only analytic counts will be reported")
    rng = np.random.default_rng(0)
    jobs = [(i, f := FAMILIES[i % len(FAMILIES)], make(f, a.rows, a.cols, rng), use_yosys, a.chunk)
            for i in range(a.n)]
    with ProcessPoolExecutor(a.jobs) as ex:
        rows = list(ex.map(measure, jobs))

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    with open(out / "calibration.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)

    col = lambda k: [r[k] for r in rows]
    summary = {}
    if use_yosys:
        summary["csd_vs_cells_flat"] = corr(col("csd"), col("cells_flat"))
        summary["adders_vs_cells_flat"] = corr(col("adders"), col("cells_flat"))
        summary["adders_cse_vs_cells_cse"] = corr(col("adders_cse"), col("cells_cse"))
        summary["cells_per_adder_flat"] = float(np.sum(col("cells_flat")) / max(np.sum(col("adders")), 1))
        summary["cse_gain_cells"] = float(np.sum(col("cells_flat")) / np.sum(col("cells_cse")))
    summary["cse_gain_adders"] = float(np.sum(col("adders")) / max(np.sum(col("adders_cse")), 1))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print("(pearson, spearman) correlations and gains:")
    print(json.dumps(summary, indent=2))
    if use_yosys and summary["csd_vs_cells_flat"][1] < 0.9:
        print("! WARNING: proxy rank-correlation < 0.9. Fix the proxy before training on it.")
    if use_yosys and summary["adders_cse_vs_cells_cse"][1] < 0.9:
        print("! WARNING: shared-adder count rank-correlation < 0.9. The sharing term may not "
              "track real gates; check before training with --cb.")


if __name__ == "__main__":
    main()
