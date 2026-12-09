"""Adder counts over whole matrices (not sampled tiles), at several sharing widths.

Synthesis only sees 64x64 tiles; this counts adders analytically over the full
quantised matrices, grouping rows into strips of --rows (sharing happens
within a strip). No Yosys needed.

    python scripts/full_adders.py runs_s0/* --out results/runs_s0/full_matrix_adders.csv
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
from logicshrink import build_ir  # noqa: E402

CHUNKS = (None, 8, 4)


def stats(args):
    run, rows = args
    z = np.load(Path(run) / "weights.npz")
    m = json.loads((Path(run) / "metrics.json").read_text())
    rec = dict(run=Path(run).name, ppl=round(m["ppl"], 3), ppl_c4=round(m.get("ppl_c4", float("nan")), 3))
    for ch in CHUNKS:
        adders = weights = 0
        for key in sorted(k for k in z.files if k.endswith("_int")):
            W = z[key].astype(np.int64)
            for r0 in range(0, W.shape[0], rows):
                adders += build_ir(W[r0:r0 + rows], chunk=ch).adders()
            weights += W.size
        rec[f"adders_per_w_{'flat' if ch is None else f'cse{ch}'}"] = round(adders / weights, 4)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--rows", type=int, default=256, help="rows per strip (sharing scope)")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    runs = [r for r in a.runs if (Path(r) / "weights.npz").exists()]
    with ProcessPoolExecutor(a.jobs) as ex:
        recs = sorted(ex.map(stats, [(r, a.rows) for r in runs]), key=lambda r: r["ppl"])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=recs[0].keys()); w.writeheader(); w.writerows(recs)
    for r in recs:
        print(r)


if __name__ == "__main__":
    main()
