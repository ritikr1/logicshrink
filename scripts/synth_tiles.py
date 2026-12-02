"""Emit Verilog for sampled weight tiles of a run and synthesise them.

Every run is sampled at the same tile positions (fixed seed), so runs are
directly comparable. Writes runs/<name>/synth.json with gates per weight.

    python scripts/synth_tiles.py runs/qat_int4 runs/proxy_int4 --tile 64 --n-tiles 6
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from logicshrink import acc_bits, build_ir, emit_verilog  # noqa: E402
from logicshrink.synth import have_yosys, synth_verilog  # noqa: E402


def positions(shape, tile, n, seed=0):
    rng = np.random.default_rng(seed)
    R, C = shape
    return [(int(rng.integers(0, R // tile)) * tile, int(rng.integers(0, C // tile)) * tile) for _ in range(n)]


def job(args):
    run, mat, r0, c0, W, chunk, in_bits, use_yosys, keep = args
    ob = acc_bits(W, in_bits)
    rec = dict(matrix=mat, r0=r0, c0=c0, weights=int(W.size), nonzero=int((W != 0).sum()))
    for tag, ir in (("flat", build_ir(W)), ("cse", build_ir(W, chunk=chunk))):
        rec[f"adders_{tag}"] = ir.adders()
        rec[f"partials_{tag}"] = len(ir.partials)
        if use_yosys:
            text = emit_verilog(ir, in_bits, ob)
            kd = Path(run) / "verilog" / f"{mat}_{r0}_{c0}_{tag}" if keep else None
            rec[f"cells_{tag}"] = synth_verilog(text, keep_dir=kd)["cells"]
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--tile", type=int, default=64)
    ap.add_argument("--n-tiles", type=int, default=6, help="tiles per matrix")
    ap.add_argument("--chunk", type=int, default=8)
    ap.add_argument("--in-bits", type=int, default=8, help="activation width")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--keep-verilog", action="store_true")
    ap.add_argument("--no-yosys", action="store_true")
    a = ap.parse_args()

    use_yosys = have_yosys() and not a.no_yosys
    if not use_yosys:
        print("! yosys not used: reporting analytic adder counts only")

    for run in a.runs:
        z = np.load(Path(run) / "weights.npz")
        jobs = []
        for key in sorted(k for k in z.files if k.endswith("_int")):
            W = z[key].astype(np.int64)
            for r0, c0 in positions(W.shape, a.tile, a.n_tiles):
                jobs.append((run, key[:-4], r0, c0, W[r0:r0 + a.tile, c0:c0 + a.tile],
                             a.chunk, a.in_bits, use_yosys, a.keep_verilog))
        with ProcessPoolExecutor(a.jobs) as ex:
            tiles = list(ex.map(job, jobs))
        nw = sum(t["weights"] for t in tiles)
        summary = dict(tile=a.tile, n_tiles=len(tiles), chunk=a.chunk, in_bits=a.in_bits,
                       adders_per_w_flat=sum(t["adders_flat"] for t in tiles) / nw,
                       adders_per_w_cse=sum(t["adders_cse"] for t in tiles) / nw)
        if use_yosys:
            for tag in ("flat", "cse"):
                per = np.array([t[f"cells_{tag}"] / t["weights"] for t in tiles])
                summary[f"cells_per_w_{tag}"] = float(per.mean())
                summary[f"cells_per_w_{tag}_sem"] = float(per.std(ddof=1) / np.sqrt(len(per))) if len(per) > 1 else 0.0
        (Path(run) / "synth.json").write_text(json.dumps(dict(summary=summary, tiles=tiles), indent=2))
        print(run, json.dumps(summary))


if __name__ == "__main__":
    main()
