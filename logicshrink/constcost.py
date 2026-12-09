"""Synthesised area of y = x * c for every integer constant c.

Used by the restricted-value-set baseline (Xu et al., ASP-DAC 2024; Armeniakos
et al., IEEE TC 2023): rank constants by real multiplier area and only allow the
cheapest ones. Costs are measured once with Yosys and cached as JSON.

    python -m logicshrink.constcost --max-level 127 --out results/const_area_int8.json
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .synth import synth_verilog


def _const_mult_verilog(c: int, in_bits: int) -> str:
    out_bits = in_bits + max(abs(c), 1).bit_length() + 1
    return (f"module tile (input signed [{in_bits - 1}:0] x, output signed [{out_bits - 1}:0] y);\n"
            f"  assign y = x * {out_bits}'sd{abs(c)};\nendmodule\n")


def _cells(args) -> tuple[int, int]:
    c, in_bits = args
    if c == 0:
        return c, 0
    return c, synth_verilog(_const_mult_verilog(c, in_bits), timeout=120)["cells"]


def measure(max_level: int, in_bits: int = 8, jobs: int = 8) -> dict[int, int]:
    """Cells for |c| in 0..max_level (sign is assumed free: negation folds into the adder tree)."""
    with ProcessPoolExecutor(jobs) as ex:
        return dict(ex.map(_cells, [(c, in_bits) for c in range(max_level + 1)]))


def load(path: str | Path) -> dict[int, int]:
    return {int(k): v for k, v in json.loads(Path(path).read_text()).items()}


def cheapest_levels(costs: dict[int, int], k: int) -> list[int]:
    """0 plus the k cheapest positive constants (ties broken by size), mirrored: 2k+1 levels."""
    pos = sorted((c for c in costs if c > 0), key=lambda c: (costs[c], c))[:k]
    return sorted({0, *pos, *(-c for c in pos)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-level", type=int, default=127)
    ap.add_argument("--in-bits", type=int, default=8)
    ap.add_argument("--out", default="results/const_area_int8.json")
    a = ap.parse_args()
    costs = measure(a.max_level, a.in_bits)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(costs, indent=1))
    for k in (7, 15, 31):
        print(k, cheapest_levels(costs, k))


if __name__ == "__main__":
    main()
