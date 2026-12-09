"""Run Yosys + ABC on an emitted tile and parse the gate count.

synth runs with -noabc, then one ABC pass with a plain `strash; map` script maps
to simple gates. ABC's default optimisation script on these wide adder trees took
>30 min per 32x32 tile (vs ~6 s). Counts are therefore lightly optimised: good for
comparing runs, not a best-achievable gate count.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from pathlib import Path

GATES = "AND,NAND,OR,NOR,XOR,XNOR,ANDNOT,ORNOT,MUX"

SCRIPT = """\
read_verilog -sv {vfile}
synth -flatten -noabc -top {top}
abc -g {gates} -script +strash;map
opt_clean
stat
"""


def have_yosys() -> bool:
    return shutil.which("yosys") is not None


def _parse_cells(log: str) -> int:
    # Yosys <= 0.4x: "Number of cells:   1234"; newer: "   1234 cells"
    hits = re.findall(r"Number of cells:\s+(\d+)", log) or re.findall(r"^\s*(\d+)\s+cells\s*$", log, re.M)
    if not hits:
        if "wire bits" in log[log.rfind("=== "):] if "=== " in log else False:
            return 0   # Yosys >= 0.5x omits the cells line when a design has no cells (e.g. x * 4)
        raise RuntimeError("could not find a cell count in the yosys log")
    return int(hits[-1])


def _parse_types(log: str) -> dict[str, int]:
    tail = log[log.rfind("=== "):] if "=== " in log else log
    out = {}
    for name, n in re.findall(r"^\s*\$_(\w+)_\s+(\d+)\s*$", tail, re.M):
        out[name] = int(n)
    for n, name in re.findall(r"^\s*(\d+)\s+\$_(\w+)_\s*$", tail, re.M):
        out[name] = int(n)
    return out


def synth_verilog(text: str, top: str = "tile", timeout: int = 600,
                  keep_dir: str | Path | None = None) -> dict:
    """Synthesise Verilog text; returns {'cells': int, 'by_type': {...}}."""
    if not have_yosys():
        raise RuntimeError("yosys not found on PATH (macOS: brew install yosys)")
    with tempfile.TemporaryDirectory() as td:
        d = Path(keep_dir) if keep_dir else Path(td)
        d.mkdir(parents=True, exist_ok=True)
        vfile = d / f"{top}.v"
        vfile.write_text(text)
        ys = d / f"{top}.ys"
        ys.write_text(SCRIPT.format(vfile=vfile, top=top, gates=GATES))
        res = subprocess.run(["yosys", "-q", "-l", str(d / f"{top}.log"), "-s", str(ys)],
                             capture_output=True, text=True, timeout=timeout)
        log = (d / f"{top}.log").read_text() if (d / f"{top}.log").exists() else res.stdout
        if res.returncode != 0:
            raise RuntimeError(f"yosys failed:\n{res.stderr[-2000:]}")
        return {"cells": _parse_cells(log), "by_type": _parse_types(log)}
