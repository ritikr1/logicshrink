"""Canonical signed digit (CSD) utilities.

A constant multiplier for an integer weight w costs roughly one adder per
nonzero CSD digit of w (digits in {-1, 0, +1}, no two adjacent nonzeros).
Example: 7 = 8 - 1 -> 2 nonzero digits instead of 3 in plain binary.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np


@lru_cache(maxsize=None)
def csd_digits(n: int) -> tuple[tuple[int, int], ...]:
    """Return CSD digits of n as ((shift, sign), ...), with sign in {+1, -1}.

    sum(sign << shift) == n, and no two digits have adjacent shifts.
    """
    n = int(n)
    neg = n < 0
    n = abs(n)
    out = []
    shift = 0
    while n:
        if n & 1:
            d = 2 - (n & 3)          # +1 if n%4==1, -1 if n%4==3
            n -= d
            out.append((shift, -d if neg else d))
        n >>= 1
        shift += 1
    return tuple(out)


def csd_nonzeros(n: int) -> int:
    return len(csd_digits(n))


def csd_cost_table(max_level: int) -> np.ndarray:
    """Nonzero-digit count for every integer in [-max_level, max_level]."""
    return np.array([csd_nonzeros(v) for v in range(-max_level, max_level + 1)])


def csd_cost(w_int: np.ndarray) -> np.ndarray:
    """Vectorised nonzero-digit count for an integer array."""
    w_int = np.asarray(w_int, dtype=np.int64)
    m = int(np.abs(w_int).max()) if w_int.size else 0
    table = csd_cost_table(m)
    return table[w_int + m]


def csd_round(w_scaled: np.ndarray, max_level: int, tol: float = 0.25) -> np.ndarray:
    """Training-free CSD-aware rounding.

    For each real value v (already divided by its scale), consider the integer
    levels within `0.5 + tol` of v and pick the one with the fewest CSD
    digits, breaking ties by distance. tol=0 is plain round-to-nearest.
    """
    v = np.clip(np.asarray(w_scaled, dtype=np.float64), -max_level, max_level)
    levels = np.arange(-max_level, max_level + 1)
    cost = csd_cost_table(max_level).astype(np.float64)
    dist = np.abs(v[..., None] - levels)                       # (..., L)
    allowed = dist <= 0.5 + tol
    # primary key: digit count, secondary key: distance
    score = np.where(allowed, cost * 10.0 + dist, np.inf)
    return levels[np.argmin(score, axis=-1)].astype(np.int64)
