import numpy as np
import pytest

from logicshrink import acc_bits, build_ir, csd_digits, csd_round, emit_verilog, eval_verilog


@pytest.mark.parametrize("n", range(-200, 201))
def test_csd_digits(n):
    d = csd_digits(n)
    assert sum(s << sh for sh, s in d) == n
    shifts = sorted(sh for sh, _ in d)
    assert all(b - a >= 2 for a, b in zip(shifts, shifts[1:]))  # canonical: no adjacent nonzeros


def test_csd_examples():
    assert len(csd_digits(7)) == 2 and len(csd_digits(5)) == 2 and len(csd_digits(0)) == 0


def test_csd_round():
    v = np.array([2.9, 3.4, 5.2, 0.1, -6.8])
    assert list(csd_round(v, 7, tol=0.0)) == [3, 3, 5, 0, -7]
    r = csd_round(v, 7, tol=0.5)
    assert r[0] in (2, 4)                     # 3 has 2 digits, 2 and 4 have 1
    assert np.all(np.abs(r - v) <= 1.0)


def _matrices(rng):
    yield rng.integers(-7, 8, size=(16, 24))
    yield rng.integers(-1, 2, size=(32, 32))
    base = rng.integers(-7, 8, size=(4, 32))              # highly shared rows
    yield np.concatenate([base[rng.integers(0, 4, 20)] * rng.choice([-1, 1], (20, 1))])
    W = rng.integers(-7, 8, size=(8, 16)); W[2] = 0; yield W


@pytest.mark.parametrize("chunk", [None, 4, 8])
def test_ir_and_verilog_match_matmul(chunk):
    rng = np.random.default_rng(0)
    for W in _matrices(rng):
        ir = build_ir(W, chunk=chunk)
        ob = acc_bits(W, 8)
        text = emit_verilog(ir, 8, ob)
        for _ in range(5):
            x = rng.integers(-128, 128, size=W.shape[1])
            ref = W @ x
            assert np.array_equal(ir.evaluate(x), ref)
            assert np.array_equal(eval_verilog(text, x, ob), ref)


def test_sharing_reduces_adders_on_structured_matrix():
    rng = np.random.default_rng(1)
    base = rng.integers(-7, 8, size=(4, 64))
    W = base[rng.integers(0, 4, 64)] * rng.choice([-1, 1], (64, 1))
    assert build_ir(W, chunk=8).adders() < 0.5 * build_ir(W).adders()
