"""Packed and padded descriptors must tile and reduce identically."""

import gc
import os
import weakref
from copy import copy
from dataclasses import replace

import numpy as np
import pytest

from renocore import BlockTerm, CBlockTape, Pool

WORKERS = min(8, len(os.sched_getaffinity(0)))


def random(rng, size, dtype):
    x = rng.standard_normal(size)
    if dtype == np.complex128:
        x = x + 1j * rng.standard_normal(size)
    return x


def op(a, off, m, n, flag):
    b = a[off : off + m * n]
    b = b.reshape(n, m).T if flag in (1, 2) else b.reshape(m, n)
    return b.conj() if flag in (2, 3) else b


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_tiling_sharing_and_lane_order(dtype):
    rng = np.random.default_rng(921)
    # Three stripes share X@R.
    rows = [[79, 53, 67, 13, 500, 0, 2, 17, 2, 3]]
    # Reuse X@R across distinct left operators and row counts.
    rows.extend(
        [[5, 4, 9, 6, 5, 4200, 1, 7, 1, 2], [11, 4, 9, 6, 5, 4300, 11, 7, 2, 2]]
    )
    # Test lane-local products across the microkernel cutoff and transpose modes.
    for j in range(70):
        for i in range(16):
            rows.append(
                [
                    4 + j % 5,
                    8,
                    4 + i,
                    6 + j % 7,
                    1800 + 16 * j + i,
                    4400 + 64 * j,
                    i,
                    3 * j,
                    i // 4,
                    i % 4,
                ]
            )
    rng.shuffle(rows)
    table = np.array(rows, np.int64)
    alpha = random(rng, len(rows), dtype)
    terms = [
        BlockTerm(*r[:8], a, "NTCK"[r[8]], "NTCK"[r[9]]) for r, a in zip(rows, alpha)
    ]
    with Pool(1) as single, Pool(WORKERS) as multi:
        tapes = [
            t
            for p in (single, multi)
            for t in (
                CBlockTape.from_array(p, table, alpha),
                CBlockTape(p, terms, dtype),
            )
        ]
        for t in tapes:
            assert t.shared_products == 2
            assert t.output_stripes == 75
            assert t.sizes[-1] <= 67 * 53 + 9 * 4 + WORKERS * 8 * 19
        for _ in range(2):
            x, y, left, right = [random(rng, n, dtype) for n in tapes[0].sizes[:4]]
            expected = y.copy()
            for (m, n, k, l, a, b, c, d, tl, tr), weight in zip(rows, alpha):
                z = op(left, c, m, k, tl) @ (op(x, a, k, l, 0) @ op(right, d, l, n, tr))
                expected[b : b + m * n] += weight * z.ravel()
            baseline = tapes[0](x, y.copy(), left, right, accumulate=True)
            np.testing.assert_allclose(baseline, expected, rtol=1e-12, atol=1e-11)
            for t in tapes[1:]:
                actual = t(x, y.copy(), left, right, accumulate=True)
                assert baseline.tobytes() == actual.tobytes()


def test_shared_product_identity_includes_strides_and_conjugation():
    rng = np.random.default_rng(127)
    base = BlockTerm(3, 3, 4, 3, 0, 0, 0, 0)
    with Pool(WORKERS) as p:
        terms = [
            base,
            replace(base, ldx=6),
            replace(base, ldr=6),
            replace(base, op_r="K"),
        ]
        tape = CBlockTape(p, terms, np.complex128)
        assert tape.shared_products == 0
        assert CBlockTape(p, terms * 2, np.complex128).shared_products == 4
        x, y, left, right = [random(rng, n, np.complex128) for n in tape.sizes[:4]]
        l = left.reshape(3, 4)
        a = x[:12].reshape(4, 3)
        b = right[:9].reshape(3, 3)
        aa = x[np.arange(4)[:, None] * 6 + np.arange(3)]
        bb = right[np.arange(3)[:, None] * 6 + np.arange(3)]
        expected = l @ (a @ b + aa @ b + a @ bb + a @ b.conj())
        np.testing.assert_allclose(
            tape(x, y, left, right), expected.ravel(), atol=1e-12
        )


def test_finalizer_keeps_shared_owner_alive():
    with Pool(1) as p:
        tape = CBlockTape(p, [BlockTerm(1, 1, 1, 1, 0, 0, None, None)])
        owner = weakref.ref(tape._program)
        clone = copy(tape)
        del tape
        gc.collect()
        assert owner() is not None
        assert clone(np.ones(1), np.zeros(1))[0] == 1
        del clone
        gc.collect()
        assert owner() is None


def test_recorder_failure_cleanup():
    with Pool(1) as p:
        table = np.array([[3, 4, 2, 3, 0, 0, 0, 0, 0, 0]] * 2, np.int64)
        for i, value in [
            (7, -1),
            (8, -1),
            (9, 2**50),
            (4, 2**59 - 1),
            (5, 4),
            (2, 2**31),
            (1, 0),
        ]:
            bad = table.copy()
            bad[1, i] = value
            with pytest.raises(ValueError):
                CBlockTape.from_array(p, bad, np.ones(2))
        for bad in [np.inf, np.nan, complex(0, np.nan)]:
            with pytest.raises(ValueError):
                CBlockTape.from_array(p, table, np.array([1.0, bad]))
        assert CBlockTape.from_array(p, table, np.ones(2)).shared_products == 1
