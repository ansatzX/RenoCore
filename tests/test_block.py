"""Packed block rebinding, reduction order and LAPACK."""

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from renocore import BlockTerm, CBlockLapack, CBlockTape, CVectors, Pool

WORKERS = min(8, len(os.sched_getaffinity(0)))


@pytest.fixture
def pool():
    with Pool(WORKERS, spin_ns=0) as pool:
        yield pool


def values(rng, size, dtype):
    a = rng.standard_normal(size)
    if dtype == np.complex128:
        a = a + 1j * rng.standard_normal(size)
    return a


def matrix(a, start, m, n, ld, op="N"):
    if start is None:
        return np.eye(m, n)
    rows, cols = (m, n) if op in ("N", "K") else (n, m)
    stride = ld or cols
    b = a[start + np.arange(rows)[:, None] * stride + np.arange(cols)]
    return (
        b.conj() if op == "K" else b if op == "N" else b.T if op == "T" else b.T.conj()
    )


def reference(terms, x, y, left, right):
    out = y.copy()
    for t in terms:
        l = matrix(left, t.left, t.m, t.k, t.ldl, t.op_l)
        r = matrix(right, t.right, t.l, t.n, t.ldr, t.op_r)
        b = matrix(x, t.x, t.k, t.l, t.ldx)
        for i in range(t.m):
            off = t.y + (t.ldy or t.n) * i
            out[off : off + t.n] += t.alpha * (l[i] @ (b @ r))
    return out


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_transposes_padding_scalar_and_identity(pool, dtype):
    terms = []
    rng = np.random.default_rng(661)
    y = 3
    for m, n, k, l in [
        (4, 3, 5, 2),
        (38, 19, 12, 17),
        (1, 1, 1, 1),
        (1, 2, 1, 3),
        (5, 1, 4, 1),
        (5, 7, 5, 7),
        (79, 41, 56, 7),
    ]:
        for op_l, op_r in product("NTCK", repeat=2):
            alpha = -1.75 if dtype == np.float64 else 1.25 + 0.4j
            term = BlockTerm(
                m,
                n,
                k,
                l,
                1,
                y,
                2,
                1,
                alpha,
                op_l,
                op_r,
                l + 3,
                n + 1,
                max(m, k) + 1,
                max(n, l) + 2,
            )
            terms.append(term)
            if k == m:
                terms.append(replace(term, left=None))
            if l == n:
                terms.append(replace(term, right=None))
            if k == m and l == n:
                terms.append(replace(term, left=None, right=None))
        y += (n + 1) * m + 2
    tape = CBlockTape(pool, terms, dtype)
    with Pool(1) as single:
        serial = CBlockTape(single, terms, dtype)
        for _ in range(2):
            x, y, left, right = [values(rng, s, dtype) for s in tape.sizes[:4]]
            y.fill(0)
            expected = reference(terms, x, y, left, right)
            one = serial(x, y.copy(), left, right)
            assert tape.run(x, y, left, right) is y
            np.testing.assert_allclose(y, expected, atol=2e-11, rtol=1e-11)
            np.testing.assert_array_equal(y.view(np.uint64), one.view(np.uint64))
            tape(x, y, left, right, accumulate=True)
            np.testing.assert_allclose(y, 2 * expected, atol=4e-11, rtol=1e-11)


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_replay_from_packed_table(pool, dtype):
    rng = np.random.default_rng(13)
    rows = []
    y = 2
    for n in range(1, 19):
        for m in (1, 5, 19, 36):
            for j in range(24):
                i, h = divmod(j % 16, 4)
                rows.append(
                    [
                        m,
                        n,
                        1 if j < 8 else j,
                        1 if j % 3 else j + 1,
                        j + 1,
                        y,
                        12 + j,
                        13 + j,
                        i,
                        h,
                    ]
                )
            y += m * n + 2
    rng.shuffle(rows)
    table = np.array(rows, np.int64)
    coeff = values(rng, len(rows), dtype)
    terms = [
        BlockTerm(*r[:8], a, "NTCK"[r[8]], "NTCK"[r[9]]) for r, a in zip(rows, coeff)
    ]
    tape = CBlockTape.from_array(pool, table, coeff)
    x, y, left, right = [values(rng, s, dtype) for s in tape.sizes[:4]]
    expected = reference(terms, x, y, left, right)
    with Pool(1) as single:
        serial = CBlockTape.from_array(single, table, coeff)
        baseline = serial(x, y.copy(), left, right, accumulate=True)
        # Compiled tapes must own their descriptors.
        table.fill(-1)
        coeff.fill(np.nan)
        tape(x, y, left, right, accumulate=True)
        np.testing.assert_allclose(y, expected, rtol=2e-12, atol=2e-12)
        np.testing.assert_array_equal(y.view(np.uint64), baseline.view(np.uint64))
    out = CBlockTape(pool, terms, dtype)(x, np.zeros_like(y), left, right)
    np.testing.assert_array_equal(out, tape(x, np.zeros_like(y), left, right))


def test_invalid_tape(pool):
    term = BlockTerm(3, 4, 2, 2, 0, 0, 0, 0)
    for bad in [
        {"m": -1},
        {"k": 2**31},
        {"y": 2**59},
        {"x": -1},
        {"ldx": 1},
        {"op_l": "?"},
        {"alpha": np.nan},
        {"alpha": 1j},
        {"left": None},
        {"right": None},
        {"ldr": 3},
        {"ldy": 3},
    ]:
        with pytest.raises(ValueError):
            CBlockTape(pool, [replace(term, **bad)])
    for other in [replace(term, y=11), replace(term, n=5)]:
        with pytest.raises(ValueError):
            CBlockTape(pool, [term, other])
    with pytest.raises(ValueError):
        CBlockTape(pool, [])
    for j, val in [
        (0, -1),
        (2, 2**31),
        (4, -1),
        (5, 2**59),
        (6, 2**62),
        (9, 4),
        (5, 1),
    ]:
        table = np.array([[3, 4, 2, 2, 0, 0, 0, 0, 0, 1]] * 2, np.int64)
        table[1, j] = val
        with pytest.raises(ValueError):
            CBlockTape.from_array(pool, table, np.ones(2))
    a = np.ones(12)
    t = CBlockTape(pool, [term])
    for y in [a, a[:-1], a.astype("f"), a.reshape(3, 4), a[::-1]]:
        with pytest.raises(ValueError):
            t(a, y, a, a)
    with pytest.raises(ValueError):
        t(a, np.empty_like(a))
    a.flags.writeable = False
    with pytest.raises(ValueError):
        t(a.copy(), a, a, a)
    one = CBlockTape(pool, [BlockTerm(3, 4, 3, 4, 0, 0, None, None)])
    out = np.full_like(a, np.nan)
    np.testing.assert_array_equal(one(a, out), a)
    pool.close()
    with pytest.raises(RuntimeError):
        one(a, out)


@pytest.mark.parametrize("driver", ["gesvd", "gesdd", "syev", "zgesdd", "zheev"])
def test_decomposition(pool, driver):
    rng = np.random.default_rng(64)
    shapes = [(1, 1), (2, 7), (9, 3), (20, 20), (21, 37), (37, 21), (32, 32)]
    if driver in ("syev", "zheev"):
        shapes = [(n, n) for m, n in shapes]
    q = CBlockLapack(pool, shapes, driver)
    dt = np.complex128 if driver.startswith("z") else np.float64
    a = values(rng, q.sizes[0], dt)
    a.flags.writeable = False
    arrays = [
        np.empty(
            n, np.float64 if i == (0 if driver in ("syev", "zheev") else 1) else dt
        )
        for i, n in enumerate(q.sizes[1:])
    ]
    with Pool(1) as single:
        one = CBlockLapack(single, shapes, driver)(a)
    outputs = q(a, *arrays)
    for expected, arr, result in zip(one, arrays, outputs):
        assert result is arr
        np.testing.assert_array_equal(result.view(np.uint64), expected.view(np.uint64))
    a0 = u0 = s0 = v0 = 0
    for m, n in shapes:
        r = min(m, n)
        b = a[a0 : a0 + m * n].reshape(m, n)
        if driver in ("syev", "zheev"):
            s, u = outputs
            v = u[u0 : u0 + m * r].reshape(m, r).T.conj()
            b = np.triu(b) + np.triu(b, 1).T.conj()
            np.fill_diagonal(b, b.diagonal().real)
            np.testing.assert_allclose(
                s[s0 : s0 + r], np.linalg.eigvalsh(b), atol=1e-12
            )
        else:
            u, s, vt = outputs
            v = vt[v0 : v0 + r * n].reshape(r, n)
            np.testing.assert_allclose(
                s[s0 : s0 + r], np.linalg.svd(b, compute_uv=False), atol=1e-12
            )
        left = u[u0 : u0 + m * r].reshape(m, r)
        np.testing.assert_allclose(left.T.conj() @ left, np.eye(r), atol=1e-12)
        np.testing.assert_allclose(v @ v.T.conj(), np.eye(r), atol=1e-12)
        np.testing.assert_allclose((left * s[s0 : s0 + r]) @ v, b, atol=1e-12)
        a0 += m * n
        u0 += m * r
        s0 += r
        v0 += r * n
    bad = a.copy()
    bad[0] = np.nan
    with pytest.raises(np.linalg.LinAlgError, match="block 0"):
        q(bad)
    q(a)
    with pytest.raises(ValueError):
        q(a[:-1])
    with pytest.raises(ValueError):
        q(a, a, *arrays[1:])
    with pytest.raises(ValueError):
        CBlockLapack(pool, [(2, 3)], "syev")
    with pytest.raises(OverflowError):
        CBlockLapack(pool, [(2**24, 2**24)], driver)


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_protected_denominator(pool, dtype):
    rng = np.random.default_rng(16)
    d = np.linspace(-2, 2, 501).astype(dtype)
    d[:6] = [0, -1e-15, 1e-15, 1e-15, 1e-12, -1e-12]
    if dtype == np.complex128:
        d[3] = -1e-15 + 1e-15j
    x = values(rng, len(d), dtype)
    floor = 1e-12
    denom = -d.copy()
    denom[abs(denom) <= floor] = 1
    want = x / denom
    want /= np.linalg.norm(want)
    basis = values(rng, (3, len(x)), dtype)
    basis /= np.linalg.norm(basis, axis=1)[:, None]
    trial = want.copy()
    for row in basis:
        trial -= row * np.vdot(row, trial)
    norm = np.linalg.norm(trial)
    trial /= norm

    def run(p):
        v = CVectors(p, d, [x], 1, vector_steps=[(0, 8)], jacobi_cutoff=floor)
        assert v.prepare(3, 1 << 24)
        v.basis[:] = basis
        a, b = x.copy(), x.copy()
        v.precondition(a, 0)
        total = v.precondition_mgs_normalize(b, 0, 3, 1e-14)
        np.testing.assert_allclose(a, want, atol=2e-15)
        np.testing.assert_allclose(b, trial, atol=2e-15)
        assert np.isclose(total, norm)
        v.diagonal[0] = np.nan
        with pytest.raises(ValueError):
            v.precondition(x.copy(), 0)
        v.diagonal[0] = 0
        return a, b

    with Pool(1) as single:
        for u, v in zip(run(pool), run(single)):
            np.testing.assert_array_equal(u.view(np.uint64), v.view(np.uint64))
    for eps in [0, -1, np.nan, np.inf, True]:
        with pytest.raises(ValueError):
            CVectors(pool, d, [x], 1, jacobi_cutoff=eps)


def test_threaded_rebinding(pool):
    t = CBlockTape(pool, [BlockTerm(2, 3, 2, 3, 0, 6 * i, 0, 0) for i in range(4)])

    def apply(i):
        x = np.arange(i, i + 6, dtype=float)
        return t(x, np.zeros(24), np.eye(2).ravel(), np.eye(3).ravel())

    with ThreadPoolExecutor(3) as threads:
        for i, v in enumerate(threads.map(apply, range(30))):
            np.testing.assert_array_equal(v, np.tile(np.arange(i, i + 6), 4))


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize("count", [0, 1])
def test_empty_blocks(pool, dtype, count):
    a = np.arange(1, 5, dtype=dtype)
    table = np.array([[2, 2, 2, 2, 0, 2, 0, 0, 0, 0]], np.int64)[:count]
    terms = [BlockTerm(*row[:8]) for row in table]
    for tape in (
        CBlockTape(pool, terms, dtype, y_size=9),
        CBlockTape.from_array(pool, table, np.ones(count, dtype), y_size=9),
    ):
        y = np.full(11, 9, dtype=dtype)
        expected = np.zeros_like(y)
        expected[9:] = 9
        if count:
            m = a.reshape(2, 2)
            expected[2:6] = (m @ m @ m).ravel()
        tape(a, y, a, a)
        np.testing.assert_array_equal(y, expected)
        tape(a, y, a, a, accumulate=True)
        np.testing.assert_array_equal(y[:9], 2 * expected[:9])
        np.testing.assert_array_equal(y[9:], 9)
    with pytest.raises(ValueError):
        CBlockTape(pool, terms, dtype, y_size=0)
