"""Native API and numerical checks."""

import os
from copy import copy
from types import SimpleNamespace

import numpy as np
import pytest

import renocore
from renocore import CVectors, Pool, _binding


@pytest.fixture
def pool():
    with Pool(2) as p:
        yield p


def test_abi(monkeypatch):
    assert renocore.is_available()
    _, info = renocore.probe()
    assert info["abi"] == "LP64"
    assert {"cblas_dgemm", "cblas_zgemm"} <= info["symbols"].keys()
    with pytest.raises(RuntimeError):
        _binding._check_lp64("OpenBLAS 0.3.27 USE64BITINT")
    monkeypatch.setattr(_binding, "threadpool_info", list)
    assert not renocore.is_available()
    with pytest.raises(RuntimeError):
        Pool(1)


def test_lifetime(pool):
    with pytest.raises(TypeError):
        copy(pool)
    for size in (0, 257, 1.5, True):
        with pytest.raises(ValueError):
            Pool(size)
    pool.park()
    pool.close()
    pool.close()
    with pytest.raises(RuntimeError):
        pool.park()
    with Pool(1) as other:
        assert other.calls is not pool.calls


def test_alias_and_dtype(pool):
    x = np.ones((2, 1, 1))
    q = x[0]
    pool.contract(x, q, q, q, 1, 1, 1, 1)
    second = pool._scratch[:8].view(np.float64).reshape(1, 1)
    with pytest.raises(ValueError, match="alias"):
        pool.contract(x, q, q, q, 1, 1, 1, 1, split=(second, 1, 1, 1, 1, 1))
    with pytest.raises(TypeError):
        pool.contract(x, q.astype(np.complex128), q, q, 1, 1, 1, 1)
    with pytest.raises(ValueError):
        pool.contract(x, q, q, q, 1, 1, 1, 1, batch=2**31)
    with pytest.raises(ValueError):
        pool.contract(x, q, q, q, 1, 1, 1, 1, plan=SimpleNamespace(lanes=0, tile=1))
    assert pool.calls["direct"] == 1


def test_split_batch(pool):
    rng = np.random.default_rng(42)
    for dtype in (np.float64, np.complex128):

        def sample(*shape, dtype=dtype):
            t = rng.normal(size=shape)
            return t if dtype == np.float64 else t + 1j * rng.normal(size=shape)

        x = sample(7, 2, 4)
        y = sample(3, 4, 2, 2, 5)
        m = sample(3, 4, 2, 2)
        second = sample(2, 3, 4, 2)
        r = sample(3, 5, 2)
        ref = np.einsum(
            "nab,tbijd,omai,hfmj,fdg->tnohg", x, y, m, second, r, optimize=True
        )
        result = pool.contract(
            x,
            y.reshape(3, 4, 20),
            m.reshape(12, 4),
            r.reshape(15, 2),
            4,
            5,
            6,
            3,
            plan=SimpleNamespace(lanes=2, tile=3),
            split=(second.reshape(6, 8), 2, 2, 3, 2, 4),
            batch=3,
        )
        np.testing.assert_allclose(
            result, ref.reshape(result.shape), rtol=1e-12, atol=1e-12
        )
        pool.park()


def test_readonly(pool):
    for dtype in (np.float64, np.complex128):
        u = np.arange(1, 34, dtype=dtype)
        u.flags.writeable = False
        v = CVectors(pool, u, [u], 1)
        assert v.prepare(2, 100000)
        v.store_project(0, u, u, np.zeros((2, 2), dtype))
        v.store(1, u, u)
        v.basis.flags.writeable = False
        v.products.flags.writeable = False
        v.rebuild_pair_residual(np.ones((2, 1), dtype), np.zeros(1))
        v.precondition(u.copy(), 0.0)
        with pytest.raises(ValueError):
            v.precondition(u, 0.0)
        with pytest.raises(ValueError):
            v.store(0, u, u)
        a = v.packed_scale(u, 2.0)
        b = v.packed_scale(u, 3.0)
        np.testing.assert_array_equal(a, 2 * u)
        np.testing.assert_array_equal(b, 3 * u)
        assert not np.shares_memory(a, b)
        assert v.packed_scale(a, 1, owned=True) is a
        assert not np.shares_memory(a, v.packed_scale(a, 1))
        v.partial.flags.writeable = False
        with pytest.raises(ValueError):
            v.projection(np.zeros((1, 1), dtype), 0, 1)


def test_mixed_dispatch(pool):
    for i in range(100):
        v = CVectors(pool, np.ones(13), [np.ones(13)], 1)
        v.lanes = 1 + i % 2
        assert v.prepare(1, 1e5)
        assert v.normalize(np.ones(13), 1e-14) == np.sqrt(13)
        if i % 3:
            pool.park()
        h = np.ones((2, 1, 1))
        q = h[0]
        np.testing.assert_array_equal(pool.contract(h, q, q, q, 1, 1, 1, 1, "test"), h)


def rejected(run):
    try:
        run()
    except ValueError:
        return
    raise AssertionError("invalid denominator, norm or tolerance was accepted")


def trial(pool, dtype):
    n = 33
    d = np.ones(n, dtype=dtype)
    x = np.ones_like(d)
    v = CVectors(pool, d, [x], 1)
    v.lanes = 2
    assert v.prepare(3, 1_000_000)
    v.basis.fill(0)
    for run in (
        lambda a, e: v.precondition(a, e),
        lambda a, e: v.precondition_mgs_normalize(a, e, 2, 1e-14),
    ):
        for idx in (0, n - 1):
            for bad in (-1e-4, np.inf, np.nan):
                v.diagonal[idx] = bad
                rejected(lambda run=run: run(x.copy(), 0.0))
                v.diagonal[idx] = 1.0
            if dtype == np.complex128:
                v.diagonal[idx] = complex(1.0, np.inf)
                rejected(lambda run=run: run(x.copy(), 0.0))
                v.diagonal[idx] = 1.0
            for bad in (np.nan, np.inf, 1e300):
                a = x.copy()
                a[idx] = bad
                rejected(lambda run=run, a=a: run(a, 0.0))
        rejected(lambda run=run: run(x.copy(), np.inf))
        rejected(lambda run=run: run(np.zeros_like(x), 0.0))
        rejected(lambda run=run: run(x * 1e-300, 0.0))
        a = x.copy()
        run(a, 0.0)
        np.testing.assert_allclose(a, x / np.sqrt(n), atol=1e-15)
    v.basis[0, 0] = 1.0
    a = np.zeros_like(x)
    a[0] = 1.0
    v.diagonal[0] = 1.0 - 1e-4
    assert v.precondition_mgs_normalize(a, 0.0, 1, 1e-14) == 0.0
    assert np.all(a == 0.0)
    v.basis[0, -1] = np.nan
    rejected(lambda: v.precondition_mgs_normalize(x.copy(), 0.0, 1, 1e-14))
    rejected(lambda: v.precondition_mgs_normalize(x.copy(), 0.0, 1, -1.0))
    rejected(lambda: v.normalize(np.full_like(x, np.inf), 1e-14))
    assert v.normalize(x.copy(), 1e-14) == np.sqrt(n)


def test_trial(pool):
    for dtype in (np.float64, np.complex128):
        trial(pool, dtype)


rng = np.random.default_rng(40)


def random(shape, dt):
    x = rng.standard_normal(shape)
    return x if dt == np.float64 else x + 1j * rng.standard_normal(shape)


def compare(pool, dt, n, k, r, lanes):
    d = np.linspace(2.0, 3.0, n).astype(dt)
    X = random((k, n), dt) / np.sqrt(n)
    Y = random((k, n), dt)
    V = random((k, r), dt)
    e = np.arange(r) * 0.03
    vec = CVectors(pool, d, [X[0]], r)
    vec.lanes = lanes
    assert not vec.prepare(k, 1)
    assert vec.prepare(k, 1e9)
    h = np.zeros((k, k), dt)
    for i in range(k):
        vec.store(i, X[i], Y[i])
        vec.projection(h, i, i + 1)
    x, a = (t.copy() for t in vec.rebuild_pair(V))
    norms = [vec.make_residual(i, e[i])[1] for i in range(r)]
    residuals = vec.res.copy()
    h2 = np.zeros_like(h)
    vec.basis.fill(np.nan)
    vec.products.fill(np.nan)
    for i in range(k):
        vec.store_project(i, X[i], Y[i], h2)
    np.testing.assert_array_equal(h, h2)
    np.testing.assert_allclose(np.tril(h, -1), np.tril(X.conj() @ Y.T, -1), atol=1e-11)
    xx, aa, res, nn = vec.rebuild_pair_residual(V, e)
    for t, u in zip((xx, aa, res, nn), (x, a, residuals, norms)):
        np.testing.assert_array_equal(t, u)
    np.testing.assert_allclose(res, V.T @ Y - e[:, None] * (V.T @ X), atol=1e-11)
    np.testing.assert_allclose(nn, np.linalg.norm(res, axis=1), atol=1e-11)
    for tol in (1e-14, 1e8):
        for initial in res:
            old, new = initial.copy(), initial.copy()
            vec.precondition(old, e[0])
            vec.orthogonalize(k, [old])
            norm = vec.normalize(old, tol)
            norm2 = vec.precondition_mgs_normalize(new, e[0], k, tol)
            assert norm == norm2
            np.testing.assert_array_equal(old, new)
            ref = initial / (d - e[0] + 1e-4)
            ref /= np.linalg.norm(ref)
            for row in X:
                ref -= np.vdot(row, ref) * row
            if np.linalg.norm(ref) ** 2 > tol:
                ref /= np.linalg.norm(ref)
            np.testing.assert_allclose(ref, new, atol=1e-11)
    pool.park()


def test_fused_vectors(pool):
    for dtype in (np.float64, np.complex128):
        for lanes in (2, 1, 2):
            for n, k, r in [(9, 1, 1), (37, 7, 3), (65539, 5, 2)]:
                compare(pool, dtype, n, k, r, lanes)


@pytest.mark.parametrize("spin_ns", [0, 75_000, 5_000_000])
def test_pinning_and_probe(spin_ns):
    affinity = os.sched_getaffinity(0)
    cpus = sorted(affinity, reverse=True)[:2]
    before = set(os.listdir("/proc/self/task"))
    with Pool(2, cpus=cpus, spin_ns=spin_ns) as p:
        assert os.sched_getaffinity(0) == affinity
        assert p.spin_ns == spin_ns and p.cpus == tuple(cpus)
        for _ in range(3):
            p.park()
            timings = p.probe(10)
            assert timings["dispatch_us"] > 0
            assert timings["barrier_us"] > 0
            assert not p.calls
            vec = CVectors(p, np.ones(16), [], 1, vector_steps=[(0, 2)])
            assert vec.prepare(1, 1_000)
            assert vec.normalize(np.ones(16), 0.0) == 4.0
        new_threads = set(os.listdir("/proc/self/task")) - before
        pinned = [os.sched_getaffinity(int(t)) for t in new_threads]
        assert all({cpu} in pinned for cpu in cpus)
        for repeats in [0, False, 1_000_001]:
            with pytest.raises(ValueError, match="repeats"):
                p.probe(repeats)
    with pytest.raises(RuntimeError):
        p.probe()
    with Pool(1) as p:
        assert p.probe(10)["barrier_us"] == 0


def test_pool_parameters():
    affinity = os.sched_getaffinity(0)
    a, b = sorted(affinity)[:2]
    for invalid in ([a], [a, a], [a, -1], [a, 2**64], [a, True], [a, b, a]):
        with pytest.raises(ValueError, match="cpus"):
            Pool(2, cpus=invalid)
    for spin in (-1, True, 1.5, 5_000_001):
        with pytest.raises(ValueError, match="spin_ns"):
            Pool(1, spin_ns=spin)
    try:
        os.sched_setaffinity(0, {a})
        with pytest.raises(ValueError, match="cpus"):
            Pool(1, cpus=[b])
    finally:
        os.sched_setaffinity(0, affinity)


def test_vector_parameters(pool):
    d = np.ones(512)
    assert CVectors(pool, d, [], 1).lanes == 1
    assert CVectors(pool, d.astype(complex), [], 1).lanes == 2
    steps = [(0, 1), (4096, 100)]
    assert CVectors(pool, d, [], 1, vector_steps=steps).lanes == 2
    assert CVectors(pool, d, [], 1, vector_steps=steps, max_workers=1).lanes == 1
    assert CVectors(pool, d[:1], [], 1, vector_steps=[(0, 2)]).lanes == 1
    for bad in [[(-1, 1)], [(0, 0)], [(5, 1), (5, 2)], [(7, 1), (6, 2)]]:
        with pytest.raises(ValueError, match="vector_steps"):
            CVectors(pool, d, [], 1, vector_steps=bad)
    with pytest.raises(ValueError, match="max_workers"):
        CVectors(pool, d, [], 1, max_workers=0)
