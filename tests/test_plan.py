"""Pooled instruction accuracy and safety."""

import os

import numpy as np
import pytest
from scipy.linalg import expm

from renocore import KrylovConvergenceError, Pool


@pytest.fixture
def pool():
    with Pool(min(2, len(os.sched_getaffinity(0)))) as p:
        yield p


def random(shape, rng):
    return (rng.normal(size=shape) + 1j * rng.normal(size=shape)) / 4


@pytest.mark.parametrize("dt", [-0.17, -0.17j])
def test_complex_spectator_action(pool, dt):
    """Transposition preserves the spectrum but can change the action."""
    h = np.array([[1, -1j], [1j, 3]])
    x = random((1, 2, 3, 1), np.random.default_rng(56))
    edge = np.ones((1, 1, 1))
    plan = pool.plan([edge, h.reshape(1, 2, 2, 1), edge, x.shape],
                     ["abc", "bdef", "lfk", "cegk"], "adgl",
                     [(0, 3), (0, 2), (0, 1)], variable=3)
    assert plan._chain is not None
    v = x.reshape(2, 3)
    assert np.linalg.norm((h - h.T) @ v) > 0.1
    np.testing.assert_allclose(plan(x).reshape(2, 3), h @ v, atol=1e-13, rtol=0)
    y, _ = plan.expmv(x, dt)
    np.testing.assert_allclose(y.reshape(2, 3), expm(dt*h) @ v, atol=1e-13, rtol=0)


@pytest.mark.parametrize("sites", [1, 2])
@pytest.mark.parametrize("time", [-0.025, -0.025j])
@pytest.mark.parametrize("closure", [0, 1, 2])
def test_rank_deficient_ancilla_closure(pool, sites, time, closure):
    """Diagonal purification can leave redundant edge rows."""
    left = np.eye(3)[:, None, :]
    right = np.ones((1, 1, 1))
    first = np.diag([1., -1.]).reshape(1, 2, 2, 1)
    const = [left, first]
    if sites == 2:
        const.append(np.eye(2).reshape(1, 2, 2, 1))
    const.append(right)
    x = np.zeros((3,) + (2, 2) * sites + (1,), dtype=np.result_type(time))
    for i in range(closure):
        x[(i, i, i) + (0, 0) * (sites-1) + (0,)] = 1j if time.imag else 1.
    assert np.linalg.matrix_rank(x.reshape(3, -1)) == closure
    eq = ("abc,bdef,lfk,cegk->adgl" if sites == 1
          else "abc,bdef,fghj,ljk,cemhnk->admgnl")
    lhs, output = eq.split("->")
    n = len(const)
    plan = pool.plan(const + [x.shape], lhs.split(","), output,
                     [(0, j) for j in range(n, 0, -1)], variable=n)
    matrix = np.stack([np.einsum(eq, *const, e.reshape(x.shape)).ravel()
                       for e in np.eye(x.size)], axis=1)
    dim = max(1, closure)
    result, m = plan.expmv(x, time, max_dim=dim)
    assert m == dim
    assert result.dtype == x.dtype
    expected = expm(time * matrix) @ x.ravel()
    np.testing.assert_allclose(result.ravel(), expected, rtol=0, atol=1e-14)


def test_gemm(pool):
    rng = np.random.default_rng(42)
    a = random((29, 7), rng)[::2]
    b = random((5, 7), rng).real.T
    for x in (a.real, a):
        np.testing.assert_allclose(pool.gemm(x, b), x @ b, atol=1e-14)
    with pytest.raises(ValueError):
        pool.gemm(a, b.T)
    with pytest.raises(TypeError):
        pool.gemm(a.real.astype(np.float32), b)


def test_zero_site(pool):
    rng = np.random.default_rng(123)
    left = random((39, 3, 15), rng)
    right = random((12, 3, 18), rng)
    center = random((15, 18), rng)
    for a, b, c in [(left, center, right), (left.real, center.real, right.real)]:
        actual = pool.bond(a, b, c)
        ref = np.einsum("abc,ck,lbk->al", a, b, c)
        np.testing.assert_allclose(actual, ref, atol=2e-13)
        back = pool.bond(a.conj().T, actual, c.conj().T)
        np.testing.assert_allclose(np.vdot(actual, actual), np.vdot(b, back))


@pytest.mark.parametrize("sites", [0, 1, 2])
@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("real", [False, True])
def test_chain_exponential(pool, sites, batched, real):
    rng = np.random.default_rng(33)

    def hermitian(shape, i, j):
        a = random(shape, rng)
        return a + a.swapaxes(i, j).conj()

    left = hermitian((3, 2, 3), 0, 2)
    first = hermitian((2, 2, 2, 3), 1, 2)
    second = hermitian((3, 2, 2, 4), 1, 2)
    right = hermitian((2, sites + 2, 2), 0, 2)
    equation = [
        "abc,lbk,ck->al",
        "abc,bdef,lfk,cek->adl",
        "abc,bdef,fghj,ljk,cehk->adgl",
    ][sites]
    lhs, output = equation.split("->")
    const = [left, *[first, second][:sites], right]
    shape = (3,) + (2,) * (sites + 1)
    if batched:
        vector = ["cmk", "cegk", "cemhnk"][sites]
        output = ["aml", "adgl", "admgnl"][sites]
        lhs = lhs.rsplit(",", 1)[0] + "," + vector
        equation = lhs + "->" + output
        shape = (3,) + (2,) * (len(vector) - 1)
    x = random(shape, rng)
    if real:
        const = [a.real for a in const]
        x = x.real
    n = len(const)
    plan = pool.plan(
        const + [shape],
        lhs.split(","),
        output,
        [(0, i) for i in range(n, 0, -1)],
        variable=n,
    )

    def exact(t):
        return np.einsum(equation, *const, t, optimize=True)

    np.testing.assert_allclose(plan(x), exact(x), atol=2e-13)
    code = plan._compile(x.dtype)
    assert code.chain.batch == (2 ** max(1, sites) if batched else 1)
    assert bool(code.in_pack.rank) == batched
    zero, _ = plan.expmv(np.zeros_like(x), -0.1)
    np.testing.assert_array_equal(zero, 0)
    assert zero.dtype == x.dtype
    if real:
        assert pool._basis.nbytes <= 33 * x.nbytes + 15
    h = np.stack([exact(v.reshape(shape)).ravel() for v in np.eye(x.size)], axis=1)
    np.testing.assert_allclose(h, h.T.conj(), atol=1e-14)
    for time in [-0.07j, 0.07j, -0.015]:
        y, m = plan.expmv(x, time)
        assert 1 <= m <= 32
        np.testing.assert_allclose(
            y.ravel(), expm(time * h) @ x.ravel(), atol=1e-13, rtol=1e-13
        )


@pytest.mark.parametrize("branches", [2, 3, 5])
def test_tree(pool, branches):
    # Combine axis permutations with negative strides.
    rng = np.random.default_rng(101)
    labels = [[i, i + branches] for i in range(branches)] + [list(range(branches))]
    shape = (2,) * branches
    constants = [random((2, 2), rng).real for _ in range(branches)]
    constants = [x + x.T for x in constants]
    path = [(0, j) for j in range(branches, 0, -1)]
    output = list(range(branches, 2 * branches))
    x = random(shape, rng)[::-1]
    matrix = constants[0]
    for a in constants[1:]:
        matrix = np.kron(matrix, a)
    plan = pool.plan(constants + [shape], labels, output, path, variable=branches)
    for t in [x.real, x, 2 * x]:
        np.testing.assert_allclose(plan(t).ravel(), matrix @ t.ravel(), atol=1e-14)
    y, _ = plan.expmv(x, -0.07j)
    ref = expm(-0.07j * matrix) @ x.ravel()
    np.testing.assert_allclose(y.ravel(), ref, atol=1e-13)
    scratch = pool._basis
    plan.expmv(x, 0.01j)
    assert pool._basis is scratch
    env = pool.plan(constants + [x], labels, output[::-1], path)
    np.testing.assert_allclose(env().T.ravel(), matrix @ x.ravel(), atol=1e-14)


def test_fold_and_swap(pool):
    rng = np.random.default_rng(35)
    a, b, x = [rng.normal(size=(7, 7)) for _ in range(3)]
    plan = pool.plan([a, b, x], ["ab", "bc", "cd"], "ad", [(0, 1), (0, 1)], variable=2)
    assert pool.calls["gemm"] == 1
    for t in (x, 3 * x):
        np.testing.assert_allclose(plan(t), a @ b @ t, atol=1e-13)
    assert pool.calls["gemm"] == 1
    scalar = pool.plan([a, b], ["ab", "ba"], "", [(0, 1)])()
    assert scalar.shape == ()
    np.testing.assert_allclose(scalar, np.trace(a @ b))


@pytest.mark.parametrize("dt", [-0.1, -0.1j])
@pytest.mark.parametrize("matrix,vector,steps", [
    ([[1.2]], [1.], 1),
    ([[1e4, 1.], [1., 1e4 + 2]], [1., 0.], 2),
    ([[1., .2, 0.], [.2, -.5, .3], [0., .3, .8]], [1., 0., 0.], 3),
    (400. * np.eye(3), [1., 1., 1.], 1),
])
def test_small_krylov_space(pool, dt, matrix, vector, steps):
    h = np.array(matrix, dtype=np.result_type(dt))
    x = np.array(vector, dtype=h.dtype)
    plan = pool.plan([h, x.shape], ["ij", "j"], "i", [(0, 1)], variable=1)
    if not dt.imag and h[0, 0] == 1e4:
        dt = -0.001  # Avoid exponential underflow.
    y, m = plan.expmv(x, dt)
    assert m == steps
    np.testing.assert_allclose(y, expm(dt * h) @ x, rtol=2e-12, atol=0)


def test_boundaries(pool):
    a = np.diag(np.arange(4.0))
    x = np.ones(4)
    for axes in (["ii", "i"], ["ij", "i"]):
        with pytest.raises(ValueError):
            pool.plan([a, x], axes, "i", [(0, 1)])
    with pytest.raises(ValueError):
        pool.plan([a, x], ["ij", "j"], "i", [(1, 1)])
    with pytest.raises(ValueError):
        pool.plan([a, x[:2]], ["ij", "j"], "i", [(0, 1)])
    plan = pool.plan([a, x], ["ij", "j"], "i", [(0, 1)], variable=1)
    y, m = plan.expmv(x * 0, -0.1j)
    assert m == 1 and not y.any()
    assert plan.expmv(x, 0.1)[0].dtype == np.float64
    with pytest.raises(ValueError):
        plan.expmv(x, np.inf)
    with pytest.raises(ValueError):
        plan.expmv(x, -0.1j, max_dim=65)
    with pytest.raises(KrylovConvergenceError):
        plan.expmv(x, -0.1j, max_dim=1)
    with pytest.raises(RuntimeError, match="non-finite"):
        plan.expmv(x * np.nan, -0.1j)
    with pytest.raises(ValueError):
        plan(x[:-1])
    np.testing.assert_allclose(plan(x), a @ x)
    pool.close()
    with pytest.raises(RuntimeError, match="closed pool"):
        plan(x)


def test_plan_reproducible_edge_rows(pool):
    """BLAS row shapes must be independent of pool width."""
    rng = np.random.default_rng(781)
    a = random((113, 61), rng)
    b = random((61, 75), rng)
    with Pool(1) as single:
        for x, y in [(a.real, b.real), (a, b)]:
            np.testing.assert_array_equal(pool.gemm(x, y), single.gemm(x, y))


@pytest.mark.parametrize("workers", [257, 300])
def test_worker_capacity(workers):
    with pytest.raises(ValueError, match="workers"):
        Pool(workers)


@pytest.mark.parametrize("shift,scale", [
    (0., 1.), (400., 1.), (-400., 1.), (-4000., 1.), (4000., 1.),
    (0., 1e-200), (0., 1e200), (-7200., 1e-200), (7200., 1e200),
])
def test_shifted_exponential(pool, shift, scale):
    d = np.linspace(-2, 2, 48)
    x = np.full(d.shape, scale)
    plan = pool.plan([np.diag(d + shift), x], ["ij", "j"], "i", [(0, 1)], variable=1)
    y, m = plan.expmv(x, -0.1)
    ref = np.exp(np.log(scale) - 0.1 * (d + shift))
    np.testing.assert_allclose(y, ref, rtol=5e-13, atol=0)
    assert m > 4


def test_output_overflow(pool):
    x = np.ones(4)
    plan = pool.plan([-7200 * np.eye(4), x], ["ij", "j"], "i", [(0, 1)], variable=1)
    with pytest.raises(OverflowError, match="output scale"):
        plan.expmv(x, -0.1)


def test_complex_shift_and_scaled_input(pool):
    d = np.linspace(-2., 2., 48) - 400.
    x = np.linspace(1., 2., 48) * (1. + 2.j) * 1e-200
    plan = pool.plan([np.diag(d), x], ["ij", "j"], "i", [(0, 1)], variable=1)
    for dt in [-0.1 + 0.05j, 0.05j]:
        y, _ = plan.expmv(x, dt)
        np.testing.assert_allclose(y, np.exp(dt * d) * x, rtol=5e-13, atol=0)
