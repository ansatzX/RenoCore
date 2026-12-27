"""Numerical stability, input validation and resource lifetimes."""

import gc
import os
import signal
import traceback
import weakref

import numpy as np
import pytest
from scipy.linalg import expm

import renocore as rc
from renocore import _binding, _vjp


@pytest.fixture
def pool():
    with rc.Pool(2) as p:
        yield p


@pytest.mark.parametrize("complex_type", [False, True])
def test_lanczos_full_dimension(pool, complex_type):
    rng = np.random.default_rng(7)
    n = 48
    a = rng.normal(size=(n, n))
    x = rng.normal(size=n)
    if complex_type:
        a = a + 1j * rng.normal(size=a.shape)
        x = x + 1j * rng.normal(size=x.shape)
    h = a + a.conj().T
    h /= np.ptp(np.linalg.eigvalsh(h))
    dt = -300j if complex_type else -300.
    plan = pool.plan([h, x], ["ij", "j"], "i", [(0, 1)], variable=1)
    with pytest.raises(rc.KrylovConvergenceError):
        plan.expmv(x, dt, tol=1e-12, max_dim=20)
    result, dim = plan.expmv(x, dt, tol=1e-12, max_dim=64)
    ref = expm(dt * h) @ x
    assert dim <= n
    assert np.linalg.norm(result - ref) < 1e-11 * np.linalg.norm(ref)


def _threads():
    return set(map(int, os.listdir("/proc/self/task")))


def test_pool_placement_and_gc(monkeypatch):
    allowed = os.sched_getaffinity(0)
    before = _threads()
    p = rc.Pool(1, pin=True)
    p.probe(1)
    first = _threads() - before
    assert len(first) == 1
    with rc.Pool(1, pin=True) as other:
        other.probe(1)
        second = _threads() - before - first
        assert len(second) == 1
        assert os.sched_getaffinity(next(iter(first))).isdisjoint(
            os.sched_getaffinity(next(iter(second)))
        )
    ref = weakref.ref(p)
    del p
    gc.collect()
    assert ref() is None and not first & _threads()
    monkeypatch.setenv("RENOCORE_PIN", "0")
    with rc.Pool(1) as p:
        p.probe(1)
        assert not p.pin
        assert allowed in [os.sched_getaffinity(t) for t in _threads() - before]
    with pytest.raises(ValueError, match="pin"):
        rc.Pool(1, cpus=[min(allowed)], pin=False)
    with pytest.raises(ValueError, match="pin"):
        rc.Pool(1, pin=0)
    try:
        os.sched_setaffinity(0, {min(allowed)})
        with rc.Pool(2, pin=False) as p:
            p.probe(1)
    finally:
        os.sched_setaffinity(0, allowed)


def test_blas_hint(monkeypatch):
    entry = dict(rc.probe()[1]["blas"][0], num_threads=2)
    monkeypatch.setattr(_binding, "threadpool_info", lambda: [entry])
    with pytest.raises(RuntimeError, match="OPENBLAS_NUM_THREADS=1.*threadpool_limits"):
        rc.probe()


def test_fork_native_and_default():
    parent = rc.get_default_pool()
    x = np.eye(100)
    eq = "ij,jk->ik"
    plan = rc.compile_contract(eq, (x.shape, x.shape))
    lib = _binding._lib
    # Children cannot rely on inherited locks or workers.
    with _binding._default_lock, _vjp._cache_lock:
        pid = os.fork()
        if not pid:
            signal.alarm(10)
            try:
                assert rc.compile_contract.cache_info().currsize == 0
                assert lib.rc_pool_token(parent.handle, 0) == 0
                lib.park_pool(parent.handle)
                lib.release_pool(parent.handle)
                data = (_binding.P * 2)(x.ctypes.data, x.ctypes.data)
                out = np.empty_like(x)
                status = lib.rc_execute_forward(plan.plan_id, 2, data, None, 0, out.ctypes.data)
                assert status == -7
                with pytest.raises(RuntimeError, match="pool cannot cross fork"):
                    _vjp._raise(status)
                assert rc.get_default_pool().pid == os.getpid()
                with rc.configure_default_pool(2) as new:
                    assert new.pid == os.getpid()
                    child = rc.compile_contract(eq, (x.shape, x.shape))
                    assert child.plan_id != plan.plan_id
                    np.testing.assert_array_equal(child(x, x), x)
            except BaseException:
                traceback.print_exc()
                os._exit(1)
            os._exit(0)
    assert os.waitpid(pid, 0)[1] == 0
    np.testing.assert_array_equal(plan(x, x), x)


def test_einsum_invalid_inputs():
    with pytest.raises(ValueError, match="operand"):
        rc.contract("ij,jk->ik")
    with pytest.raises(ValueError, match="ellipsis"):
        rc.contract("...i->i", np.eye(2))


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_vectors_alias_and_scale(pool, dtype):
    x = np.arange(10, dtype=dtype)
    v = rc.CVectors(pool, x, [], 1)
    assert v.prepare(1, 10000)
    for factor in (1j, np.complex128(2 - 3j)):
        np.testing.assert_array_equal(v.packed_scale(x, factor), x * factor)
    b, p = v.store(0, x, 2 * x)
    v.store(0, b, p)
    h = np.empty((1, 1), dtype)
    v.store_project(0, b, p, h)
    np.testing.assert_array_equal(b, x)
    np.testing.assert_array_equal(p, 2 * x)
    assert h[0, 0] == np.vdot(x, 2 * x)
    if dtype == np.float64:
        with pytest.raises(TypeError):
            v.store(0, x, x * 1j)
        with pytest.raises(TypeError):
            v.store_project(0, x * 1j, x, h)
        with pytest.raises(TypeError):
            v.rebuild_pair(1j * h)
        with pytest.raises(TypeError):
            v.rebuild_pair_residual(1j * h, [0.])


@pytest.mark.parametrize("driver", ["dsyev", "zheev"])
def test_eigen_upper_triangle(pool, driver):
    op = rc.CBlockLapack(pool, [(1, 1), (2, 2)], driver)
    a = np.array([1., 2., 1., np.nan, 2.])
    if driver == "zheev":
        a = a.astype(complex)
        a.imag[1] = np.nan
        a[2] = 1j
    w, _ = op(a)
    np.testing.assert_allclose(w, [1., 1., 3.])
    a[2] = np.inf
    with pytest.raises(np.linalg.LinAlgError, match="block 1 failed, non-finite input"):
        op(a)


def test_lapack_extent(pool):
    assert rc.CBlockLapack(pool, [(8_400_000, 2)]).sizes[0] == 16_800_000
    with pytest.raises(OverflowError):
        rc.CBlockLapack(pool, [(2**24, 2**24)])


def test_jax_precision_and_async_close():
    jax = pytest.importorskip("jax")
    from renocore.jax import contract

    old = jax.config.jax_enable_x64
    x = np.eye(400)
    try:
        jax.config.update("jax_enable_x64", False)
        with pytest.raises(TypeError, match="jax_enable_x64"):
            contract("ij->ji", x)
        jax.config.update("jax_enable_x64", True)
        with jax.default_device(jax.devices("cpu")[0]), rc.Pool(2) as p:
            fn = jax.jit(lambda a: contract("ij,jk->ik", a, a, pool=p))
            fn(x).block_until_ready()
            y = fn(2 * x)
        np.testing.assert_array_equal(y, 4 * x)
    finally:
        jax.config.update("jax_enable_x64", old)


def test_torch_double_backward():
    torch = pytest.importorskip("torch", minversion="2.4")
    from renocore.torch import contract

    a, b = [torch.ones(3, dtype=torch.float64, requires_grad=True) for _ in range(2)]
    y = contract("i,i->", a, b)
    (g,) = torch.autograd.grad(y.square(), a, create_graph=True)
    with pytest.raises(NotImplementedError, match="first-order autograd only"):
        torch.autograd.grad(g.sum(), b)


def test_torch_plan_lifetime():
    torch = pytest.importorskip("torch", minversion="2.4")
    from renocore.torch import contract

    a = torch.ones(3, dtype=torch.float64, requires_grad=True)
    f = torch.compile(lambda x: contract("i,i->", x, x), backend="aot_eager", fullgraph=True)
    assert f(a).item() == 3
    # Isolate the eager plan from references held by torch.compile.
    y = contract("i->", a)
    ref = weakref.ref(rc.compile_contract("i->", ((3,),)))
    rc.compile_contract.cache_clear()
    gc.collect()
    assert ref() is not None
    y.backward(retain_graph=True)
    torch.testing.assert_close(a.grad, torch.ones_like(a))
    rc.compile_contract.cache_clear()
    gc.collect()
    assert ref() is not None
    y.backward()
    torch.testing.assert_close(a.grad, 2 * torch.ones_like(a))
    del y
    gc.collect()
    assert ref() is None
    for n in range(1, 4100):
        rc.compile_contract("i->i", ((n,),))
    y = f(a)
    assert y.item() == 3
    torch.testing.assert_close(torch.autograd.grad(y, a)[0], 2 * a)
