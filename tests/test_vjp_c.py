"""Native adjoint accuracy, ABI and lifetime checks."""

import ctypes as ct
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from renocore import Pool, compile_contract, contract, last_trace
from renocore._binding import _lib


@pytest.fixture(scope="module")
def team():
    with Pool(2) as pool:
        yield pool


def _sample(rng, shape, dtype):
    value = rng.normal(size=shape)
    if dtype == np.complex128:
        value = value + 1j * rng.normal(size=shape)
    return np.asarray(value / 4, dtype=dtype)


def _eval(eq, xs, flags):
    return np.einsum(eq, *(x.conj() if c else x for x, c in zip(xs, flags)))


def _pair(a, b, sigma):
    return np.sum((a.conj() if sigma else a) * b).real


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize(
    "eq",
    [
        "->",
        "ii->",
        "iii->i",
        "iaibab->b",
        "ijk->kji",
        "abc->b",
        "ii,j->ij",
        "a,b->ba",
        "ab,ab->b",
        "ab,ba->",
        "i,j->",
        "aib,bc->ac",
        "ab,bc,cd->da",
        "ijj,jk,kl->li",
        "ijjk,kkl,jl->",
        "abc,ck,lbk->al",
        "ab,bcd,cef,dfg,ga->eg",
        "ia,ib,ic,id->abcd",
        "nab,bijd,oai,fdg->nodg",
        "abc,bdef,lfk,cek->adl",
        "abc,bdef,fghj,ljk,cehk->adgl",
    ],
)
def test_adjoint(team, eq, dtype):
    rng = np.random.default_rng(134)
    axes = eq.split("->")[0].split(",")
    shapes = [tuple(2 + ord(c) % 2 for c in t) for t in axes]
    xs = [_sample(rng, shape[::-1], dtype).T for shape in shapes]
    flags = tuple(i % 2 == 0 for i in range(len(xs)))
    plan = compile_contract(eq, shapes, dtype, conj=flags, pool=team)
    expected = _eval(eq, xs, flags)
    np.testing.assert_allclose(plan(*xs), expected, atol=1e-14, rtol=1e-14)
    dy = _sample(rng, expected.shape[::-1], dtype).T
    for sigma in (0, 1):
        grads = plan.backward(xs, dy, sigma=sigma)
        for i, g in enumerate(grads):
            dx = _sample(rng, g.shape, dtype)
            direction = _eval(eq, xs[:i] + [dx] + xs[i + 1 :], flags)
            exact = _pair(dy, direction, sigma)
            np.testing.assert_allclose(
                _pair(g, dx, sigma), exact, atol=1e-14, rtol=1e-14
            )

            def fd(h, i=i, dx=dx, sigma=sigma):
                def loss(t):
                    perturbed = xs[:i] + [xs[i] + t * dx] + xs[i + 1 :]
                    return _pair(dy, plan(*perturbed), sigma)

                return (loss(h) - loss(-h)) / (2 * h)

            assert abs((4 * fd(5e-5) - fd(1e-4)) / 3 - exact) < 1e-11
        mask = sum(1 << i for i in range(0, len(xs), 2))
        subset = plan.backward(xs, dy, active_mask=mask, sigma=sigma)
        for i, v in enumerate(subset):
            if mask >> i & 1:
                np.testing.assert_array_equal(v, grads[i])
            else:
                assert v is None


def test_views_broadcast_and_interleaving(team, monkeypatch):
    monkeypatch.setenv("RENOCORE_TRACE_PTRS", "1")
    rng = np.random.default_rng(863)
    a = _sample(rng, (3, 4, 2), np.complex128).transpose(2, 0, 1)
    b = _sample(rng, (1, 4, 5), np.complex128)
    a.flags.writeable = False
    y = contract(a, [Ellipsis, 1, 2], b, [Ellipsis, 2, 3], [Ellipsis, 1, 3], pool=team)
    np.testing.assert_allclose(y, a @ b)
    assert last_trace()[1] == (a.ctypes.data, b.ctypes.data, y.ctypes.data)
    plan = compile_contract(
        "...ij,...jk->...ik", [a.shape, b.shape], np.complex128, pool=team
    )
    dy = np.broadcast_to(np.complex128(1 + 1j), y.shape)
    da, db = plan.backward([a, b], dy)
    np.testing.assert_allclose(da, dy @ b.conj().transpose(0, 2, 1))
    np.testing.assert_allclose(
        db, (a.conj().transpose(0, 2, 1) @ dy).sum(0, keepdims=True)
    )
    assert last_trace(True)[1] == tuple(x.ctypes.data for x in (a, b, dy, da, db))
    np.testing.assert_allclose(plan(a[:, ::-1], b), y[:, ::-1])
    np.testing.assert_allclose(
        contract("ij,ji", a[0], a[0].T, pool=team), np.sum(a[0] ** 2)
    )


def test_tree_masks_and_tiling(team):
    rng = np.random.default_rng(614)
    a = _sample(rng, (2, 35, 19), np.complex128)
    b = _sample(rng, (2, 19, 515), np.complex128)
    y = _sample(rng, (2, 35, 515), np.complex128)
    p = compile_contract("bij,bjk->bik", [a.shape, b.shape], a.dtype, pool=team)
    np.testing.assert_allclose(p(a, b), a @ b, atol=1e-14)
    da, db = p.backward((a, b), y)
    np.testing.assert_allclose(da, y @ b.conj().transpose(0, 2, 1), atol=1e-14)
    np.testing.assert_allclose(db, a.conj().transpose(0, 2, 1) @ y, atol=1e-14)
    q = compile_contract(
        "i,j,k,l->lijk",
        [(2,)] * 4,
        constants=(0, 2),
        optimize=[(0, 1, 2, 3)],
        pool=team,
    )
    assert len(q.describe()["steps"]) == 3
    xs = [np.array([1.0, 2.0])] * 4
    np.testing.assert_allclose(q(*xs), np.einsum("i,j,k,l->lijk", *xs))
    dx = q.backward(xs, np.ones(q.out_shape))
    assert dx[0] is dx[2] is None
    for g in (dx[1], dx[3]):
        np.testing.assert_allclose(g, [27, 27])
    with pytest.raises(ValueError):
        q.backward(xs, np.ones(q.out_shape), active_mask=1)


def test_scalar_mask_high_bit(team):
    p = compile_contract("," * 63 + "->", [()] * 64, pool=team, optimize=False)
    assert p.describe()["active_mask"] == (1 << 64) - 1
    xs = [np.array(1.0)] * 64
    assert p(*xs) == 1.0
    grads = p.backward(xs, np.array(5.0), active_mask=1 << 63)
    assert grads[-1].item() == 5.0 and all(x is None for x in grads[:-1])


def test_lifetime_and_bad_arguments():
    with Pool(2) as pool:
        p = compile_contract("i->i", [(3,)], pool=pool)
        x = np.arange(3.0)
        ptrs = (ct.c_void_p * 1)(x.ctypes.data)
        assert _lib.rc_execute_forward(p.plan_id, 1, ptrs, None, 0, x.ctypes.data) == -1
        assert _lib.rc_execute_forward(p.plan_id, 2, ptrs, None, 0, x.ctypes.data) == -1
        assert _lib.rc_execute_forward(0, 1, ptrs, None, 0, x.ctypes.data) == -2
        with pytest.raises(ValueError):
            p(np.arange(2.0))
        for eq, shapes in [
            ("ij->i", [(0, 1)]),
            ("ii", [(1, 3)]),
            ("i->k", [(3,)]),
            ("ij,jk->ik", [(3, 4), (5, 6)]),
            ("i->ii", [(2,)]),
        ]:
            with pytest.raises(ValueError):
                compile_contract(eq, shapes, pool=pool)
    with Pool(2), pytest.raises(RuntimeError, match="closed pool"):
        p(x)
    p.close()
    with pytest.raises(RuntimeError, match="closed plan"):
        p(x)


def test_concurrent_dispatch_and_eviction(team):
    rng = np.random.default_rng(972)
    a, b, dy = (rng.normal(size=(32, 32)) for _ in range(3))
    p = compile_contract("ab,bc->ac", [a.shape, b.shape], pool=team)
    barrier = threading.Barrier(8)

    def work(slot):
        barrier.wait()
        for j in range(24):
            if slot == 0:
                temp = compile_contract("ij->ji", [(j + 1, 2)], pool=team)
                temp.close()
            elif slot == 1:
                np.testing.assert_allclose(team.gemm(a, b), a @ b, atol=1e-13)
            elif slot % 2:
                np.testing.assert_allclose(p(a, b), a @ b, atol=1e-13)
            else:
                da, db = p.backward([a, b], dy)
                np.testing.assert_allclose(da, dy @ b.T, atol=1e-13)
                np.testing.assert_allclose(db, a.T @ dy, atol=1e-13)

    with ThreadPoolExecutor(8) as ex:
        list(ex.map(work, range(8)))


@pytest.mark.parametrize("k", [65, 128])
@pytest.mark.parametrize("optimize", ["auto", False])
def test_split_tree_adjoint(team, k, optimize):
    from renocore._vjp import split_contract

    # A shared index spans diagonal leaves and a frozen 64-input subtree.
    rng = np.random.default_rng(k)
    terms = ["ii" if j % 5 == 0 else "i" for j in range(k)]
    eq = ",".join(terms) + "->"
    xs = [1 + _sample(rng, (3,) * len(t), np.complex128) / 10 for t in terms]
    flags = tuple(i % 3 == 1 for i in range(k))
    frozen = tuple(range(64)) + ((80,) if k > 80 else ())
    shapes = tuple(x.shape for x in xs)
    with pytest.raises(ValueError, match="64"):
        compile_contract(eq, shapes, np.complex128, pool=team)
    result = contract(
        eq, *xs, conj=flags, constants=frozen, optimize=optimize, pool=team
    )

    def diagonal(x, flag):
        y = x.diagonal() if x.ndim == 2 else x
        return y.conj() if flag else y

    def independent(operands):
        return np.prod([diagonal(x, c) for x, c in zip(operands, flags)], axis=0).sum()

    np.testing.assert_allclose(result, independent(xs), rtol=1e-13)

    # Chain pullbacks across separate calls.
    values = xs.copy()
    plans = []
    for e, ids, c, f, path in split_contract(eq, shapes, flags, frozen, optimize):
        assert 2 <= len(ids) <= 64
        args = [values[i] for i in ids]
        p = compile_contract(
            e,
            [x.shape for x in args],
            np.complex128,
            conj=c,
            constants=f,
            optimize=path,
            pool=team,
        )
        plans.append((ids, p))
        values.append(p(*args))
    assert 2 <= len(plans) <= 4
    for sigma in (0, 1):
        dy = np.array(0.5 + 0.2j)
        grads = {len(values) - 1: dy}
        for slot in range(len(plans) - 1, -1, -1):
            ids, p = plans[slot]
            if k + slot not in grads:
                continue
            incoming = p.backward(
                [values[j] for j in ids], grads[k + slot], sigma=sigma
            )
            grads.update({j: g for j, g in zip(ids, incoming) if g is not None})
        assert set(grads).intersection(range(k)) == set(range(k)) - set(frozen)
        for i in range(64, k):
            if i in frozen:
                continue
            dx = _sample(rng, xs[i].shape, np.complex128)
            directional = independent(xs[:i] + [dx] + xs[i + 1 :])
            np.testing.assert_allclose(
                _pair(grads[i], dx, sigma), _pair(dy, directional, sigma), atol=1e-13
            )


def test_split_interleaved_chain(team):
    # Distinct bond labels exceed the ASCII alphabet.
    rng = np.random.default_rng(445)
    matrices = [np.eye(2) + rng.normal(size=(2, 2)) / 100 for _ in range(128)]
    args = []
    ref = np.eye(2)
    for i, x in enumerate(matrices):
        args.extend((x, [i, i + 1]))
        ref = ref @ x
    for optimize in ("auto", [(0, 1)] * 127):
        result = contract(*args, [128, 0], pool=team, optimize=optimize)
        np.testing.assert_allclose(result, ref.T, atol=1e-13)


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize("deep", ["k", "m", "n"])
def test_split_depth_bitwise(team, dtype, deep):
    # Rotate the odd tail through both transposed pullbacks.
    rng = np.random.default_rng(486)
    m, k, n = [8209 if c == deep else 7 for c in "mkn"]
    a = _sample(rng, (2, m, k), dtype)
    b = _sample(rng, (2, k, n), dtype)
    dy = _sample(rng, (2, m, n), dtype)

    def run(pool):
        p = compile_contract("bmk,bkn->bmn", (a.shape, b.shape), dtype, pool=pool)
        return [
            p(a, b),
            *p.backward((a, b), dy, sigma=0),
            *p.backward((a, b), dy, sigma=1),
        ]

    with Pool(1) as one:
        expected = run(one)
    actual = run(team)
    ref = [a @ b]
    for x, y in ((a, b), (a.conj(), b.conj())):
        ref.extend([dy @ y.swapaxes(1, 2), x.swapaxes(1, 2) @ dy])
    for u, v, w in zip(expected, actual, ref):
        assert u.tobytes() == v.tobytes()
        np.testing.assert_allclose(v, w, atol=1e-12, rtol=1e-12)


def test_split_depth_workspace_reuse(team):
    # Strided calls share scratch but keep separate index maps.
    rng = np.random.default_rng(4237)
    a = _sample(rng, (33001, 5), np.complex128).T
    b = _sample(rng, (6, 33001), np.complex128).T

    def compute(pool):
        return contract("ik,kj->ij", a, b, conj=(True, False), pool=pool)

    with Pool(1) as one:
        expected = compute(one)
    actual = compute(team)
    assert actual.tobytes() == expected.tobytes()
    np.testing.assert_allclose(actual, a.conj() @ b, atol=1e-12, rtol=1e-12)
