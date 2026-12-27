"""Exact adjoints from independent symbolic differentiation."""
from itertools import product
from math import prod
import numpy as np

import renocore


def symbolic(eq, flags, sigma, frozen=(), mutation=None):
    import sympy as s
    terms, out = eq.split("->")
    terms = terms.split(",")
    # Each entry has independent real and imaginary coordinates.
    dims = {c: 2 if i < 4 else 1 for i, c in enumerate(dict.fromkeys("".join(terms)))}
    shape = lambda term: tuple(dims[c] for c in term)
    shapes = tuple(map(shape, terms))
    plan = renocore.compile_contract(eq, shapes, np.complex128, conj=flags, constants=frozen)
    desc = plan.describe(sigma)
    assert tuple(terms) == desc["inputs"] and out == desc["output"]
    assert desc["active_mask"] == sum(1 << i for i in range(len(terms)) if i not in frozen)
    assert desc["trans_op"] == 112 + sigma
    conj = lambda x, flag: s.conjugate(x) if flag else x
    def indices(term):
        return np.ndindex(shape(term))
    def index(term, coords):
        return tuple(coords[c] for c in term)
    def coordinates(term):
        unique = "".join(dict.fromkeys(term))
        for key in indices(unique):
            yield dict(zip(unique, key))
    def zeros(term):
        return np.full(shape(term), s.S.Zero, dtype=object)
    vs, leaves, slots = [], [], []
    for i, term in enumerate(terms):
        a = zeros(term)
        pairs = {}
        for n, key in enumerate(indices(term)):
            x, y = s.symbols(f"x{i}_{n} y{i}_{n}", real=True)
            pairs[key] = x, y
            a[key] = x + s.I*y
        vs.append(pairs)
        leaves.append(a)
        keep = desc["kept"][i]
        b = zeros(keep)
        for ix in coordinates(term):
            b[index(keep, ix)] += conj(a[index(term, ix)], desc["conj"][i])
        slots.append((keep, b))

    def reorder(a, p, q):
        assert sorted(p) == sorted(q)
        return np.transpose(a, tuple(p.index(c) for c in q))

    tapes = []
    for step in desc["steps"]:
        left, right = step["left"], step["right"]
        la, a = slots[left]
        lb, b = slots[right]
        pa, pb, po = (step[key] for key in ("pa", "pb", "out"))
        B, M, N, K = (step[key] for key in ("B", "M", "N", "K"))
        a = reorder(a, la, pa).reshape(B, M, K)
        b = reorder(b, lb, pb).reshape(B, K, N)
        slots.append((po, (a @ b).reshape(shape(po))))
        tapes.append((left, right, pa, pb, a, b))
    root, y = slots[-1]
    expected = zeros(out)
    for ix in coordinates("".join(terms)):
        expected[index(out, ix)] += prod(conj(a[index(t, ix)], flag)
                                         for a, t, flag in zip(leaves, terms, flags))
    actual = reorder(y, root, out)
    for key in indices(out):
        assert s.expand(actual[key] - expected[key]) == 0

    # Independent cotangents avoid expanding the squared polynomial.
    dy = zeros(out)
    linearized = 0
    sign = 2*sigma-1
    for n, key in enumerate(indices(out)):
        u, v = s.symbols(f"u{n} v{n}", real=True)
        loss = 2*u**2 + 3*v**2 + u*v + (n+1)*u - 2*v
        du, dv = s.diff(loss, u), s.diff(loss, v)
        dy[key] = du + sign*s.I*dv
        linearized += du*s.re(expected[key]) + dv*s.im(expected[key])
    grads = {len(slots)-1: reorder(dy, out, root)}
    hermitian = (desc["trans_op"] == 113) != (mutation == "sigma")
    def adj(a):
        a = a.swapaxes(-1, -2)
        return a.conjugate() if hermitian else a
    for pos, (l, r, pa, pb, a, b) in reversed(list(enumerate(tapes))):
        g = grads[len(terms)+pos].reshape(a.shape[0], a.shape[1], b.shape[2])
        for child, order, value in ((l, pa, g @ adj(b)), (r, pb, adj(a) @ g)):
            grads[child] = reorder(value.reshape(shape(order)), order, slots[child][0])
    for i, t in enumerate(terms):
        if i in frozen:
            continue
        da = zeros(t)
        if mutation == "scatter":
            da.fill(s.S.One)
        for ix in coordinates(t):
            da[index(t, ix)] = conj(grads[i][index(slots[i][0], ix)],
                                      desc["conj"][i] and mutation != "leaf")
        for key, (x, y) in vs[i].items():
            target = s.diff(linearized, x) + sign*s.I*s.diff(linearized, y)
            if s.expand(da[key] - target) != 0:
                return False
    return True


def prove():
    equations = ("ij->ji", "ii->", "iij->j", "ij->i", "ij,jk->ik", "ab,ba->",
                 "a,b->ab", "i,j->", "ab,ab->b", "bij,bjk->bik", "iij,jk,kl->il",
                 "abc,ck,lbk->al", "abc,bdef,lfk,cek->adl", "ia,ib,ic,id->abcd",
                 "nab,bijd,oai,fdg->nodg", "abc,bdef,fghj,ljk,cehk->adgl",
                 "ab,bcd,cef,dfg,ga->eg")
    count = 0
    for eq in equations:
        k = eq.count(",")+1
        patterns = product((False, True), repeat=k) if k <= 3 else [tuple(i%2 == 1 for i in range(k))]
        for flags, sigma in product(patterns, (0, 1)):
            for constants in ([(), (0, 2)] if k == 3 else [(), (0, 3)] if k == 5 else [()]):
                assert symbolic(eq, flags, sigma, constants), (eq, flags, sigma, constants)
                count += 1
    assert not symbolic("ij,jk->ik", (False, True), 0, mutation="sigma")
    assert not symbolic("ij->ji", (True,), 1, mutation="leaf")
    assert not symbolic("ii->", (False,), 0, mutation="scatter")
    print(f"VJP: {count} exact plan replays and 3 detected mutations")


def test_symbolic():
    import pytest
    pytest.importorskip("sympy")
    prove()


if __name__ == "__main__":
    prove()
