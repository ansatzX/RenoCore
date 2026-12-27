"""First-order CPU gradients through torch.library."""

import pytest

import renocore as rc

torch = pytest.importorskip("torch", minversion="2.4")
from renocore.torch import contract


@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
@pytest.mark.parametrize("compiled", [False, True])
def test_views_and_gradients(dtype, compiled):
    def run(a, b):
        return contract("ij,jk->ik", a, b, conj=(True, False))

    a = torch.randn(3, 2, dtype=dtype, requires_grad=True).T.conj()
    b = torch.randn(3, 4, dtype=dtype, requires_grad=True)
    ref = a.conj() @ b
    fn = torch.compile(run, backend="aot_eager", fullgraph=True) if compiled else run
    y = fn(a, b)
    dy = torch.randn(4, 2, dtype=dtype).T.conj()
    torch.testing.assert_close(y, ref)
    grads = torch.autograd.grad(y, (a, b), dy)
    expected = torch.autograd.grad(ref, (a, b), dy)
    for g, e in zip(grads, expected):
        torch.testing.assert_close(g, e)


@pytest.mark.parametrize("count", [64, 65, 128])
@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
def test_large_tree(count, dtype):
    eq = ",".join(["i"] * count) + "->i"
    x = torch.ones(2, dtype=dtype, requires_grad=True)
    y = rc.contract(eq, *([x] * count), constants=(0,), optimize=False)
    dy = torch.tensor([1, -2], dtype=dtype)
    if dtype.is_complex:
        dy = dy * (1 + 2j)
    torch.testing.assert_close(y, x)
    (g,) = torch.autograd.grad(y, x, dy)
    torch.testing.assert_close(g, dy * (count - 1))


def test_precision_and_frozen_operand():
    with pytest.raises(TypeError):
        contract("i->", torch.ones(2, dtype=torch.float32))
    x = torch.ones(3, dtype=torch.float64, requires_grad=True)
    y = torch.arange(3, dtype=torch.float64, requires_grad=True)
    z = contract("i,i->", x, y, constants=(1,))
    gx, gy = torch.autograd.grad(z, (x, y), allow_unused=True)
    assert gy is None
    torch.testing.assert_close(gx, y)
