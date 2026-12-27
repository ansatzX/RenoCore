"""CPU custom calls and reverse-mode differentiation."""
import numpy as np
import pytest

import renocore as rc


@pytest.mark.parametrize("complex_values", [False, True])
def test_jitted_vjp(complex_values):
    jax = pytest.importorskip("jax")
    from renocore.jax import contract

    rng = np.random.default_rng(831)
    a, b = rng.normal(size=(2, 4, 4))
    if complex_values:
        a, b = a + 1j * b, b + 1j * a
    old_x64 = jax.config.jax_enable_x64
    try:
        jax.config.update("jax_enable_x64", True)
        with jax.default_device(jax.devices("cpu")[0]), rc.Pool(2) as pool:
            def loss(x, y):
                return contract("ij,jk->ik", x, y, pool=pool).real.sum()

            value, gradients = jax.jit(jax.value_and_grad(loss, (0, 1)))(a, b)
            np.testing.assert_allclose(value, (a @ b).real.sum(), atol=1e-13)
            np.testing.assert_allclose(gradients[0], np.ones_like(a) @ b.T, atol=1e-13)
            np.testing.assert_allclose(gradients[1], a.T @ np.ones_like(b), atol=1e-13)
    finally:
        jax.config.update("jax_enable_x64", old_x64)
