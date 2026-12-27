"""First-order CPU VJP with zero tangents for dynamic constants."""
import os
from functools import partial
from inspect import signature

import jax
import jax.numpy as jnp
import numpy as np

try:
    from jax import ffi
except ImportError:
    from jax.extend import ffi

from ._binding import _lib
from ._vjp import compile_contract, parse, split_contract

for _name in ("forward", "backward"):
    ffi.register_ffi_target(
        "renocore_" + _name, ffi.pycapsule(getattr(_lib, "renocore_xla_" + _name)),
        platform="cpu", api_version=1)


_jax_pid = os.getpid()


def _drain_cpu():
    # XLA workers do not survive fork.
    if os.getpid() != _jax_pid:
        return
    if hasattr(jax, "live_arrays"):
        for array in jax.live_arrays("cpu"):
            try:
                array.block_until_ready()
            except Exception:
                pass
    if hasattr(jax, "effects_barrier"):
        try:
            jax.effects_barrier()
        except Exception:
            pass


def _call(name, output):
    # Older typed FFI accepts operands directly.
    if "vmap_method" not in signature(ffi.ffi_call).parameters:
        return partial(ffi.ffi_call, name, output)
    return ffi.ffi_call(name, output, vmap_method="sequential")


def contract(subscripts, *operands, conj=None, constants=(), optimize="auto", pool=None):
    eq, xs = parse(subscripts, *operands)
    dtype = jnp.result_type(*xs)
    if dtype not in (jnp.float64, jnp.complex128) and not jax.config.jax_enable_x64:
        raise TypeError('RenoCore requires jax.config.update("jax_enable_x64", True)')
    xs = tuple(jnp.asarray(x, dtype=dtype) for x in xs)
    if len(xs) > 64:
        values = list(xs)
        steps = split_contract(eq, tuple(tuple(x.shape) for x in xs), conj, tuple(constants), optimize)
        for e, ids, flags, frozen, path in steps:
            values.append(contract(e, *(values[i] for i in ids), conj=flags,
                                   constants=frozen, optimize=path, pool=pool))
        return values[-1]
    plan = compile_contract(eq, tuple(x.shape for x in xs), dtype, conj=conj,
                            constants=constants, optimize=optimize, pool=pool)
    pid = np.int64(plan.plan_id)
    active = tuple(i for i in range(len(xs)) if plan.active_mask >> i & 1)
    signature = jax.ShapeDtypeStruct(plan.out_shape, dtype)
    call = _call("renocore_forward", signature)

    @jax.custom_vjp
    def kernel(*args):
        return call(*args, plan_id=pid)

    def fwd(*args):
        return call(*args, plan_id=pid), args

    def bwd(args, dy):
        if not active:
            return (None,) * len(args)
        shapes = tuple(jax.ShapeDtypeStruct(plan.shapes[i], dtype) for i in active)
        reverse = _call("renocore_backward", shapes)
        # Preserve mask bit 63 in signed MLIR literals.
        mask = np.uint64(plan.active_mask).view(np.int64)
        gradients = iter(reverse(*args, dy, plan_id=pid, active_mask=mask))
        return tuple(next(gradients) if i in active else None for i in range(len(args)))

    kernel.defvjp(fwd, bwd)
    return kernel(*xs)
