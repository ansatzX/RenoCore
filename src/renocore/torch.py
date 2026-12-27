"""First-order CPU operators for eager and compiled PyTorch graphs."""

import ctypes as ct
import os
from weakref import WeakValueDictionary

import torch

import renocore
from ._binding import P, S, _lib
from ._vjp import I, U, _raise, parse, split_contract

_lib.rc_plan_get_meta.argtypes = [U, P, P, P, P, P, P]


def _check(x, shape, dtype):
    if (x.device.type not in ("cpu", "meta") or x.layout != torch.strided
            or x.dtype != dtype or tuple(x.shape) != shape):
        raise ValueError("RenoCore operand device, layout, dtype or shape mismatch")


def _metadata(pid, xs):
    # Copy thread-local metadata before reentering PyTorch.
    n, unit, rank = S(), S(), S()
    dims = ct.POINTER(I)()
    ranks = ct.POINTER(S)()
    shapes = ct.POINTER(ct.POINTER(I))()
    _raise(_lib.rc_plan_get_meta(pid, *(ct.byref(p) for p in
                                       (n, unit, rank, dims, ranks, shapes))))
    if len(xs) != n.value:
        raise ValueError("incorrect operand count")
    out = tuple(dims[:rank.value])
    expected = [tuple(shapes[i][:ranks[i]]) for i in range(n.value)]
    dtype = torch.float64 if unit.value == 8 else torch.complex128
    for x, shape in zip(xs, expected):
        _check(x, shape, dtype)
    return out


def _buffers(xs):
    # Tensor owners and element strides must outlive the native call.
    owners, steps = [], []
    for x in xs:
        if x.device.type != "cpu":
            raise ValueError("CPU tensors required")
        x = x.resolve_neg()
        if x.data_ptr() % ct.alignment(ct.c_double):
            x = x.clone(memory_format=torch.contiguous_format)
        owners.append(x)
        steps.append(None if x.is_contiguous() else (I * x.ndim)(*x.stride()))
    data = (P * len(xs))(*(x.data_ptr() for x in owners))
    strides = (P * len(xs))(*(ct.addressof(s) if s is not None else None for s in steps))
    conj = sum(1 << i for i, x in enumerate(owners) if x.is_conj())
    return data, strides, conj, owners, steps


def _forward_meta(pid, xs):
    return xs[0].new_empty(_metadata(pid, xs))


def _forward_cpu(pid, xs):
    y = _forward_meta(pid, xs)
    data, strides, conj, owners, steps = _buffers(xs)
    _raise(_lib.rc_execute_forward(pid, len(xs), data, strides, conj, y.data_ptr()))
    return y


def _backward_meta(pid, mask, xs, dy):
    shape = _metadata(pid, xs)
    _check(dy, shape, xs[0].dtype)
    mask = U(mask).value
    if not mask or mask >> len(xs):
        raise ValueError("invalid gradient mask")
    return [x.new_empty(x.shape) for i, x in enumerate(xs) if mask >> i & 1]


def _backward_cpu(pid, mask, xs, dy):
    grads = _backward_meta(pid, mask, xs, dy)
    data, strides, conj, owners, steps = _buffers(xs)
    grad, pitch, _, dy_owner, dy_steps = _buffers([dy.resolve_conj()])
    outputs = (P * len(grads))(*(x.data_ptr() for x in grads))
    _raise(_lib.rc_execute_backward(pid, 1, mask, len(xs), data, strides, conj,
                                    grad[0], pitch[0], len(grads), outputs))
    return grads


# Conjugate dispatch passes lazy views through to the kernel.
_ops = torch.library.Library("renocore", "DEF")
_ops.define("contract_forward(int plan_id, Tensor[] operands) -> Tensor")
_ops.define("contract_backward(int plan_id, int active_mask, Tensor[] operands, Tensor grad_out) -> Tensor[]")
for _name, _cpu, _meta in (
    ("contract_forward", _forward_cpu, _forward_meta),
    ("contract_backward", _backward_cpu, _backward_meta),
):
    _ops.impl(_name, _cpu, "CPU")
    _ops.impl(_name, _meta, "Meta")
    _ops.impl(_name, torch.library.fallthrough_kernel, "Conjugate")


# Dynamo stores only IDs, so compiled plans need strong references.
_live_plans = WeakValueDictionary()
_compiled_plans = {}


def _reset_plans():
    _live_plans.clear()
    _compiled_plans.clear()


os.register_at_fork(after_in_child=_reset_plans)


def _setup(ctx, inputs, output):
    ctx.pid, xs = inputs
    ctx.plan = _live_plans.get(ctx.pid)
    ctx.mask = sum(1 << i for i, x in enumerate(xs) if x.requires_grad)
    ctx.save_for_backward(*xs)


def _backward(ctx, dy):
    xs = ctx.saved_tensors
    if not ctx.mask:
        return None, [None] * len(xs)
    mask = ctx.mask - (1 << 64) if ctx.mask >= 1 << 63 else ctx.mask
    values = iter(torch.ops.renocore.contract_backward(ctx.pid, mask, list(xs), dy))
    return None, [next(values) if ctx.mask >> i & 1 else None for i in range(len(xs))]


torch.library.register_autograd("renocore::contract_forward", _backward, setup_context=_setup)


def _no_higher_order(ctx, *grads):
    raise NotImplementedError("renocore.torch.contract supports first-order autograd only")


torch.library.register_autograd(
    "renocore::contract_backward", _no_higher_order,
    setup_context=lambda ctx, inputs, output: None,
)


def _plan(eq, shapes, complex_type, conj, constants, optimize, pool):
    dtype = "complex128" if complex_type else "float64"
    return renocore.compile_contract(eq, shapes, dtype, conj=conj, constants=constants,
                                     optimize=optimize, pool=pool)


@torch.compiler.assume_constant_result
def _compiled_id(*args):
    plan = _plan(*args)
    _compiled_plans[plan.plan_id] = plan
    return plan.plan_id


@torch.compiler.assume_constant_result
def _split(*args):
    return split_contract(*args)


def contract(subscripts, *operands, conj=None, constants=(), optimize="auto", pool=None):
    if isinstance(subscripts, str):
        eq, xs = subscripts, operands
    else:
        eq, xs = parse(subscripts, *operands)
    constants = tuple(constants)
    if any(x.dtype not in (torch.float64, torch.complex128) for x in xs):
        raise TypeError("RenoCore requires double precision")
    complex_type = any(x.dtype == torch.complex128 for x in xs)
    if len(xs) > 64:
        values = [x.to(torch.complex128 if complex_type else torch.float64) for x in xs]
        steps = _split(eq, tuple(tuple(x.shape) for x in xs), conj, constants, optimize)
        for e, ids, flags, frozen, path in steps:
            values.append(contract(e, *(values[i] for i in ids), conj=flags,
                                   constants=frozen, optimize=path, pool=pool))
        return values[-1]
    shapes = tuple(tuple(x.shape) for x in xs)
    options = (eq, shapes, complex_type, conj, constants, optimize, pool)
    if torch.compiler.is_compiling():
        pid = _compiled_id(*options)
    else:
        plan = _plan(*options)
        pid = plan.plan_id
        _live_plans[pid] = plan
    dtype = torch.complex128 if complex_type else torch.float64
    args = [(x.detach() if i in constants else x).to(dtype) for i, x in enumerate(xs)]
    return torch.ops.renocore.contract_forward(pid, args)
