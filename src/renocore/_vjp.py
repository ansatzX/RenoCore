"""Compile dense einsum trees and apply their real-linear pullbacks on CPU."""

import ctypes as ct
import os
import weakref
from collections import Counter
from functools import lru_cache
from operator import index
from string import ascii_letters
from threading import RLock

import numpy as np

from ._binding import P, S, _lib, _pool_token, get_default_pool

U = ct.c_uint64
I = ct.c_int64
_lib.rc_plan_create.argtypes = [U, S, S, U, U, P, S]
_lib.rc_plan_create.restype = U
_lib.rc_plan_unregister.argtypes = [U]
_lib.rc_plan_describe.argtypes = [U, ct.c_int, P, S]
_lib.rc_execute_forward.argtypes = [U, S, P, P, U, P]
_lib.rc_execute_backward.argtypes = [U, ct.c_int, U, S, P, P, U, P, P, S, P]
_lib.rc_last_trace.argtypes = [ct.c_int, P, P, S]


def last_trace(backward=False):
    """Return (call count, pointer tuple) when RENOCORE_TRACE_PTRS=1."""
    count = U()
    values = (S * 129)()
    n = _lib.rc_last_trace(bool(backward), ct.byref(count), values, len(values))
    return count.value, tuple(values[:n])


def _symbol(i):
    if i < 52:
        return ascii_letters[i]
    # Keep encoded labels free of whitespace and surrogates.
    return chr(192 + i - 52) if i < 4096 else chr(0x10000 + i - 4096)


def _explicit(eq, ranks):
    eq = "".join(eq.split())
    lhs, arrow, output = eq.partition("->")
    inputs = lhs.split(",")
    if len(inputs) != len(ranks):
        raise ValueError("expected operands matching the equation")
    ell = []
    for text in (*inputs, output):
        if text.count("...") > 1 or any(
            not (c in ascii_letters or ord(c) >= 192) for c in text.replace("...", "")
        ):
            raise ValueError("invalid einsum labels")
    for text, rank in zip(inputs, ranks):
        width = rank - len(text.replace("...", ""))
        if width < 0 or (width and "..." not in text) or rank > 64:
            raise ValueError("input rank mismatch")
        ell.append(width)
    used = set(eq)
    symbols = (_symbol(i) for i in range(len(used) + 64) if _symbol(i) not in used)
    extra = "".join(next(symbols) for _ in range(max(ell)))
    if not arrow:
        counts = Counter(lhs.replace(",", "").replace(".", ""))
        output = extra + "".join(sorted(c for c in counts if counts[c] == 1))
    else:
        if extra and "..." not in output:
            raise ValueError("explicit output must include an ellipsis")
        output = output.replace("...", extra)
    inputs = [
        term.replace("...", extra[len(extra) - width :])
        for term, width in zip(inputs, ell)
    ]
    if len(output) != len(set(output)) or not set(output) <= set("".join(inputs)):
        raise ValueError("unknown or repeated output label")
    return ",".join(inputs) + "->" + output


def parse(subscripts, *operands):
    """Normalize equation or interleaved labels without reading tensor data."""
    if not isinstance(subscripts, str):
        args = (subscripts, *operands)
        operands = args[: len(args) // 2 * 2 : 2]
        terms = args[1::2]
        symbols = {x for term in terms for x in term if x is not Ellipsis}
        chars = {x: _symbol(i) for i, x in enumerate(sorted(symbols))}

        def encode(term):
            return "".join("..." if x is Ellipsis else chars[x] for x in term)

        subscripts = ",".join(map(encode, terms))
        if len(args) % 2:
            subscripts += "->" + encode(args[-1])
    ranks = tuple(len(x.shape) if hasattr(x, "shape") else np.ndim(x) for x in operands)
    return _explicit(subscripts, ranks), operands


def _analyze(eq, shapes):
    inputs, output = eq.split("->")
    terms = inputs.split(",")
    dims = {}
    for term, shape in zip(terms, shapes):
        local = {}
        for label, d in zip(term, shape):
            if not 1 <= d < 2**31:
                raise ValueError("invalid dimension")
            if label in local and local[label] != d:
                raise ValueError("unequal diagonal dimensions")
            prev = dims.get(label, 1)
            if prev != d and prev != 1 and d != 1:
                raise ValueError("incompatible dimensions")
            dims[label] = max(prev, d)
            local[label] = d
    # Estimate costs after unary fusion.
    counts = Counter(c for t in terms + [output] for c in set(t))
    kept = ["".join(c for c in dict.fromkeys(t) if counts[c] > 1) for t in terms]
    return terms, output, dims, kept


def _path(terms, out, dims, optimize):
    k = len(terms)
    if k == 1:
        return []
    if isinstance(optimize, tuple):
        path = optimize
    elif optimize is False or k == 2:
        path = [tuple(range(k))]
    else:
        try:
            import opt_einsum as oe
        except ImportError:
            # Fall back to a left fold beyond NumPy's 52-label limit.
            if (
                set(dims) <= set(ascii_letters)
                and k <= 31
                and max(map(len, terms)) <= 32
            ):
                samples = [
                    np.broadcast_to(0.0, tuple(dims[c] for c in t)) for t in terms
                ]
                path = np.einsum_path(
                    ",".join(terms) + "->" + out, *samples, optimize="greedy"
                )[0][1:]
            else:
                path = [tuple(range(k))]
        else:
            if optimize in (True, "auto"):
                if k > 32:
                    optimize = "greedy"
                else:
                    optimize = "optimal" if k <= 7 else "dp" if k <= 12 else "auto-hq"
            sizes = [tuple(dims[c] for c in t) for t in terms]
            path = oe.contract_path(
                ",".join(terms) + "->" + out, *sizes, shapes=True, optimize=optimize
            )[0]
    counts = Counter("".join(terms) + out)
    paired, live = [], list(range(k))
    for group in path:
        if (
            not group
            or len(set(group)) != len(group)
            or any(i < 0 or i >= len(live) for i in group)
        ):
            raise ValueError("invalid einsum path")
        left, *rest = (live[i] for i in group)
        live = [v for i, v in enumerate(live) if i not in group]
        for right in rest:
            if not live and len(paired) == k - 2:
                x, y = terms[left], terms[right]
                # Emit N,M order directly from the final GEMM.
                if not set(out).intersection(x, y) and (
                    "".join(c for c in y + x if c in out) == out
                ):
                    left, right = right, left
            paired.append((left, right))
            x, y = terms[left], terms[right]
            counts.subtract(x + y)
            terms.append(
                "".join(c for c in x if c in y and counts[c])
                + "".join(c for c in x if c not in y)
                + "".join(c for c in y if c not in x)
            )
            counts.update(terms[-1])
            left = k + len(paired) - 1
        live.append(left)
    if len(live) != 1:
        raise ValueError("incomplete einsum path")
    return paired


def _mask(flags):
    return sum(1 << i for i, flag in enumerate(flags) if flag)


def _raise(status):
    if status == -6:
        raise MemoryError("RenoCore contraction workspace")
    if status:
        raise RuntimeError(
            {-2: "closed plan", -3: "closed pool", -7: "pool cannot cross fork"}.get(
                status, "invalid contraction arguments"
            )
        )


def _views(arrays, shapes, dtype):
    if len(arrays) != len(shapes):
        raise ValueError("operand count mismatch")
    refs = []
    data, strides = (P * len(arrays))(), (P * len(arrays))()
    for i, (x, shape) in enumerate(zip(arrays, shapes)):
        a = np.asarray(x)
        if a.shape != shape or a.dtype != dtype:
            raise ValueError("operand shape or dtype mismatch")
        if not a.flags.aligned or any(s < 0 or s % dtype.itemsize for s in a.strides):
            a = a.copy(order="C")
        refs.append(a)
        data[i] = a.ctypes.data
        if not a.flags.c_contiguous:
            steps = (I * a.ndim)(*(s // dtype.itemsize for s in a.strides))
            refs.append(steps)
            strides[i] = ct.addressof(steps)
    return data, strides, refs


class ContractionPlan:
    """Fixed-shape plan with call-local tensor buffers."""

    def __init__(self, eq, shapes, dtype, conj, constants, optimize, token):
        terms, output, dims, kept = _analyze(eq, shapes)
        pairs = _path(kept, output, dims, optimize)
        self.shapes, self.dtype, self.conj = shapes, dtype, conj
        self.out_shape = tuple(dims[c] for c in output)
        self.constants = constants
        self.active_mask = _mask(i not in constants for i in range(len(terms)))
        self.pid = os.getpid()
        self._labels = tuple(dims)
        ids = {c: i for i, c in enumerate(dims)}
        code = []
        for axes, shape in zip(terms, shapes):
            code.append(len(axes))
            for c, d in zip(axes, shape):
                code.extend((ids[c], d))
        code.extend((len(output), *(ids[c] for c in output)))
        for u, v in pairs:
            code.extend((u, v))
        self.plan_id = _lib.rc_plan_create(
            token,
            len(shapes),
            dtype.itemsize,
            _mask(conj),
            self.active_mask,
            (I * len(code))(*code),
            len(code),
        )
        if not self.plan_id:
            raise ValueError("invalid contraction plan or oversized dimensions")
        self._finalize = weakref.finalize(self, _lib.rc_plan_unregister, self.plan_id)

    def _check(self):
        if self.pid != os.getpid():
            raise RuntimeError("plan cannot cross fork")
        if not self._finalize.alive:
            raise RuntimeError("closed plan")

    def close(self):
        self._finalize()

    def describe(self, sigma=1):
        """Read native instructions and GEMM layouts."""
        self._check()
        data = (I * (4 + 136 * (2 * len(self.shapes) - 1)))()
        n = _lib.rc_plan_describe(self.plan_id, sigma, data, len(data))
        if n < 0:
            _raise(n)
        stream = iter(data[:n])
        k, conj, active, trans = (next(stream) for _ in range(4))
        inputs, packed, steps = [], [], []

        def read_labels():
            return "".join(self._labels[next(stream)] for _ in range(next(stream)))

        for i in range(2 * k - 1):
            x = read_labels()
            packed.append(read_labels())
            if i < k:
                inputs.append(x)
            else:
                l, r, b, m, cols, depth = (next(stream) for _ in range(6))
                steps.append(
                    {
                        "left": l,
                        "right": r,
                        "pa": packed[l],
                        "pb": packed[r],
                        "out": x,
                        "B": b,
                        "M": m,
                        "N": cols,
                        "K": depth,
                    }
                )
        kept = tuple(
            "".join(c for c in dict.fromkeys(x) if c in packed[i])
            for i, x in enumerate(inputs)
        )
        return {
            "inputs": tuple(inputs),
            "output": packed[-1],
            "kept": kept,
            "conj": tuple(bool(conj >> i & 1) for i in range(k)),
            "active_mask": active % (1 << 64),
            "trans_op": trans,
            "steps": tuple(steps),
        }

    def forward(self, *operands):
        self._check()
        data, strides, _refs = _views(operands, self.shapes, self.dtype)
        result = np.empty(self.out_shape, dtype=self.dtype)
        _raise(
            _lib.rc_execute_forward(
                self.plan_id, len(data), data, strides, 0, result.ctypes.data
            )
        )
        return result

    __call__ = forward

    def backward(self, operands, grad_out, *, sigma=1, active_mask=None):
        """Return one gradient per operand with None in excluded slots."""
        self._check()
        mask = self.active_mask if active_mask is None else index(active_mask)
        if mask < 0 or mask & ~self.active_mask or sigma not in (0, 1):
            raise ValueError("invalid active mask or cotangent convention")
        data, strides, _refs = _views(operands, self.shapes, self.dtype)
        dy, steps, _grad_refs = _views((grad_out,), (self.out_shape,), self.dtype)
        grads = tuple(
            np.empty(shape, dtype=self.dtype) if mask >> i & 1 else None
            for i, shape in enumerate(self.shapes)
        )
        ptrs = [x.ctypes.data for x in grads if x is not None]
        _raise(
            _lib.rc_execute_backward(
                self.plan_id,
                sigma,
                mask,
                len(data),
                data,
                strides,
                0,
                dy[0],
                steps[0],
                len(ptrs),
                (P * len(ptrs))(*ptrs),
            )
        )
        return grads


# Keep cached plans independent because FFI graphs store only IDs.
_cache_lock = RLock()


@lru_cache(maxsize=4096)
def _cached(*args):
    return [None]


def _reset_cache():
    global _cache_lock
    _cache_lock = RLock()
    _cached.cache_clear()


os.register_at_fork(after_in_child=_reset_cache)


def _options(n, conj, constants, optimize):
    conj = (False,) * n if conj is None else tuple(conj)
    constants = tuple(sorted(set(map(index, constants))))
    if len(conj) != n or any(x not in (True, False) for x in conj):
        raise ValueError("invalid conjugation flags")
    if any(i < 0 or i >= n for i in constants):
        raise ValueError("invalid constant slot")
    if isinstance(optimize, (list, tuple)):
        optimize = tuple(tuple(index(i) for i in group) for group in optimize)
    return conj, constants, optimize


def split_contract(eq, shapes, conj=None, constants=(), optimize="auto"):
    """Split into mask-sized calls, appending each result to the operand list."""
    shapes = tuple(tuple(index(d) for d in shape) for shape in shapes)
    eq = _explicit(eq, tuple(map(len, shapes)))
    options = _options(len(shapes), conj, constants, optimize)
    return _split(eq, shapes, *options)


@lru_cache(maxsize=128)
def _split(eq, shapes, conj, constants, optimize):
    terms, output, dims, labels = _analyze(eq, shapes)
    n = len(terms)
    # Live labels at each cut become inputs to subsequent calls.
    pairs = _path(labels, output, dims, optimize)
    slots = dict(enumerate(range(n)))
    frozen = set(constants)
    calls = []

    def emit(root, result):
        # Stop at previous cuts to bound traversal to 64 leaves.
        leaves, work = [], []

        def visit(node):
            if node in slots:
                leaves.append(node)
            else:
                a, b = pairs[node - n]
                visit(a)
                visit(b)
                work.append(node)

        visit(root)
        ids = tuple(slots[i] for i in leaves)
        flags = tuple(i < n and conj[i] for i in leaves)
        local_constants = tuple(j for j, i in enumerate(leaves) if i in frozen)
        inputs = ",".join(terms[i] if i < n else labels[i] for i in leaves)
        live = leaves.copy()
        path = []
        for node in work:
            a, b = pairs[node - n]
            path.append((live.index(a), live.index(b)))
            live.remove(a)
            live.remove(b)
            live.append(node)
        slots[root] = n + len(calls)
        calls.append((inputs + "->" + result, ids, flags, local_constants, tuple(path)))

    width = [1] * n
    for a, b in pairs:
        while width[a] + width[b] > 64:
            cut = a if width[a] >= width[b] else b
            emit(cut, labels[cut])
            width[cut] = 1
        if a in frozen and b in frozen:
            frozen.add(len(width))
        width.append(width[a] + width[b])
    emit(2 * n - 2, output)
    return tuple(calls)


def compile_contract(
    subscripts,
    shapes,
    dtype=np.float64,
    *,
    conj=None,
    constants=(),
    optimize="auto",
    pool=None,
):
    """Compile an einsum with dynamic, nondifferentiated constant slots."""
    shapes = tuple(tuple(index(d) for d in shape) for shape in shapes)
    eq = _explicit(subscripts, tuple(map(len, shapes)))
    n = len(shapes)
    if n > 64:
        raise ValueError(
            "one native plan supports up to 64 operands; use contract for larger trees"
        )
    conj, constants, optimize = _options(n, conj, constants, optimize)
    dtype = np.dtype(dtype)
    if dtype not in (np.dtype("float64"), np.dtype("complex128")):
        raise TypeError("expected float64 or complex128")
    token = _pool_token(get_default_pool() if pool is None else pool)
    args = (eq, shapes, dtype, conj, constants, optimize, token)
    with _cache_lock:
        slot = _cached(*args)
        if slot[0] is None or not slot[0]._finalize.alive:
            slot[0] = ContractionPlan(*args)
        return slot[0]


compile_contract.cache_clear = _cached.cache_clear
compile_contract.cache_info = _cached.cache_info


def contract(
    subscripts, *operands, conj=None, constants=(), optimize="auto", pool=None
):
    eq, arrays = parse(subscripts, *operands)
    dtype = np.result_type(*arrays)
    operands = tuple(np.asarray(a, dtype=dtype) for a in arrays)
    shapes = tuple(a.shape for a in operands)
    if len(operands) > 64:
        values = list(operands)
        for subeq, ids, flags, frozen, path in split_contract(
            eq, shapes, conj, constants, optimize
        ):
            xs = tuple(values[i] for i in ids)
            plan = compile_contract(
                subeq,
                tuple(a.shape for a in xs),
                dtype,
                conj=flags,
                constants=frozen,
                optimize=path,
                pool=pool,
            )
            values.append(plan(*xs))
        return values[-1]
    plan = compile_contract(
        eq,
        shapes,
        dtype,
        conj=conj,
        constants=constants,
        optimize=optimize,
        pool=pool,
    )
    return plan.forward(*operands)
