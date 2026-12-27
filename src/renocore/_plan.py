"""Compile pair contractions to pool-local row-major GEMMs."""

import ctypes as ct
import math
import operator
from collections import Counter

import numpy as np

from ._binding import P, S, _lib

D = ct.c_double


class KrylovConvergenceError(RuntimeError):
    """Lanczos dimension budget exhausted before reaching the tolerance."""


class _Operand(ct.Structure):
    _fields_ = [
        ("source", P),
        ("tmp", P),
        ("rank", S),
        ("shape", P),
        ("strides", P),
    ]


class _Product(ct.Structure):
    _fields_ = [
        ("left", _Operand),
        ("right", _Operand),
        ("out", P),
        ("m", S),
        ("n", S),
        ("k", S),
    ]


_lib.execute_plan.argtypes = [
    P,
    P,
    ct.POINTER(_Product),
    S,
    S,
    P,
    P,
    ct.POINTER(_Operand),
    ct.POINTER(_Operand),
    S,
    S,
    P,
    P,
    D,
    D,
    D,
]
_lib.execute_plan.restype = ct.c_int


def _array(a):
    if not isinstance(a, np.ndarray) or a.dtype not in (np.float64, np.complex128):
        raise TypeError("expected a native FP64 or complex128 array")
    return a


def _check_dims(m, n, k):
    if min(m, n, k) < 1:
        raise ValueError("zero extent")
    if max(m, n, k) >= 2**31 or max(m * n, n * k, m * k) >= 2**59:
        raise OverflowError("LP64 GEMM or buffer extent")


def _run(pool, steps, final, x, out, kind, dt=0j, tol=0.0, limit=0, chain=None, in_pack=None):
    pool._check()
    with pool.lock:
        if not pool.handle:
            raise RuntimeError("closed pool")
        basis = None
        if limit:
            if not pool.blas._stev:
                raise NotImplementedError("LP64 dstev unavailable")
            size = ((limit + 1) * x.nbytes + 15) // 16
            if pool._basis.size < size:
                pool._basis = np.empty(size, np.complex128)
            basis = pool._basis.ctypes.data
        status = _lib.execute_plan(
            pool.handle,
            None if chain is None else ct.byref(chain),
            steps,
            len(steps),
            out.itemsize,
            None if x is None else x.ctypes.data,
            out.ctypes.data,
            ct.byref(in_pack or _Operand()),
            ct.byref(final),
            out.size,
            limit,
            basis,
            pool.blas._stev,
            dt.real,
            dt.imag,
            tol,
        )
        if status == -5:
            raise OverflowError("plan: exponential output scale exceeds float64")
        if status == -4:
            raise KrylovConvergenceError("plan: no convergence")
        if status < 0:
            reason = {
                -2: "non-finite coefficients",
                -3: "dstev failed",
            }
            raise RuntimeError("plan: " + reason.get(status, "invalid program"))
        pool.calls[kind] += 1
    return status


def gemm(pool, a, b):
    """One-instruction shortcut for contiguous matrix products."""
    dtype = np.result_type(_array(a), _array(b))
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError("incompatible matrix shapes")
    m, k = a.shape
    n = b.shape[1]
    _check_dims(m, n, k)
    a, b = [np.require(t, dtype, ["C", "A", "E"]) for t in (a, b)]
    out = np.empty((m, n), dtype)
    left = _Operand(a.ctypes.data)
    right = _Operand(b.ctypes.data)
    steps = (_Product * 1)(_Product(left, right, None, m, n, k))
    _run(pool, steps, _Operand(), None, out, "gemm")
    return out


def _pair(a, b, output):
    shared = tuple(c for c in a if c in b)
    left = tuple(c for c in a if c not in b)
    right = tuple(c for c in b if c not in a)
    if output is not None and left + right != output and right + left == output:
        return True, right, shared, left
    return False, left, shared, right


class Plan:
    """Contract fixed constants and at most one variable array or shape tuple."""

    # Summed labels join two distinct tensors. Free labels occur once.
    # Keep constant buffers unchanged throughout the plan lifetime.

    def __init__(self, pool, operands, labels, output, path, *, variable=None):
        pool._check()
        if not pool.handle:
            raise RuntimeError("closed pool")
        count = len(operands)
        output = tuple(output)
        if count < 2 or len(labels) != count or len(path) != count - 1:
            raise ValueError("need a complete binary contraction path")
        if variable is not None:
            variable = operator.index(variable)
            if not 0 <= variable < count:
                raise ValueError("variable operand index")
        self._pool = pool
        self._variable = variable
        self._dims = {}
        tensors = []
        sizes = Counter()
        types = [np.float64]
        for i, (t, axes) in enumerate(zip(operands, labels)):
            axes = tuple(axes)
            if i == variable:
                shape = t if isinstance(t, tuple) else _array(t).shape
                self._shape = tuple(map(operator.index, shape))
                shape = self._shape
            else:
                shape = _array(t).shape
                types.append(t.dtype)
            if len(axes) != len(shape) or len(set(axes)) != len(axes):
                raise ValueError("rank mismatch or repeated axes")
            for k, d in zip(axes, shape):
                if d <= 0 or self._dims.setdefault(k, d) != d:
                    raise ValueError("inconsistent axis extent")
            sizes.update(axes)
            tensors.append((axes, None if i == variable else t))
        if (
            len(set(output)) != len(output)
            or not set(output) <= sizes.keys()
            or any(v != (1 if k in output else 2) for k, v in sizes.items())
        ):
            raise ValueError("unsupported output labels, traces or hyperedges")
        self._dtype = np.result_type(*types)
        self._output = output
        self._out_shape = tuple(self._dims[k] for k in output)
        self._chain = _chain_operands(tensors, output, path, variable)
        self._ops = []
        self._cache = {}
        for step in path:
            i, j = map(operator.index, step)
            if i == j or min(i, j) < 0 or max(i, j) >= len(tensors):
                raise ValueError("path index")
            a, b = tensors[i], tensors[j]
            tensors.pop(max(i, j))
            tensors.pop(min(i, j))
            flip, left, shared, right = _pair(a[0], b[0], None if tensors else output)
            if flip:
                a, b = b, a
            m, n, k = [
                math.prod(self._dims[c] for c in group)
                for group in (left, right, shared)
            ]
            _check_dims(m, n, k)
            la, rb = left + shared, shared + right
            if variable is not None and all(
                isinstance(t[1], np.ndarray) for t in (a, b)
            ):
                # Constant subtrees are shared across matvecs.
                packed = [_transpose(t, axes) for t, axes in ((a, la), (b, rb))]
                c = gemm(pool, packed[0].reshape(m, k), packed[1].reshape(k, n))
                dest = c.reshape(tuple(self._dims[x] for x in left + right))
            else:
                dest = len(self._ops)
                self._ops.append((a, la, b, rb, m, n, k))
            tensors.append((left + right, dest))
        self._final = tensors[0]

    def _compile(self, dtype):
        if dtype not in self._cache:
            self._cache[dtype] = _Program(self, dtype)
        return self._cache[dtype]

    def _input(self, x, evolve=False):
        if self._variable is None:
            if x is not None:
                raise ValueError("constant plan")
            return None, self._dtype
        if _array(x).shape != self._shape:
            raise ValueError("unexpected variable shape")
        dtype = (
            np.dtype(np.complex128) if evolve else np.result_type(x.dtype, self._dtype)
        )
        return np.require(x, dtype, ["C", "A", "E"]), dtype

    def __call__(self, x=None):
        x, dtype = self._input(x)
        code = self._compile(dtype)
        out = np.empty(self._out_shape, dtype)
        _run(self._pool, code.steps, code.final, x, out, "plan", chain=code.chain, in_pack=code.in_pack)
        return out

    def expmv(self, x, dt, *, tol=1e-13, max_dim=32):
        """Return exp(dt H) x and the Lanczos dimension for Hermitian H."""
        # Check relative coefficient changes every two iterations or raise on exhaustion.
        if self._variable is None or self._shape != self._out_shape:
            raise ValueError("requires square variable plan")
        dt, tol = complex(dt), float(tol)
        if not np.isfinite(dt) or not 0 < tol < 1:
            raise ValueError("time or tolerance")
        if type(max_dim) != int or not 1 <= max_dim <= 64:
            raise ValueError("max_dim must be between 1 and 64")
        real = (
            not dt.imag and self._dtype == np.float64 and _array(x).dtype == np.float64
        )
        x, dtype = self._input(x, evolve=not real)
        code = self._compile(dtype)
        out = np.empty(self._out_shape, dtype)
        m = _run(
            self._pool,
            code.steps,
            code.final,
            x,
            out,
            "expmv",
            dt,
            tol,
            max_dim,
            code.chain,
            code.in_pack,
        )
        return out, m


def _transpose(tensor, desired):
    axes, data = tensor
    return data.transpose(tuple(axes.index(k) for k in desired))


class _Program:
    """Own buffers referenced by the native instruction stream."""

    def __init__(self, plan, dtype):
        self.chain = None
        self._buffers = []
        intermediates = []
        dims = plan._dims

        def own(array):
            self._buffers.append(array)
            return array.ctypes.data

        self.in_pack = _Operand()

        def operand(tensor, desired, scratch=None):
            axes, data = tensor
            if isinstance(data, np.ndarray):
                if plan._variable is not None:
                    return _Operand(
                        own(
                            np.require(
                                _transpose(tensor, desired), dtype, ["C", "A", "E"]
                            )
                        )
                    )
                source = own(np.require(data, dtype, ["C", "A", "E"]))
            else:
                source = None if data is None else intermediates[data]
            if axes == desired:
                return _Operand(source)
            stride = {}
            size = 1
            for k in reversed(axes):
                stride[k] = size
                size *= dims[k]
            shape, strides = [], []
            for k in desired:
                if shape and strides[-1] == stride[k] * dims[k]:
                    shape[-1] *= dims[k]
                    strides[-1] = stride[k]
                else:
                    shape.append(dims[k])
                    strides.append(stride[k])
            tmp = None if scratch is None else own(np.empty(size, dtype))
            return _Operand(
                source,
                tmp,
                len(shape),
                own(np.array(shape, np.uintp)),
                own(np.array(strides, np.uintp)),
            )

        if plan._chain is not None:
            self.chain = _chain_job(plan, dtype, own)
            if self.chain is not None:
                self.steps = (_Product * 0)()
                self.final = _Operand()
                _, spectators, vector, output = plan._chain
                if spectators and vector[:len(spectators)] != spectators:
                    def grouped(axes):
                        return spectators + tuple(k for k in axes if k not in spectators)

                    self.in_pack = operand((vector, None), grouped(vector), True)
                    intermediates.append(own(np.empty(plan._out_shape, dtype)))
                    self.final = operand((grouped(output), 0), output)
                return

        self.steps = (_Product * len(plan._ops))()
        for i, (a, la, b, rb, m, n, k) in enumerate(plan._ops):
            direct = i == len(self.steps) - 1 and plan._final[0] == plan._output
            dest = None if direct else own(np.empty((m, n), dtype))
            self.steps[i] = _Product(
                operand(a, la, True), operand(b, rb, True), dest, m, n, k
            )
            intermediates.append(dest)
        self.final = operand(plan._final, plan._output)


class _Chain(ct.Structure):
    """Native job layout with worker-supplied input and output."""

    _fields_ = (
        [
            (name, S)
            for name in [
                "n",
                "a",
                "b",
                "c",
                "d",
                "e",
                "f",
                "g",
                "tile",
                "stride",
                "unit",
            ]
        ]
        + [(name, P) for name in ["x", "y", "m", "r", "out", "scratch", "second"]]
        + [(name, S) for name in ["i", "j", "o", "h", "mid", "batch"]]
    )


def _chain_operands(tensors, output, path, variable):
    # Recognize L[bra,link,ket], W[link,bra,ket,link], R[bra,link,ket].
    end = len(tensors) - 1
    if variable is None or not 2 <= end <= 4:
        return None
    vector = tensors[variable][0]
    spectators = tuple(k for k in output if k in vector)
    if len(vector) != end + len(spectators) or len(vector) != len(output):
        return None
    # Both domains require the same batch-major permutation.
    if any((x in spectators or y in spectators) and x != y
           for x, y in zip(vector, output)):
        return None
    if any(k in spectators for axes, t in tensors if t is not None for k in axes):
        return None
    constants = {axis: (axes, t) for axes, t in tensors if t is not None
                 for axis in axes if axis in output}
    ordered = []
    link = None
    active = [(x, y) for x, y in zip(output, vector) if x not in spectators]
    for i, (bra, ket) in enumerate(active):
        axes, t = constants[bra]
        if ket not in axes or (i and link not in axes):
            return None
        rest = set(axes) - {bra, ket}
        if i:
            rest.discard(link)
        if len(rest) != int(i < end - 1) or rest.intersection(output + vector):
            return None
        if i == end - 1:
            desired = (bra, link, ket)
        else:
            nxt = rest.pop()
            desired = (link, bra, ket, nxt) if i else (bra, nxt, ket)
            link = nxt
        if len(axes) != len(desired):
            return None
        ordered.append(t.transpose(tuple(axes.index(k) for k in desired)))
    return ordered, spectators, vector, output


def _chain_job(plan, dtype, own):
    tensors, spectators, _, _ = plan._chain
    batch = math.prod(plan._dims[k] for k in spectators)
    left, *sites, right = tensors
    n, a, b = left.shape
    g, f, d = right.shape
    i = j = o = h = mid = 1
    if sites:
        _, o, i, mid = sites[0].shape
    if len(sites) == 2:
        _, h, j, _ = sites[1].shape
    c, e = i * j, o * h
    workers = plan._pool.workers
    tile = min(16, n)
    if (
        max(batch, tile * a, tile * e, a * c, e * f, c * d, f * d, o * mid, mid * j, j * d)
        >= 2**31
    ):
        return None
    width = (
        max(a * c, e * f) + o * mid * j
        if len(sites) == 2
        else a * c + (e * f if sites else 0)
    )
    stride = (width * d * tile * dtype.itemsize + 63) // 64 * 64
    if stride * workers >= 2**63:
        raise OverflowError("chain workspace extent")

    def packed(t):
        return own(np.require(t, dtype, ["C", "A", "E"]))

    scratch = own(np.empty(workers * stride, np.uint8))
    matrices = [packed(w.transpose(1, 3, 0, 2)) for w in sites] + [None, None]
    return _Chain(
        n,
        a,
        b,
        c,
        d,
        e,
        f,
        g,
        tile,
        stride,
        dtype.itemsize,
        packed(left),
        None,
        matrices[0],
        packed(right.transpose(1, 2, 0)),
        None,
        scratch,
        matrices[1],
        i,
        j,
        o,
        h,
        mid,
        batch,
    )
