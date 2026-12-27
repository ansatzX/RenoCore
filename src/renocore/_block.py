"""Pinned CPU kernels for packed block matrices. Offsets count elements."""

from __future__ import annotations

import ctypes as ct
import operator
import weakref
from dataclasses import dataclass

import numpy as np

from ._binding import P, S, _lib


@dataclass(frozen=True)
class BlockTerm:
    """Accumulate alpha op(L)[m,k] X[k,l] op(R)[l,n] into Y[m,n]."""

    # Flat offsets count elements. Leading dimensions default to row widths.
    # None denotes identity. N/T/C/K select plain, transpose, adjoint or conjugate.

    m: int
    n: int
    k: int
    l: int
    x: int
    y: int
    left: int | None
    right: int | None
    alpha: complex = 1
    op_l: str = "N"
    op_r: str = "N"
    ldx: int = 0
    ldy: int = 0
    ldl: int = 0
    ldr: int = 0


_lib.execute_block_tape.argtypes = [P] * 7 + [S]
_lib.execute_block_tape.restype = ct.c_int
_lib.record_block_table.argtypes = [S, P, P, S, S, S, P]
_lib.record_block_table.restype = P
_lib.free_block_program.argtypes = [P]
_lib.free_block_program.restype = None


def _index(value, minimum=0, limit=2**31):
    if isinstance(value, (bool, np.bool_)):
        raise TypeError("integer extent required")
    value = operator.index(value)
    if not minimum <= value < limit:
        raise ValueError("invalid block extent or offset")
    return value


def _span(start, rows, cols, ld):
    start = _index(start, limit=2**59)
    ld = _index(ld) or cols
    stop = start + (rows - 1) * ld + cols
    if ld < cols or stop >= 2**59:
        raise ValueError("invalid leading dimension or span")
    return start, ld, stop


def _oper(op):
    if op not in ("N", "T", "C", "K"):
        raise ValueError("invalid transpose")
    return {"N": 111, "T": 112, "C": 113, "K": 114}[op]


def _ptr(a, size, dtype, output=False):
    if not size and a is None:
        return None
    if (
        type(a) is not np.ndarray
        or a.dtype != dtype
        or a.ndim != 1
        or a.size < size
        or not a.flags.c_contiguous
        or not a.flags.aligned
        or (output and not a.flags.writeable)
    ):
        raise ValueError("expected a compatible flat contiguous buffer")
    return a.ctypes.data


def _disjoint(outputs, inputs):
    for i, a in enumerate(outputs):
        for b in (*outputs[:i], *inputs):
            if b is not None and np.shares_memory(a, b):
                raise ValueError("overlapping block buffers")


def _rows(terms, dtype):
    """Expand list terms to native descriptors, including identity factors."""
    rows, alpha = [], []
    for item in terms:
        t = item if isinstance(item, BlockTerm) else BlockTerm(*item)
        m, n, k, l = (_index(v, 1) for v in (t.m, t.n, t.k, t.l))
        tl, tr = _oper(t.op_l), _oper(t.op_r)
        x, ldx, _ = _span(t.x, k, l, t.ldx)
        y, ldy, _ = _span(t.y, m, n, t.ldy)
        left = right = -1
        ldl = ldr = 0
        if t.left is not None:
            left, ldl, _ = _span(
                t.left, *((m, k) if tl in (111, 114) else (k, m)), t.ldl
            )
        if t.right is not None:
            right, ldr, _ = _span(
                t.right, *((l, n) if tr in (111, 114) else (n, l)), t.ldr
            )
        a = complex(t.alpha)
        if dtype.itemsize == 8 and a.imag:
            raise ValueError("invalid alpha")
        rows.append(
            (m, n, k, l, x, y, left, right, tl - 111, tr - 111, ldx, ldy, ldl, ldr)
        )
        alpha.append(a.real if dtype.itemsize == 8 else a)
    return np.array(rows, dtype=np.int64).reshape(-1, 14), np.array(alpha, dtype=dtype)


class CBlockTape:
    """Two-stage operator with optional explicit output span y_size."""

    def __init__(self, pool, terms, dtype=np.float64, *, y_size=None):
        pool._check()
        dtype = np.dtype(dtype)
        if dtype not in (np.float64, np.complex128):
            raise TypeError("expected float64 or complex128")
        self._record(pool, *_rows(terms, dtype), y_size)

    def _record(self, pool, table, alpha, y_size):
        self._pool = pool
        self._dtype = alpha.dtype
        self._program = None
        sizes = (S * 7)()
        if len(table):
            ptr = _lib.record_block_table(
                len(table),
                table.ctypes.data,
                alpha.ctypes.data,
                alpha.itemsize,
                table.shape[1],
                pool.workers,
                sizes,
            )
            if not ptr:
                raise ValueError("invalid or unallocatable block descriptor table")
            self._program = P(ptr)
            weakref.finalize(self._program, _lib.free_block_program, ptr)
        elif y_size is None:
            raise ValueError("empty tape requires y_size")
        self._clear = 0
        if y_size is not None:
            sizes[1] = _index(y_size, max(1, sizes[1]), 2**59)
            self._clear = sizes[1]
        elif table.shape[1] == 10:
            self._clear = sizes[1]
        self._sizes = tuple(sizes[:5])
        self._shared = sizes[5]
        self._stripes = sizes[6]
        self._work = np.empty(sizes[4], dtype=self._dtype)

    @property
    def shared_products(self):
        """Number of X @ op(R) products shared among terms or output stripes."""
        return self._shared

    @property
    def output_stripes(self):
        """Number of independently scheduled output stripes."""
        return self._stripes

    @classmethod
    def from_array(cls, pool, table, alpha, *, y_size=None):
        """Compile packed terms from an int64 array with ten columns."""
        # Columns are m, n, k, l, x, y, left, right and two op flags (0..3 = N,T,C,K).
        # Use aligned C-order arrays and float64 or complex128 alpha.
        pool._check()
        if (
            type(table) is not np.ndarray
            or table.ndim != 2
            or table.shape[1] != 10
            or table.dtype != np.int64
            or not table.flags.c_contiguous
            or not table.flags.aligned
        ):
            raise ValueError("invalid block descriptor table")
        count = len(table)
        if type(alpha) is not np.ndarray or alpha.dtype not in (
            np.float64,
            np.complex128,
        ):
            raise ValueError("invalid coefficient type")
        _ptr(alpha, count, alpha.dtype)
        if len(alpha) != count:
            raise ValueError("invalid coefficient count")
        self = cls.__new__(cls)
        self._record(pool, table, alpha, y_size)
        return self

    @property
    def sizes(self):
        """Minimum lengths of X, Y, L, R and the internal workspace."""
        return self._sizes

    @property
    def workspace_bytes(self):
        return self._work.nbytes

    def run(self, x, y, left=None, right=None, *, accumulate=False):
        """Rebind buffers and overwrite Y unless accumulate=True."""
        if type(accumulate) is not bool:
            raise TypeError("accumulate")
        pool = self._pool
        pool._check()
        arrays = (x, y, left, right, self._work)
        ptrs = [
            _ptr(a, size, self._dtype, i in (1, 4))
            for i, (a, size) in enumerate(zip(arrays, self._sizes))
        ]
        _disjoint((y, self._work), (x, left, right))
        with pool.lock:
            if not pool.handle:
                raise RuntimeError("closed pool")
            if self._clear and not accumulate:
                y[: self._clear].fill(0)
            if self._program is None:
                return y
            rc = _lib.execute_block_tape(
                pool.handle,
                self._program,
                *ptrs,
                accumulate,
            )
        if rc == -7:
            raise RuntimeError("pool cannot cross fork")
        if rc:
            raise ValueError(rc)
        return y

    __call__ = run


class _Factor(ct.Structure):
    _fields_ = [(name, S) for name in ("a", "u", "s", "vt")] + [
        ("m", ct.c_int),
        ("n", ct.c_int),
    ]


_lib.record_factors.argtypes = [ct.c_int, P, S, P, P, P, P]
_lib.record_factors.restype = ct.c_int
_lib.block_workspace.argtypes = [ct.c_int, P, ct.c_int, ct.c_int]
_lib.block_workspace.restype = ct.c_int
_lib.execute_block_lapack.argtypes = [P, ct.c_int, P, P, S, S, ct.c_int, S, S] + [P] * 8
_lib.execute_block_lapack.restype = ct.c_int


def _lapack(pool, driver):
    # LAPACK symbols must belong to the selected LP64 library.
    prefix = "scipy_" if hasattr(pool.blas, "scipy_openblas_get_config") else ""
    routine = getattr(pool.blas, prefix + driver + "_", None)
    if routine is not None:
        address = ct.cast(routine, P).value
        for line in pool.info["maps"]:
            region, flags = line.split()[:2]
            lo, hi = (int(v, 16) for v in region.split("-"))
            if "x" in flags and lo <= address < hi:
                return routine
    raise NotImplementedError("resident LP64 LAPACK unavailable: " + driver)


class CBlockLapack:
    """Compute thin SVD or Hermitian eigenpairs without modifying packed input."""

    # C-order blocks retain input order. SVD returns U, S, VT.
    # Eigensolvers use the upper triangle and return ascending values and column vectors.

    def __init__(self, pool, shapes, driver="gesdd"):
        pool._check()
        self._pool = pool
        if driver in ("gesdd", "gesvd", "syev"):
            driver = "d" + driver
        self._kind = ("dgesdd", "dgesvd", "dsyev", "zgesdd", "zheev").index(driver)
        self._eigen = self._kind in (2, 4)
        dtype = np.complex128 if self._kind >= 3 else np.float64
        self._types = (
            (dtype, np.float64, dtype)
            if self._eigen
            else (dtype, dtype, np.float64, dtype)
        )
        if isinstance(shapes, np.ndarray):
            if (
                type(shapes) is not np.ndarray
                or shapes.dtype != np.int64
                or shapes.ndim != 2
                or shapes.shape[1] != 2
                or not shapes.flags.c_contiguous
                or not shapes.flags.aligned
            ):
                raise ValueError("expected a contiguous (count, 2) int64 shape table")
        else:
            shapes = np.asarray(
                [(_index(m, 1), _index(n, 1)) for m, n in shapes], dtype=np.int64
            )
        if not len(shapes):
            raise ValueError("empty block list")
        self._ops = (_Factor * len(shapes))()
        sizes = (S * 8)()
        with pool.lock:
            if not pool.handle:
                raise RuntimeError("closed pool")
            if not hasattr(pool, "_factor_cache"):
                pool._factor_cache = {}
            if driver not in pool._factor_cache:
                pool._factor_cache[driver] = (
                    _lapack(pool, driver),
                    (ct.c_int * (1024 * 3))(),
                )
            self._routine, memo = pool._factor_cache[driver]
            rc = _lib.record_factors(
                self._kind,
                self._routine,
                len(shapes),
                shapes.ctypes.data,
                self._ops,
                memo,
                sizes,
            )
        if rc == -1:
            raise ValueError("invalid block dimensions")
        if rc == -2:
            raise OverflowError("LP64 block size")
        if rc:
            raise RuntimeError("LAPACK workspace query failed")
        a, u, s, vt, self._matrix, self._lwork, self._integers, self._reals = sizes
        self._sizes = (a, s, u) if self._eigen else (a, u, s, vt)
        count = min(pool.workers, len(shapes))
        self._rwork = np.empty(count * self._reals)
        self._scratch = np.empty(count * (self._matrix + self._lwork), dtype)
        self._iwork = np.empty(count * self._integers, np.int32)
        self._status = np.empty(len(shapes), np.int32)

    @property
    def sizes(self):
        return self._sizes

    @property
    def workspace_bytes(self):
        return (
            self._scratch.nbytes
            + self._iwork.nbytes
            + self._rwork.nbytes
            + self._status.nbytes
        )

    def run(self, a, *outputs):
        """Supply all output buffers for reuse or none for allocation."""
        pool = self._pool
        pool._check()
        if not outputs:
            outputs = tuple(
                np.empty(n, dt) for n, dt in zip(self._sizes[1:], self._types[1:])
            )
        if len(outputs) + 1 != len(self._sizes):
            raise ValueError("wrong number of output buffers")
        ptrs = [
            _ptr(b, n, self._types[i], i > 0)
            for i, (b, n) in enumerate(zip((a, *outputs), self._sizes))
        ]
        _disjoint(
            (*outputs, self._scratch, self._iwork, self._rwork, self._status), (a,)
        )
        if self._eigen:
            ptrs = [ptrs[0], ptrs[2], ptrs[1], ptrs[2]]
        with pool.lock:
            if not pool.handle:
                raise RuntimeError("closed pool")
            rc = _lib.execute_block_lapack(
                pool.handle,
                self._kind,
                self._routine,
                self._ops,
                len(self._ops),
                self._matrix,
                self._lwork,
                self._integers,
                self._reals,
                *ptrs,
                self._scratch.ctypes.data,
                self._iwork.ctypes.data,
                self._rwork.ctypes.data,
                self._status.ctypes.data,
            )
            if rc == -7:
                raise RuntimeError("pool cannot cross fork")
            if rc:
                raise ValueError(rc)
            if self._status.any():
                i = int(np.flatnonzero(self._status)[0])
                index = sum(op.a < self._ops[i].a for op in self._ops)
                if self._status[i] == np.iinfo(np.int32).min:
                    raise np.linalg.LinAlgError(f"block {index} failed, non-finite input")
                raise np.linalg.LinAlgError(
                    f"block {index} failed, info={self._status[i]}"
                )
        return outputs

    __call__ = run
