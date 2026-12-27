"""Optional Linux LP64 OpenBLAS accelerator, one pool per solve."""

import atexit
import ctypes as ct
import os
import sys
import weakref
from collections import Counter
from contextlib import nullcontext
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path
from threading import Lock

import numpy as np
import scipy.linalg  # noqa: F401 -- load SciPy BLAS before probing
from threadpoolctl import threadpool_info

P, S = ct.c_void_p, ct.c_size_t


def _load():
    for suffix in dict.fromkeys((".so", *EXTENSION_SUFFIXES)):
        path = Path(__file__).with_name("librenocore" + suffix)
        if path.is_file():
            return ct.CDLL(str(path))
    raise ImportError("missing RenoCore shared library; install the compiled wheel")


_lib = _load()
_lib.cpu_set_size.argtypes = []
_lib.cpu_set_size.restype = ct.c_int
_lib.create_pool.argtypes = [S, P, P, ct.POINTER(ct.c_int), ct.c_uint64]
_lib.probe_pool.argtypes = [P, S, ct.POINTER(ct.c_double), ct.POINTER(ct.c_double)]
_lib.probe_pool.restype = None
_lib.create_pool.restype = P
_lib.release_pool.argtypes = [P]
_lib.release_pool.restype = None
_lib.park_pool.argtypes = [P]
_lib.park_pool.restype = None
_lib.execute_job.argtypes = [P, ct.POINTER(S)] + [P] * 7
_lib.execute_job.restype = ct.c_int
if hasattr(_lib, "execute_batch"):
    _lib.execute_batch.argtypes = _lib.execute_job.argtypes + [S]
    _lib.execute_batch.restype = ct.c_int


def _check_lp64(desc):
    if (
        not desc.startswith("OpenBLAS ")
        or "USE64BITINT" in desc
        or ct.sizeof(S) != 8
        or ct.sizeof(ct.c_int) != 4
    ):
        raise RuntimeError("LP64 required: " + desc)


_BLAS_HINT = (
    "Set OPENBLAS_NUM_THREADS=1 before starting Python or use "
    "threadpoolctl.threadpool_limits(1, user_api='blas')"
)


def _bind(entry):
    path = os.path.realpath(entry["filepath"])
    blas = ct.CDLL(path, mode=os.RTLD_NOLOAD | os.RTLD_LOCAL)
    # Bind only standard or SciPy-prefixed LP64 symbols.
    prefix = "scipy_" if hasattr(blas, "scipy_openblas_get_config") else ""
    config = getattr(blas, prefix + "openblas_get_config")
    config.argtypes, config.restype = [], ct.c_char_p
    desc = config().decode()
    _check_lp64(desc)
    if entry["num_threads"] != 1:
        raise RuntimeError(_BLAS_HINT)
    if entry["threading_layer"] != "pthreads":
        raise RuntimeError("requires single-threaded pthreads OpenBLAS")
    # Reject symbols resolved by dlsym through dependencies.
    maps = []
    for line in Path("/proc/self/maps").read_text().splitlines():
        parts = line.split(None, 5)
        if len(parts) == 6 and parts[5] == path:
            maps.append(line)
    if sum(int(line.split()[2], 16) == 0 for line in maps) != 1:
        raise RuntimeError("expected one mapped instance of " + path)
    ranges = [
        tuple(int(x, 16) for x in line.split()[0].split("-"))
        for line in maps
        if "x" in line.split()[1]
    ]
    symbols = {}
    for name in ("openblas_get_config", "cblas_dgemm", "cblas_zgemm"):
        func = getattr(blas, prefix + name)
        addr = ct.cast(func, P).value
        if not any(lo <= addr < hi for lo, hi in ranges):
            raise RuntimeError("unexpected symbol owner: " + name)
        symbols[name] = hex(addr)
        setattr(blas, name, func)
    # LAPACK is optional for contraction-only pools.
    stev = getattr(blas, prefix + "dstev_", None)
    if stev and any(lo <= ct.cast(stev, P).value < hi for lo, hi in ranges):
        blas._stev = stev
    else:
        blas._stev = None
    return blas, {
        "symbols": symbols,
        "config": desc,
        "maps": maps,
        "blas": [entry],
        "abi": "LP64",
    }


def probe():
    """Return the unique supported OpenBLAS handle and diagnostics, or raise."""
    found = []
    errors = []
    multithreaded = False
    for entry in threadpool_info():
        if entry["internal_api"] != "openblas":
            continue
        try:
            multithreaded |= entry["num_threads"] != 1
            found.append(_bind(entry))
        except (AttributeError, OSError, RuntimeError) as exc:
            errors.append(str(exc))
    if not found and multithreaded and _BLAS_HINT not in errors:
        errors.append(_BLAS_HINT)
    if len(found) != 1:
        raise RuntimeError(
            f"Expected one compatible LP64 pthreads OpenBLAS, found {len(found)}: {errors}"
        )
    return found[0]


def is_available():
    """Whether the current BLAS configuration supports native dispatch."""
    try:
        probe()
    except RuntimeError:
        return False
    return True


def _finalize_pool(handle, pid):
    if os.getpid() == pid:
        _lib.release_pool(handle)


def _drain_jax():
    module = sys.modules.get("renocore.jax")
    drain = getattr(module, "_drain_cpu", None)
    if drain is not None:
        drain()


class Pool:
    supports_batch = hasattr(_lib, "execute_batch")

    def __init__(self, workers, *, cpus=None, pin=None, spin_ns=75_000):
        if type(workers) != int or not 1 <= workers <= 256:
            raise ValueError("workers")
        if type(spin_ns) != int or not 0 <= spin_ns <= 5_000_000:
            raise ValueError("spin_ns")
        if pin is None:
            pin = cpus is not None or os.environ.get("RENOCORE_PIN") != "0"
        if type(pin) is not bool or (not pin and cpus is not None):
            raise ValueError("pin must be boolean and explicit cpus require pinning")
        self.pin = pin
        affinity = None if pin else (ct.c_int * 1)(-2)
        if cpus is not None:
            cpus = tuple(cpus)
            allowed = os.sched_getaffinity(0)
            limit = _lib.cpu_set_size()
            if (
                len(cpus) != workers
                or any(
                    type(i) != int or not 0 <= i < limit or i not in allowed
                    for i in cpus
                )
                or len(set(cpus)) != workers
            ):
                raise ValueError("cpus")
            affinity = (ct.c_int * workers)(*cpus)
        self.cpus = cpus
        self.spin_ns = spin_ns
        self.workers = workers
        self.calls = Counter()
        self.tiles = Counter()
        self.lock = Lock()
        self.pid = os.getpid()
        self.blas, self.info = probe()
        self._scratch = np.empty(0, dtype=np.uint8)
        self._basis = np.empty(0, dtype=np.complex128)
        self.handle = _lib.create_pool(
            workers,
            self.blas.cblas_dgemm,
            self.blas.cblas_zgemm,
            affinity,
            spin_ns,
        )
        if not self.handle:
            raise RuntimeError("pool creation failed")
        self._finalize = weakref.finalize(self, _finalize_pool, self.handle, self.pid)

    def __copy__(self):
        raise TypeError("native pool cannot be copied")

    def __deepcopy__(self, memo):
        raise TypeError("native pool cannot be copied")

    def __enter__(self):
        self._check()
        return self

    def __exit__(self, *exc):
        self.close()

    def _check(self):
        if os.getpid() != self.pid:
            raise RuntimeError("pool cannot cross fork")

    def probe(self, repeats=100):
        """Measure pool round-trip and barrier latency in microseconds."""
        self._check()
        if type(repeats) != int or not 1 <= repeats <= 1_000_000:
            raise ValueError("repeats")
        dispatch, barrier = ct.c_double(), ct.c_double()
        with self.lock:
            if not self.handle:
                raise RuntimeError("closed pool")
            _lib.probe_pool(self.handle, repeats, ct.byref(dispatch), ct.byref(barrier))
        return {"dispatch_us": dispatch.value, "barrier_us": barrier.value}

    def park(self):
        """Release CPUs before threaded SVD."""
        self._check()
        with self.lock:
            if not self.handle:
                raise RuntimeError("closed pool")
            _lib.park_pool(self.handle)

    def close(self):
        self._check()
        with self.lock:
            if self.handle:
                try:
                    _drain_jax()
                finally:
                    self.handle = None
                    self._finalize()
                    self._scratch = None
                    self._basis = None

    def plan(self, operands, labels, output, path, *, variable=None):
        """Compile an opt_einsum pair path, optionally leaving one tensor unbound."""
        from ._plan import Plan

        return Plan(self, operands, labels, output, path, variable=variable)

    def gemm(self, a, b):
        """Row-blocked matrix product on this pool."""
        from ._plan import gemm

        return gemm(self, a, b)

    def bond(self, left, center, right):
        """0-site action L[a,b,c] C[c,k] R[l,b,k] -> Y[a,l]."""
        return self.plan(
            [left, right, center],
            ["abc", "lbk", "ck"],
            "al",
            [(0, 2), (0, 1)],
            variable=2,
        )(center)

    def contract(
        self,
        x,
        y,
        m,
        r,
        c,
        d,
        e,
        f,
        route="direct",
        plan=None,
        split=None,
        *,
        batch=None,
    ):
        """x[n,a,b] y[b,c*d] m[e*f,a*c] r[f*d,g] -> [n,e,g], batching y and output."""
        self._check()
        extra = () if batch is None else (batch,)
        if extra and (type(batch) != int or not 0 < batch < 2**31):
            raise ValueError("invalid batch")
        n, a, b = x.shape
        g = r.shape[1]
        if any(type(i) != int or not 0 < i < 2**31 for i in (n, a, b, c, d, e, f, g)):
            raise ValueError("invalid dimensions")
        second = None
        i = j = o = h = mid = 1
        shape = (e * f, a * c)
        if split is not None:
            second, i, j, o, h, mid = split
            if any(type(t) != int or not 0 < t < 2**31 for t in (i, j, o, h, mid)):
                raise ValueError("split")
            shape = (o * mid, a * i)
            if (
                c != i * j
                or e != o * h
                or second.shape != (h * f, mid * j)
                or second.dtype != x.dtype
            ):
                raise ValueError("split factors")
            if max(o * mid * j, mid * j, o * mid) >= 2**31:
                raise OverflowError("LP64 split")
        if y.shape != extra + (b, c * d) or m.shape != shape or r.shape != (f * d, g):
            raise ValueError("incompatible factors")
        if x.dtype not in (np.dtype("float64"), np.dtype("complex128")) or any(
            t.dtype != x.dtype for t in (y, m, r)
        ):
            raise TypeError("uniform native FP64 or complex128 required")
        tile = min(32, (n + self.workers - 1) // self.workers)
        lanes = self.workers
        if plan is not None:
            tile, lanes = plan.tile, plan.lanes
            if (
                type(lanes) != int
                or type(tile) != int
                or not 1 <= lanes <= self.workers
                or not 1 <= tile <= n
            ):
                raise ValueError("plan")
        u = x.itemsize
        stride = (
            (
                (a * c + e * f if second is None else max(a * c, e * f) + o * mid * j)
                * d
                * tile
                * u
                + 63
            )
            // 64
            * 64
        )
        if (
            max(tile * a, tile * e, a * c, e * f, c * d, f * d) >= 2**31
            or max(
                stride * self.workers + 63,
                (batch or 1) * n * e * g * u,
                n * a * b * u,
                (batch or 1) * b * c * d * u,
                e * f * a * c * u,
                f * d * g * u,
            )
            >= 2**63
        ):
            raise OverflowError("LP64 GEMM or buffer extent")
        desc = (S * 17)(n, a, b, c, d, e, f, g, tile, stride, u, lanes, i, j, o, h, mid)
        with self.lock:
            if not self.handle:
                raise RuntimeError("closed pool")
            if any(
                np.may_share_memory(t, self._scratch)
                for t in (x, y, m, r, second)
                if t is not None
            ):
                raise ValueError("workspace alias")
            if second is not None:
                second = np.require(second, requirements=["C", "A", "E"])
            arrays = [
                np.require(np.ascontiguousarray(t), requirements=["A", "E"])
                for t in (x, y, m, r)
            ]
            out = np.empty(extra + (n, e, g), dtype=x.dtype)
            needed = stride * lanes
            if self._scratch.size < needed:
                raw = np.empty(needed + 63, dtype=np.uint8)
                offset = (-raw.ctypes.data) % 64
                self._scratch = raw[offset : offset + needed]
            args = [t.ctypes.data for t in (*arrays, out, self._scratch)]
            execute = _lib.execute_batch if extra else _lib.execute_job
            status = execute(
                self.handle,
                desc,
                *args,
                None if second is None else second.ctypes.data,
                *extra,
            )
            if status:
                raise ValueError(status)
            self.calls[route] += 1
            self.tiles[
                f"{route}/{tile}/{min(lanes, (batch or 1) * ((n + tile - 1) // tile))}"
            ] += 1
        return out


D = ct.c_double
_lib.execute_vector.argtypes = (
    [P] + [S] * 6 + [D] + [P] * 6 + [ct.POINTER(D), P, P, P, D]
)
_lib.execute_vector.restype = ct.c_int


class CVectors:
    def __init__(
        self,
        pool,
        diagonal,
        guesses,
        nroots,
        *,
        vector_steps=None,
        max_workers=None,
        jacobi_cutoff=None,
    ):
        if jacobi_cutoff is not None:
            if isinstance(jacobi_cutoff, (bool, np.bool_)):
                raise ValueError("jacobi_cutoff")
            jacobi_cutoff = float(jacobi_cutoff)
            if not np.isfinite(jacobi_cutoff) or jacobi_cutoff <= 0:
                raise ValueError("jacobi_cutoff")
        self._cutoff = jacobi_cutoff
        self.pool = pool
        self.dtype = np.result_type(diagonal, *guesses)
        self.diagonal = np.ascontiguousarray(diagonal, dtype=self.dtype)
        self.n = diagonal.size
        self.nroots = nroots
        if max_workers is not None and (type(max_workers) != int or max_workers < 1):
            raise ValueError("max_workers")
        if vector_steps is None:
            # Worker budget scales with the square root of vector bytes.
            vector_steps = (
                (8192 * 4**i, 2 << i) for i in range(pool.workers.bit_length())
            )
        previous, width = -1, 1
        for threshold, count in vector_steps:
            if (
                type(threshold) != int
                or threshold <= previous
                or type(count) != int
                or count < 1
            ):
                raise ValueError("vector_steps")
            if self.n * self.dtype.itemsize >= threshold:
                width = count
            previous = threshold
        self.lanes = min(pool.workers, max_workers or pool.workers, self.n, width)
        self.fused = True

    def thread_limit(self):
        return nullcontext()

    def prepare(self, capacity, limit_bytes):
        n = self.n
        if (
            self.dtype not in (np.float64, np.complex128)
            or self.diagonal.shape != (n,)
            or not 1 <= self.lanes <= min(n, self.pool.workers)
            or not 1 <= self.nroots <= capacity
        ):
            return False
        self._stripes = (
            self.lanes if self._cutoff is None else max(self.lanes, min(n, 64))
        )
        elements = n * (2 * capacity + 3 * self.nroots + 1) + self._stripes * (
            capacity + 2
        )
        if elements * self.dtype.itemsize + 8 * self.nroots > limit_bytes:
            return False
        self.capacity = capacity
        self.basis = np.empty((capacity, n), self.dtype)
        self.products = np.empty_like(self.basis)
        self.partial = np.empty((self._stripes, capacity + 2), self.dtype)
        self.norms = np.empty(self.nroots, np.float64)
        self.x, self.ax, self.res = np.empty((3, self.nroots, n), self.dtype)
        return True

    def supports_products(self, products):
        return all(
            isinstance(a, np.ndarray)
            and a.shape == (self.n,)
            and a.dtype in (np.float64, np.complex128)
            and np.can_cast(a.dtype, self.dtype)
            for a in products
        )

    def _call(
        self,
        kind,
        x,
        y=None,
        z=None,
        w=None,
        v=None,
        k=1,
        roots=1,
        s=0.0,
        energies=None,
        lindep=0.0,
    ):
        if (
            not 1 <= k <= self.capacity
            or not 1 <= roots <= self.nroots
            or not 1 <= kind <= 11
        ):
            raise ValueError("extent")
        n = self.n
        required = {
            1: (n, n, n, n, 0),
            2: (n, k * n, 0, 0, 0),
            3: (k * n, k * n, n * roots, n * roots, k * roots),
            4: (n, n, n, 0, 0),
            5: (n, n, 0, 0, 0),
            6: (n, k * n, 0, 0, 0),
            7: (n, 0, 0, 0, 0),
            8: (n, 0, n, 0, 0),
            9: (n, n, n, k * n, 0),
            10: (k * n, k * n, n * roots, n * roots, k * roots),
            11: (n, n, k * n, 0, 0),
        }
        scratch_rows = k + 2 if kind == 11 else roots if kind == 10 else k
        extra = (None, None, None)
        stripes = self.lanes
        if kind in (5, 11) and self._cutoff is not None:
            # With no roots array, these jobs pass the cutoff by reference.
            extra = (None, ct.byref(D(self._cutoff)), None)
            stripes = min(n, 64)
        if kind == 10:
            energies = np.require(energies, dtype=np.float64, requirements=["C", "A"])
            if (
                energies.shape != (roots,)
                or self.res.shape != (self.nroots, n)
                or self.res.dtype != self.dtype
                or self.norms.shape != (self.nroots,)
                or self.norms.dtype != np.float64
                or any(
                    not (a.flags.aligned and a.flags.c_contiguous and a.flags.writeable)
                    for a in (self.res, self.norms)
                )
            ):
                raise ValueError("incompatible residual buffers")
            extra = (self.res.ctypes.data, energies.ctypes.data, self.norms.ctypes.data)
        args = []
        # Mask bits index x,y,z,w,v. Trial and MGS read the basis.
        writes = (0, 12, 0, 12, 4, 1, 1, 1, 4, 12, 12, 1)[kind]
        for index, (a, size) in enumerate(
            zip(
                (x, y, z, w, v, self.partial),
                (*required[kind], stripes * scratch_rows),
            )
        ):
            if not size:
                args.append(x.ctypes.data)
                continue
            if (
                type(a) != np.ndarray
                or a.dtype != self.dtype
                or a.size < size
                or not a.flags.c_contiguous
                or not a.flags.aligned
                or ((index == 5 or writes & (1 << index)) and not a.flags.writeable)
            ):
                raise ValueError("incompatible buffer")
            args.append(a.ctypes.data)
        norm = D()
        self.pool._check()
        with self.pool.lock:
            if not self.pool.handle:
                raise RuntimeError("closed pool")
            rc = _lib.execute_vector(
                self.pool.handle,
                kind,
                n,
                k,
                roots,
                self.lanes,
                self.dtype.itemsize,
                s,
                *args,
                ct.byref(norm),
                *extra,
                lindep,
            )
            if rc == -4:
                raise ValueError("invalid Davidson denominator or normalization")
            if rc:
                raise ValueError(rc)
        return norm.value

    def _cast(self, a):
        a = np.asarray(a)
        if not np.can_cast(a.dtype, self.dtype):
            raise TypeError(f"cannot safely cast {a.dtype} to {self.dtype}")
        return np.ascontiguousarray(a, self.dtype)

    def store(self, i, x, y):
        if not 0 <= i < self.capacity:
            raise IndexError(i)
        self._call(
            1,
            self._cast(x),
            self._cast(y),
            self.basis[i],
            self.products[i],
        )
        return self.basis[i], self.products[i]

    def _write_projection(self, h, i):
        row = self.partial.ravel()[: i + 1]
        h[i, :i] = row[:i]
        h[:i, i] = row[:i].conj()
        h[i, i] = row[i].real

    def store_project(self, i, x, y, h):
        if not 0 <= i < min(self.capacity, *h.shape):
            raise IndexError(i)
        self._call(
            9,
            self._cast(x),
            self._cast(y),
            self.basis[i],
            self.products,
            k=i + 1,
        )
        self._write_projection(h, i)
        return self.basis[i], self.products[i]

    def projection(self, h, start, stop):
        if not 0 <= start <= stop <= min(self.capacity, *h.shape):
            raise ValueError("projection")
        for i in range(start, stop):
            k = i + 1
            self._call(2, self.basis[i], self.products, k=k)
            self._write_projection(h, i)

    def rebuild_pair(self, v):
        k, r = v.shape
        self._call(
            3,
            self.basis,
            self.products,
            self.x,
            self.ax,
            self._cast(v),
            k,
            r,
        )
        return self.x[:r], self.ax[:r]

    def rebuild_pair_residual(self, v, energies):
        """Borrowed buffers, overwritten at the next rebuild."""
        k, r = v.shape
        self._call(
            10,
            self.basis,
            self.products,
            self.x,
            self.ax,
            self._cast(v),
            k,
            r,
            energies=energies,
        )
        return self.x[:r], self.ax[:r], self.res[:r], self.norms[:r]

    def precondition_mgs_normalize(self, x, energy, count, lindep):
        return self._call(
            11, x, self.diagonal, self.basis, k=count, s=energy, lindep=lindep
        )

    def make_residual(self, i, energy):
        if not 0 <= i < self.nroots:
            raise IndexError(i)
        return self.res[i], self._call(4, self.x[i], self.ax[i], self.res[i], s=energy)

    def precondition(self, x, energy):
        self._call(5, x, self.diagonal, s=energy)

    def orthogonalize(self, count, trials):
        if count:
            for x in trials:
                self._call(6, x, self.basis, k=count)

    def normalize(self, x, lindep):
        return self._call(7, x, s=lindep)

    def packed_scale(self, src, factor, *, owned=False):
        """Set owned only for a fresh result unshared across columns."""
        if (
            not hasattr(self, "capacity")
            or src.dtype != self.dtype
            or src.shape != (self.n,)
        ):
            return src * factor
        if self.dtype == np.float64 and np.iscomplexobj(factor):
            return src * factor
        if factor == 1:
            return src if owned and src.flags.writeable else src.copy()
        out = np.empty(self.n, self.dtype)
        val = complex(factor)
        self._call(8, np.ascontiguousarray(src), z=out, s=val.real, lindep=val.imag)
        return out


# Graph IDs belong to a pool generation retired on reconfiguration.
_lib.rc_pool_token.argtypes = [P, ct.c_int]
_lib.rc_pool_token.restype = ct.c_uint64
_default_lock = Lock()
_default_pool = None


def _reset_default():
    global _default_pool, _default_lock
    _default_lock = Lock()
    _default_pool = None


os.register_at_fork(after_in_child=_reset_default)


def _pool_token(pool, make_default=False):
    pool._check()
    with pool.lock:
        if not pool.handle:
            raise RuntimeError("closed pool")
        return _lib.rc_pool_token(pool.handle, int(make_default))


def _physical_cpus():
    """One lane per physical core within this thread's allowed CPU set."""
    seen = set()
    for cpu in sorted(os.sched_getaffinity(0)):
        siblings = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
        try:
            key = siblings.read_text().strip()
        except OSError:
            key = cpu
        if key not in seen:
            seen.add(key)
            yield cpu


def _set_default(workers, cpus, spin_ns):
    global _default_pool
    if workers is None:
        if cpus is None:
            physical = tuple(_physical_cpus())[:8]
            workers = len(physical)
            if os.environ.get("RENOCORE_PIN") != "0":
                cpus = physical
        else:
            cpus = tuple(cpus)
            workers = len(cpus)
    new = Pool(workers, cpus=cpus, spin_ns=spin_ns)
    _pool_token(new, True)
    prev, _default_pool = _default_pool, new
    if prev is not None and prev.pid == os.getpid():
        prev.close()
    return new


def configure_default_pool(workers=None, *, cpus=None, spin_ns=75_000):
    """Configure the shared pool before tracing graphs."""
    with _default_lock:
        return _set_default(workers, cpus, spin_ns)


def get_default_pool():
    """Get or create the shared pool."""
    with _default_lock:
        if (_default_pool is None or _default_pool.pid != os.getpid()
                or not _default_pool.handle):
            return _set_default(None, None, 75_000)
        _default_pool._check()
        return _default_pool


def _close_default():
    if _default_pool is not None and _default_pool.pid == os.getpid():
        _default_pool.close()


atexit.register(_close_default)
