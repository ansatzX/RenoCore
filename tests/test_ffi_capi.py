"""XLA handlers with a standalone CPU call frame."""

import ctypes as ct
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import numpy as np
import pytest

from renocore import Pool, compile_contract
from renocore._binding import _lib


@pytest.fixture(scope="module")
def ffi(tmp_path_factory):
    src = Path(__file__).resolve().with_name("test_ffi_capi.c")
    so = tmp_path_factory.mktemp("ffi") / "mock.so"
    env = os.environ.copy()
    flags = []
    if "libasan" in env.get("LD_PRELOAD", ""):
        env.pop("LD_PRELOAD")
        flags = ["-fsanitize=address,undefined", "-fno-omit-frame-pointer"]
    subprocess.run(
        [
            "gcc",
            "-std=c11",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-shared",
            "-fPIC",
            *flags,
            "-I",
            src.parents[1] / "src/renocore",
            src,
            "-o",
            so,
        ],
        check=True,
        env=env,
    )
    mock = ct.CDLL(str(so)).mock_call
    mock.argtypes = [
        ct.c_void_p,
        ct.c_uint64,
        ct.c_int,
        ct.c_uint64,
        ct.c_int,
        ct.c_int64,
        ct.c_int,
        ct.c_void_p,
    ]
    mock.restype = ct.c_int

    def call(plan_id, buffers, backward=False, mask=3, fault=0):
        handler = _lib.renocore_xla_backward if backward else _lib.renocore_xla_forward
        dtype = 18 if buffers[0].dtype.kind == "c" else 12
        ptrs = (ct.c_void_p * 6)(*(x.ctypes.data for x in buffers))
        return mock(
            handler, plan_id, backward, mask, fault, len(buffers[0]), dtype, ptrs
        )

    return call


def _buffers(n, dtype, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(6, n, n))
    if dtype == np.complex128:
        x = x + 1j * rng.normal(size=x.shape)
    return x


def _compile(pool, n, dtype=np.float64):
    return compile_contract("ij,jk->ik", [(n, n)] * 2, dtype, pool=pool)


@pytest.mark.parametrize("backward", [False, True])
def test_frame_errors(ffi, backward):
    buf = _buffers(5, np.float64, 87)
    with Pool(1) as pool:
        token = _compile(pool, 5).plan_id
        for fault in [*range(1, 19), *(range(19, 24) if backward else ()), 24]:
            assert ffi(token, buf, backward, fault=fault) == 3, fault
        for fault in (25, 26):
            assert ffi(token, buf, backward, fault=fault) == 0
        for invalid in (0, (1 << 64) - 1):
            assert ffi(invalid, buf, backward) == 3
        if backward:
            assert ffi(token, buf, True, mask=4) == 3
        assert ffi(token, buf, backward) == 0
    assert ffi(token, buf, backward) == 9


@pytest.mark.parametrize("dtype", [np.complex128, np.float64])
def test_parallel_frames(ffi, dtype):
    with Pool(2) as pool, ThreadPoolExecutor(8) as workers:
        sync = Barrier(8, timeout=30)
        token = _compile(pool, 48, dtype).plan_id

        def task(i):
            buf = _buffers(48, dtype, i)
            a, b, dy, y, da, db = buf
            expected = (a @ b, dy @ b.T, a.T @ dy)
            sync.wait()
            for j in range(32):
                if i == 0:
                    _compile(pool, j + 1, dtype).close()
                backward = (i + j) % 2
                mask = (i + j // 2) % 3 + 1
                buf[3:] = 0
                assert ffi(token, buf, backward, mask) == 0
                for x, ref, active in zip(
                    (y, da, db),
                    expected,
                    (not backward, backward and mask & 1, backward and mask & 2),
                ):
                    np.testing.assert_allclose(x, ref if active else 0, atol=1e-13)

        list(workers.map(task, range(8)))


def test_parallel_unregister(ffi):
    with Pool(2) as pool, ThreadPoolExecutor(8) as workers:
        sync = Barrier(8, timeout=30)
        plans = [_compile(pool, n) for n in range(49, 81)]

        def task(i):
            for n, plan in enumerate(plans, 49):
                buf = _buffers(n, np.float64, i + n)
                sync.wait()
                if i == 0:
                    plan.close()
                else:
                    rc = ffi(plan.plan_id, buf, i % 2)
                    assert rc in (0, 3)
                    if not rc:
                        a, b, dy, y, da, db = buf
                        if i % 2:
                            np.testing.assert_allclose(da, dy @ b.T, atol=1e-13)
                            np.testing.assert_allclose(db, a.T @ dy, atol=1e-13)
                        else:
                            np.testing.assert_allclose(y, a @ b, atol=1e-13)
                sync.wait()
                assert ffi(plan.plan_id, buf, i % 2) == 3

        list(workers.map(task, range(8)))


def test_recompile_preserves_unrelated_id(ffi):
    with Pool(1) as pool:
        a = _compile(pool, 2)
        b_id = _compile(pool, 3).plan_id
        a.close()
        assert _compile(pool, 2).plan_id != a.plan_id
        assert ffi(b_id, _buffers(3, np.float64, 0)) == 0


@pytest.mark.parametrize("spin", [0, 1, 75000])
def test_barrier_timeout_and_reuse(spin):
    """Repeat dispatch with sleep, short timeout and spinning."""
    from renocore import Pool
    import math
    pool = Pool(min(4, len(os.sched_getaffinity(0))), spin_ns=spin)
    try:
        for _ in range(8):
            measurements = pool.probe(128)
            assert all(math.isfinite(x) and x > 0 for x in measurements.values())
            pool.park()
    finally:
        pool.close()


def test_parallel_blocks_and_ffi(ffi):
    """Block and FFI calls share worker state."""
    from renocore import BlockTerm, CBlockTape

    n = 32
    with Pool(2) as pool, ThreadPoolExecutor(2) as threads:
        sync = Barrier(2, timeout=15)
        plan = _compile(pool, n)
        tape = CBlockTape(pool, [BlockTerm(n, n, n, n, 0, 0, 0, 0)] * 2)
        a, b, _, _, _, _ = _buffers(n, np.float64, 543)
        expected = 2 * (a @ (a @ b))

        def blocks():
            sync.wait()
            for _ in range(64):
                y = tape(a.ravel(), np.zeros(n * n), a.ravel(), b.ravel())
                np.testing.assert_allclose(y.reshape(n, n), expected, atol=1e-12)

        def frames():
            buf = _buffers(n, np.float64, 391)
            target = buf[0] @ buf[1]
            sync.wait()
            for _ in range(64):
                assert ffi(plan.plan_id, buf) == 0
                np.testing.assert_allclose(buf[3], target, atol=1e-12)

        futures = [threads.submit(fn) for fn in (blocks, frames)]
        for job in futures:
            job.result()


def test_public_c_api():
    import renocore

    assert renocore.__all__ == sorted(set(renocore.__all__))
    assert all(hasattr(renocore, name) for name in renocore.__all__)
    assert (Path(renocore.include_dir()) / "renocore_capi.h").is_file()
    valid = ct.pythonapi["PyCapsule_IsValid"]
    valid.argtypes = (ct.py_object, ct.c_char_p)
    valid.restype = ct.c_int
    assert valid(renocore.get_c_api_capsule(), b"renocore._C_API") == 1
