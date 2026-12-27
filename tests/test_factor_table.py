import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from renocore import CBlockLapack, Pool


@pytest.mark.parametrize("driver", ["dgesdd", "dgesvd", "zgesdd", "dsyev", "zheev"])
def test_factor_table(driver):
    complex_ = driver.startswith("z")
    eig = driver.endswith("ev")
    rng = np.random.default_rng(66)
    dims = np.array([[3, 3], [9, 9], [1, 1]], np.int64)
    if not eig:
        dims[:, 1] = (4, 8, 3)
    a = rng.normal(size=np.prod(dims, axis=1).sum())
    if complex_:
        a = a + 1j * rng.normal(size=a.size)
    with Pool(min(8, len(os.sched_getaffinity(0)))) as pool:
        cold = CBlockLapack(pool, dims, driver)
        expected = cold(a)
        with ThreadPoolExecutor(3) as executor:
            plans = list(
                executor.map(lambda _: CBlockLapack(pool, dims, driver), range(8))
            )
        dims[:] = 0
        for p in plans:
            for x, y in zip(expected, p(a)):
                assert x.tobytes() == y.tobytes()
        with pytest.raises(ValueError):
            CBlockLapack(pool, dims, driver)
        with pytest.raises(OverflowError):
            CBlockLapack(pool, np.array([[2**30, 2**30]], np.int64), driver)
        a[-1] = np.nan
        with pytest.raises(np.linalg.LinAlgError, match="block 2"):
            cold(a)


def test_factor_table_validation():
    with Pool(1) as pool:
        for dims in (
            np.ones((3, 2)),
            np.ones((2, 3), np.int64),
            np.ones((2, 4), np.int64)[:, ::2],
            np.empty((0, 2), np.int64),
        ):
            with pytest.raises(ValueError):
                CBlockLapack(pool, dims)
        dims = np.array([[3, 1], [3, 1025], [3, 1]], np.int64)
        p = CBlockLapack(pool, dims, "dgesvd")
        assert np.isfinite(p(np.ones(p.sizes[0]))[1]).all()
