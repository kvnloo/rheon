"""A private power pool must not hold an unused stationary-vector-sized block."""
import numpy as np
import pytest
from scipy import sparse

from rheon.device import ColumnPowers, DeviceCSR


@pytest.mark.parametrize("width", [1, 4, 9])
def test_stationary_temporary_released(width):
    cp = pytest.importorskip("cupy")
    if not cp.is_available():
        pytest.skip("CUDA required")
    n = 131072
    with cp.cuda.Stream(non_blocking=True):
        op = DeviceCSR(cp, sparse.eye(n, format="csr"))
        stationary = np.full(n, 1/np.sqrt(n))
        x = np.broadcast_to(np.linspace(-1, 1, n)[:, None], (n, width))
        state = ColumnPowers(op, stationary, x)
        assert state.pool.total_bytes() - state.pool.used_bytes() < stationary.nbytes
        p = state.go(3)
        np.testing.assert_array_equal(p, np.broadcast_to(p[:1], p.shape))
