"""Regression test verifying GPU log_resolvent_polish matches exact CPU _log_resolvent to <1e-11."""
from __future__ import annotations

import numpy as np
import pytest
from scipy import sparse

from rheon.arrival import _log_error, _log_resolvent
from rheon.device import DeviceCSR, cuda_array


def test_gpu_log_resolvent_polish_cures_perturbed_cg_residual():
    cp = cuda_array("cuda")
    if cp is None:
        pytest.skip("CuPy CUDA not available")
    from rheon._positive import log_resolvent_polish

    n = 600
    rows, cols, vals = [], [], []
    # High-diameter 1D chain (diameter 599!) with decay = 1/30 so far-end log Green ~ -50!
    for i in range(n):
        nbrs = [j for j in (i - 1, i, i + 1) if 0 <= j < n]
        w = 1.0 / len(nbrs)
        for j in nbrs:
            rows.append(i); cols.append(j); vals.append(w)
    P = sparse.csr_matrix((vals, (rows, cols)), shape=(n, n))
    decay = 1.0 / 30.0
    poles = np.array([0, n - 1, n // 2], dtype=np.int64)
    z_ref = np.column_stack([_log_resolvent(P, int(p), decay) for p in poles])
    # Inject synthetic 1e-3 recursive-residual drift + NaNs on one column
    rng = np.random.default_rng(0)
    z_bad = z_ref + rng.normal(0.0, 1e-3, z_ref.shape)
    z_bad[-50:, 0] = np.nan

    p_gpu = DeviceCSR(cp, P)
    z_pol = log_resolvent_polish(p_gpu, poles, decay, init_z=z_bad)
    assert np.all(np.isfinite(z_pol))
    np.testing.assert_allclose(z_pol, z_ref, rtol=1e-11, atol=1e-11)
    for j, p in enumerate(poles):
        assert _log_error(P, int(p), decay, z_pol[:, j]) <= 1e-10
