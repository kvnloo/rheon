"""Permanent regression tests for Rheon v0.9.1 fixes."""
import numpy as np
import pytest

from rheon import Rheon
from rheon.drivers import _DeclaredTotalCounts, resolve_counts_matrix
from rheon.tpt import _hodge_integrate_tangent


def test_declared_total_counts_precedence_over_accidental_integer_or_log1p():
    """Declared obs total_counts must reconstruct exact counts even when S*C/L happens to be integer or log1p(int)."""
    C = np.array(
        [[1, 4, 5], [2, 8, 10], [10, 40, 50], [20, 80, 100]],
        dtype=np.float64,
    )
    L = C.sum(axis=1)  # [10, 20, 100, 200]
    X_norm = 1e4 * C / L[:, None]  # exact integers [[1000, 4000, 5000], ...]
    X_log = np.log1p(X_norm)

    res_log = resolve_counts_matrix(_DeclaredTotalCounts(X_log, L, key="total_counts"), warn=False)
    assert res_log.mode == "inverted_obs_total" and res_log.is_usable
    np.testing.assert_allclose(res_log.counts.read_rows(np.arange(4)), C, atol=1e-9)

    res_lin = resolve_counts_matrix(_DeclaredTotalCounts(X_norm, L, key="total_counts"), warn=False)
    assert res_lin.mode == "inverted_obs_total" and res_lin.is_usable
    np.testing.assert_allclose(res_lin.counts.read_rows(np.arange(4)), C, atol=1e-9)

    # Matching raw integers still fast-path to raw_int
    res_raw = resolve_counts_matrix(_DeclaredTotalCounts(C, L, key="total_counts"), warn=False)
    assert res_raw.mode == "raw_int" and res_raw.is_usable


def test_hodge_integrate_tangent_standalone_scale_invariance():
    """Normalized edge weights eliminate standalone 1e-10 nugget drift at 1e-3x / 1e3x scales."""
    rng = np.random.default_rng(17)
    Mc = 30
    t = np.linspace(0.0, 1.0, Mc)
    Zc = np.column_stack([t, 0.3 * np.sin(np.pi * t), rng.normal(0.0, 0.02, Mc)])
    u = np.arange(Mc - 1)
    v = np.arange(1, Mc)
    ell = np.linalg.norm(Zc[v] - Zc[u], axis=1)
    edge_len = np.zeros((Mc, Mc), dtype=np.float64)
    edge_len[u, v] = edge_len[v, u] = ell
    X_a = np.column_stack([np.ones(Mc), 0.3 * np.pi * np.cos(np.pi * t), np.zeros(Mc)])

    base = _hodge_integrate_tangent(X_a, Zc, u, v, edge_len, t, 0)
    base /= float(np.max(base))
    for scale in (1e-3, 1e3):
        out = _hodge_integrate_tangent(X_a / scale, Zc * scale, u, v, edge_len * scale, t, 0)
        out /= float(np.max(out))
        assert float(np.max(np.abs(out - base))) < 1e-12


def test_v091_still_bad_hi_global_cap_blocks_50sd_bridge_and_collinear_k5_s6_abstains():
    """still_bad hi_global cap prevents 3 isolated 50-SD bridge outliers from fusing blobs, and round 20-D k=5 s=6 abstains."""
    rng = np.random.default_rng(77)
    # 50-SD separated blobs + 3 bridge outliers
    b1 = rng.normal(0.0, 1.0, (250, 20))
    b2 = rng.normal(0.0, 1.0, (250, 20))
    b2[:, 0] += 50.0
    br = rng.normal(0.0, 0.2, (3, 20))
    br[:, 0] = [12.5, 25.0, 37.5]
    X_br = np.vstack([b1, b2, br])
    m_br = Rheon(device="cpu", random_state=0).fit(X_br)
    assert m_br.abstained_ is True

    # Round 20-D k=5 collinear clusters at s=6 noise SDs
    centers = np.linspace(-12.0, 12.0, 5)
    idx = rng.integers(0, 5, size=500)
    X_k5 = rng.standard_normal((500, 20))
    X_k5[:, 0] += centers[idx]
    m_k5 = Rheon(device="cpu", random_state=0).fit(X_k5)
    assert m_k5.abstained_ is True
