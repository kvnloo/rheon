"""Tests for Nyquist-calibrated 0-D excess-mass Morse peak discovery (tpt.morse_superlevel_peaks)."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from rheon import Rheon
from rheon.tpt import morse_superlevel_peaks


def _embed(Z: np.ndarray, D: int, rng: np.random.Generator, noise: float = 0.03) -> np.ndarray:
    Q, _ = np.linalg.qr(rng.standard_normal((D, Z.shape[1])))
    return (Z @ Q.T + rng.normal(0.0, noise, (len(Z), D))).astype(np.float64)


def _knn_adj(X: np.ndarray, k: int) -> np.ndarray:
    n = len(X)
    _, idx = cKDTree(X).query(X, k=min(k + 1, n))
    adj = np.zeros((n, n), dtype=bool)
    for i in range(n):
        adj[i, idx[i]] = True
        adj[idx[i], i] = True
    np.fill_diagonal(adj, False)
    return adj


def test_morse_affine_and_permutation_invariance_including_zero_eigenvalues():
    """Positive affine shifts/scales f -> a*f + b (a > 0) and vertex permutations preserve peaks exactly."""
    rng = np.random.default_rng(11)
    # 1. Smooth two-peak signal on a 1-D path with reversible transition weights
    n = 60
    x = np.linspace(0.0, 1.0, n)
    adj = np.eye(n, k=1, dtype=bool) | np.eye(n, k=-1, dtype=bool)
    deg = adj.sum(axis=1).astype(np.float64)
    P = 0.5 * (np.eye(n) + adj.astype(np.float64) / deg[:, None])
    pi = deg / deg.sum()
    f = np.cos(2.0 * np.pi * x) + 0.05 * np.cos(4.0 * np.pi * x)

    p0, prom0, _ = morse_superlevel_peaks(f, adj, P=P, pi=pi)
    assert len(p0) == 2

    # Scale and shift (moderate ratio preserving float64 precision)
    p_aff, prom_aff, _ = morse_superlevel_peaks(3.5e-4 * f - 17.25, adj, P=P, pi=pi)
    assert p_aff == p0
    assert np.allclose(prom_aff, 3.5e-4 * prom0, rtol=1e-10, atol=1e-14)

    # Random vertex permutations (including degenerate symmetric P_5 & 4-cycle with exact nu = 0 eigenvalues)
    perm = rng.permutation(n)
    inv_perm = np.argsort(perm)
    p_perm, prom_perm, _ = morse_superlevel_peaks(f[perm], adj[np.ix_(perm, perm)], P=P[np.ix_(perm, perm)], pi=pi[perm])
    assert sorted(int(perm[i]) for i in p_perm) == sorted(p0)
    assert np.allclose(prom_perm[inv_perm], prom0, rtol=1e-12, atol=1e-12)

    # 4-cycle with exact zero eigenvalues (nu = 1, 0, 0, -1)
    adj4 = np.array([[0, 1, 0, 1], [1, 0, 1, 0], [0, 1, 0, 1], [1, 0, 1, 0]], dtype=bool)
    f4 = np.array([1.2, 0.3, 0.9, -0.5])
    p4_0, _, _ = morse_superlevel_peaks(f4, adj4)
    for _ in range(10):
        q = rng.permutation(4)
        p4_q, _, _ = morse_superlevel_peaks(f4[q], adj4[np.ix_(q, q)])
        assert sorted(int(q[i]) for i in p4_q) == sorted(p4_0)


def test_morse_rejects_valley_floor_ripples_and_single_node_spikes():
    """Excess-mass Nyquist calibration rejects single-vertex outlier spikes and tiny valley-floor ripples."""
    n = 120
    x = np.linspace(0.0, 1.0, n)
    adj = _knn_adj(x[:, None], k=4)
    deg = adj.sum(axis=1).astype(np.float64)
    P = 0.5 * (np.eye(n) + adj.astype(np.float64) / deg[:, None])
    pi = deg / deg.sum()
    f = np.cos(2.0 * np.pi * x)  # two boundary maxima at x=0 and x=1, valley at x=0.5

    # Inject a 1-node spike at x=0.5 (would have rel_prom = 1.0 under the old L-infinity rule)
    f_spike = f.copy()
    f_spike[n // 2] += 0.4
    p_sp, _, _ = morse_superlevel_peaks(f_spike, adj, P=P, pi=pi)
    assert len(p_sp) == 2 and (n // 2) not in p_sp

    # Inject a small valley-floor ripple + mild noise
    rng = np.random.default_rng(7)
    f_rip = f + 0.02 * np.exp(-((x - 0.5) / 0.03) ** 2) + rng.normal(0.0, 0.02, n)
    p_rip, _, _ = morse_superlevel_peaks(f_rip, adj, P=P, pi=pi)
    assert len(p_rip) == 2


def test_morse_null_fwer_across_noise_distributions_and_bottleneck_chains():
    """Pure noise (Gaussian, heavy-tailed t3, skewed exponential, and 1-step diffused) returns <= 1 false peak at FWER <= 0.05."""
    rng = np.random.default_rng(2026)
    # Sparse 1-D bottleneck chain (k=4) tests exact saddle-variance calibration w(C_p)^2
    adj_chain = _knn_adj(np.linspace(0.0, 1.0, 200)[:, None], k=4)
    fp_chain = sum(int(len(morse_superlevel_peaks(rng.standard_normal(200), adj_chain)[0]) > 1) for _ in range(40))
    assert fp_chain <= 2, f"Expected <= 2/40 false peaks on 1-D bottleneck chain, got {fp_chain}/40"

    # 2-D random geometric graph across Gaussian, Student-t(3), Exponential(1), and 1-step lazy-diffused noise
    X2 = rng.uniform(0.0, 1.0, (180, 2))
    adj2 = _knn_adj(X2, k=10)
    deg2 = adj2.sum(axis=1).astype(np.float64)
    P2 = 0.5 * (np.eye(180) + adj2.astype(np.float64) / deg2[:, None])
    pi2 = deg2 / deg2.sum()
    for kind in ("norm", "t3", "exp", "p1_norm"):
        fp = 0
        for _ in range(30):
            if kind == "norm":
                eta = rng.standard_normal(180)
            elif kind == "t3":
                eta = rng.standard_t(3.0, 180)
            elif kind == "exp":
                eta = rng.exponential(1.0, 180)
            else:
                eta = P2 @ rng.standard_normal(180)
            fp += int(len(morse_superlevel_peaks(eta, adj2, P=P2, pi=pi2)[0]) > 1)
        assert fp <= 2, f"Noise kind={kind}: expected <= 2/30 false peaks, got {fp}/30"


def test_morse_nyquist_edge_cases_and_isolated_vertices():
    """Empty, constant, all-isolated, partially-isolated, and Nyquist-resolved cosine paths behave cleanly."""
    assert morse_superlevel_peaks(np.zeros(0), np.zeros((0, 0), dtype=bool))[0] == []

    adj_iso = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]], dtype=bool)
    assert morse_superlevel_peaks(np.array([3.0, 3.0, 3.0]), adj_iso)[0] == [0]
    assert morse_superlevel_peaks(np.array([0.0, 0.0, 1.0]), adj_iso)[0] == [2]
    assert morse_superlevel_peaks(np.array([0.5, 0.5, 0.0]), adj_iso)[0] == [0]
    assert sorted(morse_superlevel_peaks(np.array([1.0, 0.0, 0.8]), np.zeros((3, 3), dtype=bool))[0]) == [0, 2]

    # Exact Nyquist resolution of cos(2*pi*x) on path graphs P_5 (aliased at nu=0) vs P_7, P_15 (resolved)
    adj5 = np.eye(5, k=1, dtype=bool) | np.eye(5, k=-1, dtype=bool)
    assert len(morse_superlevel_peaks(np.cos(2.0 * np.pi * np.linspace(0.0, 1.0, 5)), adj5)[0]) == 1
    for m in (7, 15):
        adjm = np.eye(m, k=1, dtype=bool) | np.eye(m, k=-1, dtype=bool)
        assert morse_superlevel_peaks(np.cos(2.0 * np.pi * np.linspace(0.0, 1.0, m)), adjm)[0] == [0, m - 1]

    # Unweighted-P fallback branch (P supplied without pi) matches adj on symmetric indicator
    adj7 = np.eye(7, k=1, dtype=bool) | np.eye(7, k=-1, dtype=bool)
    p_no_pi, _, _ = morse_superlevel_peaks(np.cos(2.0 * np.pi * np.linspace(0.0, 1.0, 7)), adj7, P=adj7.astype(float))
    assert p_no_pi == [0, 6]


def test_morse_recovers_asymmetric_10to1_y_and_binary_tree_leaves_and_alpha_stability():
    """End-to-end Rheon recovers 2 fates on 10:1 asymmetric Y, 4 leaves on 2-level binary tree, and stays flat across alpha 0.5x/2x."""
    rng = np.random.default_rng(100)
    s0, sa, sb = rng.uniform(0, 0.6, 250), rng.uniform(0, 0.6, 250), rng.uniform(0, 0.6, 250)
    s1, s2, s3, s4 = [rng.uniform(0, 0.8, 250) for _ in range(4)]
    Z_bt = np.vstack([
        np.column_stack([s0, rng.normal(0, 0.025, 250)]),
        np.column_stack([0.6 + sa * 0.8, sa * 0.6 + rng.normal(0, 0.025, 250)]),
        np.column_stack([0.6 + sb * 0.8, -sb * 0.6 + rng.normal(0, 0.025, 250)]),
        np.column_stack([1.08 + s1 * 0.9, 0.36 + s1 * 0.45 + rng.normal(0, 0.025, 250)]),
        np.column_stack([1.08 + s2 * 0.9, 0.36 - s2 * 0.25 + rng.normal(0, 0.025, 250)]),
        np.column_stack([1.08 + s3 * 0.9, -0.36 + s3 * 0.25 + rng.normal(0, 0.025, 250)]),
        np.column_stack([1.08 + s4 * 0.9, -0.36 - s4 * 0.45 + rng.normal(0, 0.025, 250)]),
    ])
    t_bt = np.concatenate([s0, 0.6 + sa, 0.6 + sb, 1.2 + s1, 1.2 + s2, 1.2 + s3, 1.2 + s4])
    m_bt = Rheon(device="cpu", random_state=0).fit(_embed(Z_bt, 20, rng, 0.025), root=int(np.argmin(t_bt)))
    assert not m_bt.abstained_ and m_bt.n_terminals_ == 4

    r9 = np.random.default_rng(999)
    st, sl, ss = r9.uniform(0, 1, 300), r9.uniform(0, 10, 3000), r9.uniform(0, 1, 300)
    Z_ay = np.vstack([
        np.column_stack([st, r9.normal(0, 0.04, 300)]),
        np.column_stack([1.0 + sl * 0.8, sl * 0.6 + r9.normal(0, 0.04, 3000)]),
        np.column_stack([1.0 + ss * 0.8, -ss * 0.6 + r9.normal(0, 0.04, 300)]),
    ])
    t_ay = np.concatenate([st, 1.0 + sl, 1.0 + ss])
    m_ay = Rheon(device="cpu", random_state=0).fit(_embed(Z_ay, 20, r9, 0.03), root=int(np.argmin(t_ay)))
    assert not m_ay.abstained_ and m_ay.n_terminals_ == 2

    # Alpha perturbation stability (0.025 -> 0.05 -> 0.10) on the binary-tree heat-reflection field
    comp = m_bt.sub_["components"][0]
    P1, pi = comp["op_one"]["P"], comp["op_one"]["pi"]
    adj_c = comp["adj_local_c"]
    h_test = P1 @ (comp["op_one"]["psi"][:, 1] ** 2 + comp["op_one"]["psi"][:, 2] ** 2)
    counts = [len(morse_superlevel_peaks(h_test, adj_c, P=P1, pi=pi, alpha=a)[0]) for a in (0.025, 0.05, 0.10)]
    assert counts[0] == counts[1] == counts[2]
