"""Regression tests verifying the fourth-order spherical-harmonic term retains curved and multi-way trajectories."""
from __future__ import annotations

import numpy as np
from rheon import Rheon


def _make_s_curve(seed: int, n_cells: int = 100, dim: int = 10, noise_frac: float = 0.12) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = rng.uniform(-1.0, 1.0, n_cells)
    x = 3.0 * t
    y = np.sin(np.pi * t)
    X2 = np.column_stack([x, y])
    Q, _ = np.linalg.qr(rng.standard_normal((dim, 2)))
    return (X2 @ Q.T + rng.normal(0.0, noise_frac, (n_cells, dim))).astype(np.float64)


def _make_four_way_fork(seed: int, n_cells: int = 600, dim: int = 10) -> np.ndarray:
    rng = np.random.default_rng(seed)
    per_arm = n_cells // 4
    arms = []
    angles = [0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi]
    for ang in angles:
        r = rng.uniform(0.0, 2.5, per_arm)
        arms.append(np.column_stack([r * np.cos(ang), r * np.sin(ang)]))
    X2 = np.vstack(arms)
    Q, _ = np.linalg.qr(rng.standard_normal((dim, 2)))
    return (X2 @ Q.T + rng.normal(0.0, 0.15, (len(X2), dim))).astype(np.float64)


def test_fourth_order_spherical_harmonic_retains_small_s_curves_and_four_way_forks():
    """Small S-shaped paths and symmetric 4-way forks must remain certified (not falsely abstained)."""
    for dim in (10, 50):
        for seed in (0, 1, 2, 3):
            X = _make_s_curve(seed=seed, n_cells=100, dim=dim, noise_frac=0.12)
            m = Rheon(device="cpu", random_state=0).fit(X)
            assert not m.abstained_, f"False abstention on 100-cell {dim}-D S-curve (seed={seed})"

    for seed in (0, 1, 2, 3):
        X = _make_four_way_fork(seed=seed, n_cells=600, dim=10)
        m = Rheon(device="cpu", random_state=0).fit(X)
        assert not m.abstained_, f"False abstention on 600-cell 4-way fork (seed={seed})"
