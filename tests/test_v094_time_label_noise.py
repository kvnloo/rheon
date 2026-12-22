"""Regression test verifying mislabelled time-course cells do not create false roots or drop true fates."""
from __future__ import annotations

import numpy as np
from rheon import Rheon


def _make_fork_timecourse(seed: int, n_cells: int = 1200, mislabel_frac: float = 0.03):
    rng = np.random.default_rng(seed)
    n_stem = n_cells // 3
    n_arm = (n_cells - n_stem) // 2
    s_stem = rng.uniform(0.0, 1.0, n_stem)
    s_a = rng.uniform(0.0, 1.0, n_arm)
    s_b = rng.uniform(0.0, 1.0, n_cells - n_stem - n_arm)

    X_stem = np.column_stack([s_stem, np.zeros(n_stem)])
    X_a = np.column_stack([1.0 + s_a, 0.85 * s_a])
    X_b = np.column_stack([1.0 + s_b, -0.85 * s_b])
    X2 = np.vstack([X_stem, X_a, X_b])
    prog = np.concatenate([0.5 * s_stem, 0.5 + 0.5 * s_a, 0.5 + 0.5 * s_b])

    # Embed into 10-D with isotropic noise
    Q, _ = np.linalg.qr(rng.standard_normal((10, 2)))
    X = X2 @ Q.T + rng.normal(0.0, 0.05, (len(prog), 10))

    # 5 discrete timepoints with random mislabelling
    t_true = np.clip(np.floor(prog * 5.0).astype(int), 0, 4).astype(float)
    t_obs = t_true.copy()
    n_flip = int(round(mislabel_frac * len(prog)))
    flip_idx = rng.choice(len(prog), size=n_flip, replace=False)
    for i in flip_idx:
        choices = [k for k in range(5) if k != int(t_true[i])]
        t_obs[i] = float(rng.choice(choices))
    return X, t_obs


def test_timecourse_prominence_filter_resists_mislabelled_cells():
    """2%-5% mislabelled time-course cells must keep 1 root and 2 fates on a clean bifurcation."""
    for mislabel_frac in (0.02, 0.05):
        for seed in (0, 1, 2, 3):
            X, t_obs = _make_fork_timecourse(seed=seed, n_cells=1200, mislabel_frac=mislabel_frac)
            m = Rheon(device="cpu", random_state=0).fit(X, time_labels=t_obs)
            assert not m.abstained_, f"Unexpected abstention at frac={mislabel_frac}, seed={seed}"
            assert len(m.roots_) == 1, f"Expected 1 root, got {len(m.roots_)} at frac={mislabel_frac}, seed={seed}"
            assert len(m.terminals_) == 2, f"Expected 2 fates, got {len(m.terminals_)} at frac={mislabel_frac}, seed={seed}"
