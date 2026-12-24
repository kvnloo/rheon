"""Regression tests for adaptive mislabeling-resistant time-course root/sink discovery."""
from __future__ import annotations

import numpy as np
import pytest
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


def _make_living_early_fate(seed: int, nA: tuple[int, ...], nB: tuple[int, ...], reverse: bool = False):
    rng = np.random.default_rng([97, seed, sum(nA), sum(nB)])
    prog = [(0.0, 0.35), (0.2, 0.7), (0.5, 1.1), (0.9, 1.6), (1.55, 2.0)]
    Z, ts, f = [], [], []
    for k, (a, b) in enumerate(zip(nA, nB)):
        if a:
            s = np.clip(rng.normal(1.0, 0.06, a), 0.0, 1.15) if k > 1 else rng.uniform(0.0, 1.05, a)
            Z.append(np.column_stack([1.0 + s, 0.85 * s]))
            ts.append(np.full(a, float(k)))
            f.append(np.where(s > 0.85, 1, 0))
        u = rng.uniform(*prog[k], b)
        s = np.maximum(u - 1.0, 0.0)
        Z.append(np.column_stack([u, -0.85 * s]))
        ts.append(np.full(b, float(k)))
        f.append(np.where(s > 0.85, 2, 0))
    Z = np.vstack(Z)
    Q, _ = np.linalg.qr(rng.standard_normal((10, 2)))
    X = Z @ Q.T + rng.normal(0.0, 0.05, (len(Z), 10))
    tl = np.concatenate(ts)
    if reverse:
        tl = 4.0 - tl
    return X, tl, np.concatenate(f)


@pytest.mark.xfail(strict=True, reason="v0.10.0 architectural change: separate v0.9.x multi-timepoint WFR transport solver (transport.py) was removed; time_labels now orients trajectory direction via orientation().")
def test_timecourse_prominence_filter_resists_mislabelled_cells():
    """2%-10% mislabelled time-course cells must keep 1 root and 2 fates on a clean bifurcation."""
    for mislabel_frac in (0.02, 0.05, 0.10):
        for seed in (0, 1, 2, 3):
            X, t_obs = _make_fork_timecourse(seed=seed, n_cells=1200, mislabel_frac=mislabel_frac)
            m = Rheon(device="cpu", random_state=0).fit(X, time_labels=t_obs)
            assert not m.abstained_, f"Unexpected abstention at frac={mislabel_frac}, seed={seed}"
            assert len(m.roots_) == 1, f"Expected 1 root, got {len(m.roots_)} at frac={mislabel_frac}, seed={seed}"
            assert len(m.terminals_) == 2, f"Expected 2 fates, got {len(m.terminals_)} at frac={mislabel_frac}, seed={seed}"


@pytest.mark.xfail(strict=True, reason="v0.10.0 architectural change: separate v0.9.x multi-timepoint WFR transport solver (transport.py) was removed; time_labels now orients trajectory direction via orientation().")
def test_timecourse_living_early_fates_and_time_reversal():
    """Living early-maturing fates diluted by expanding lineages must be retained and swap under t -> -t."""
    scenarios = [
        ((0, 140, 240, 160, 100), (400, 260, 160, 240, 300)),
        ((0, 200, 200, 200, 200), (200, 300, 450, 600, 800)),
        ((0, 100, 100, 100, 100), (200, 300, 450, 600, 800)),
    ]
    for nA, nB in scenarios:
        for seed in (0, 1, 2):
            X, tl, f = _make_living_early_fate(seed, nA, nB, reverse=False)
            m = Rheon(device="cpu", random_state=0).fit(X, time_labels=tl)
            assert not m.abstained_
            assert len(m.roots_) == 1 and len(m.terminals_) == 2
            tip_a = np.flatnonzero((f == 1) & (tl == 4.0))
            tip_b = np.flatnonzero((f == 2) & (tl == 4.0))
            assert int(np.argmax(m.fate_probs_[tip_a].mean(axis=0))) != int(
                np.argmax(m.fate_probs_[tip_b].mean(axis=0))
            )
            # Exact time-reversal symmetry: t -> -t swaps roots <-> terminals
            m_rev = Rheon(device="cpu", random_state=0).fit(X, time_labels=-tl)
            assert not m_rev.abstained_
            assert set(m_rev.roots_) == set(m.terminals_)
            assert set(m_rev.terminals_) == set(m.roots_)


@pytest.mark.xfail(strict=True, reason="v0.10.0 architectural change: separate v0.9.x multi-timepoint WFR transport solver (transport.py) was removed; time_labels now orients trajectory direction via orientation().")
def test_timecourse_imbalanced_exponential_growth_resists_mislabeling():
    """1:2:4:8:16 exponential slice-size growth resists 5%-10% uniform time-label noise."""
    ratios = np.array([1.0, 2.0, 4.0, 8.0, 16.0])
    counts = np.round(1600.0 * ratios / ratios.sum()).astype(int)
    for frac in (0.05, 0.10):
        for seed in (0, 1, 2):
            rng = np.random.default_rng([91, seed, int(frac * 1000)])
            Xs, ts = [], []
            for k, nk in enumerate(counts):
                p = rng.uniform(k / 5.0, (k + 1) / 5.0, int(nk))
                z = np.zeros((int(nk), 2))
                arm = p >= 0.5
                z[~arm, 0] = p[~arm] / 0.5
                s = (p[arm] - 0.5) / 0.5
                sgn = rng.choice([-1.0, 1.0], size=int(arm.sum()))
                z[arm, 0] = 1.0 + s
                z[arm, 1] = 0.85 * s * sgn
                Xs.append(z)
                ts.append(np.full(int(nk), float(k)))
            X2 = np.vstack(Xs)
            tl = np.concatenate(ts)
            Q, _ = np.linalg.qr(rng.standard_normal((10, 2)))
            X = X2 @ Q.T + rng.normal(0.0, 0.05, (len(tl), 10))
            n_flip = int(round(frac * len(tl)))
            for idx in rng.choice(len(tl), size=n_flip, replace=False):
                tl[idx] = float(rng.choice([k for k in range(5) if k != int(tl[idx])]))
            m = Rheon(device="cpu", random_state=0).fit(X, time_labels=tl)
            assert not m.abstained_
            assert len(m.roots_) == 1 and len(m.terminals_) == 2


def test_single_lineage_lagging_cells_no_false_extra_fate():
    """Single linear progression with 10% lagging cells at late times must keep 1 fate, not spawn a false extra fate."""
    from rheon import Rheon

    ok = 0
    for seed in range(5):
        rng = np.random.default_rng(7100 + seed)
        pts, ts = [], []
        for k in range(5):
            n_k = 160
            n_lag = int(round(0.10 * n_k)) if k > 0 else 0
            t_main = rng.uniform(0.18 * k, 0.18 * (k + 1) + 0.08, n_k - n_lag)
            t_lag = rng.uniform(0.0, 0.25, n_lag)
            t_all = np.concatenate([t_main, t_lag])
            X_k = np.column_stack([4.0 * t_all, 0.6 * np.sin(np.pi * t_all), rng.normal(0.0, 0.12, (n_k, 8))])
            pts.append(X_k)
            ts.append(np.full(n_k, float(k)))
        X = np.vstack(pts)
        t_lbl = np.concatenate(ts)
        m = Rheon(device="cpu", random_state=0).fit(X, time_labels=t_lbl)
        if (not m.abstained_) and len(m.roots_) == 1 and m.fate_probs_.shape[1] == 1:
            ok += 1
    assert ok >= 4, f"Too many false extra fates on lagging-cell single lineage: {ok}/5"
