"""Permanent v0.9.0 RC2 invariant guards:
1. End-to-end -X negation and 5x random orthogonal rotation X @ Q invariance (including heavy-tailed Pearson input where Student-t ECME is active).
2. Matched 2x-3x depth-confounded trajectory vs random-depth twin + monotone shift guard on _is_poisson_compositional_null.
3. 10:1 imbalanced disconnected two-component stack isolation (trajectory + 10x larger Gaussian cloud at 10 SD and 50 SD).
"""
import warnings
import numpy as np
import scipy.sparse as sp
from scipy.stats import spearmanr
from sklearn.decomposition import PCA

from rheon import Rheon
from rheon.geometry import _is_poisson_compositional_null


def _make_arc_with_counts(n: int = 400, g: int = 300, seed: int = 11, depth_corr: bool = True, depth_ratio: float = 3.0):
    rng = np.random.default_rng(seed)
    t = rng.uniform(0.0, 1.0, size=n)
    # 20% of genes transition smoothly along t (early -> mid -> late programs)
    gene_phase = rng.uniform(0.0, 1.0, size=g)
    base_rate = rng.dirichlet(np.full(g, 0.8))
    prog = np.exp(-0.5 * ((t[:, None] - gene_phase[None, :]) / 0.22) ** 2)
    prog[:, int(0.35 * g):] = 1.0
    p_mat = base_rate[None, :] * (0.25 + 2.5 * prog)
    p_mat /= p_mat.sum(axis=1, keepdims=True)
    u_depth = t if depth_corr else rng.uniform(0.0, 1.0, size=n)
    lib = 1200.0 * (depth_ratio ** u_depth)
    C = rng.poisson(lib[:, None] * p_mat).astype(np.float64)
    rs = np.maximum(C.sum(axis=1, keepdims=True), 1.0)
    X_log = PCA(n_components=20, random_state=0).fit_transform(np.log1p(1e4 * C / rs))
    return X_log, C, t, int(np.argmin(t))


def test_negation_and_5x_orthogonal_rotation_invariance_including_heavy_tail():
    """End-to-end -X and 5x random orthogonal rotation X @ Q must preserve abstention and pt/rd to machine precision."""
    rng = np.random.default_rng(101)
    # 1. Standard curved 15-D trajectory
    n = 280
    s = rng.uniform(0.0, 1.0, size=n)
    Q_emb, _ = np.linalg.qr(rng.standard_normal((15, 3)))
    X_tr = np.column_stack([3.0 * s, 1.2 * np.sin(np.pi * s), 0.7 * np.cos(np.pi * s)]) @ Q_emb.T + rng.normal(0.0, 0.05, (n, 15))
    rt = int(np.argmin(s))
    m0 = Rheon(device="cpu", random_state=0).fit(X_tr, root=rt)
    assert not m0.abstained_

    # Negation -X
    m_neg = Rheon(device="cpu", random_state=0).fit(-X_tr, root=rt)
    assert m_neg.abstained_ == m0.abstained_
    assert float(np.nanmax(np.abs(m_neg.pseudotime_ - m0.pseudotime_))) < 1e-11
    assert float(np.nanmax(np.abs(m_neg.root_distance_ - m0.root_distance_))) < 1e-11

    # 5 random orthogonal rotations X @ Q
    for k in range(5):
        Q, _ = np.linalg.qr(rng.standard_normal((15, 15)))
        mq = Rheon(device="cpu", random_state=0).fit(X_tr @ Q, root=rt)
        assert mq.abstained_ == m0.abstained_
        assert float(np.nanmax(np.abs(mq.pseudotime_ - m0.pseudotime_))) < 1e-11
        assert float(np.nanmax(np.abs(mq.root_distance_ - m0.root_distance_))) < 1e-11

    # 2. Heavy-tailed Student-t-like static cloud (triggers 3A ECME)
    X_ht = rng.standard_normal((400, 15))
    outliers = rng.choice(400, size=14, replace=False)
    X_ht[outliers, :3] *= 18.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mh0 = Rheon(device="cpu", random_state=0).fit(X_ht, root=0)
        assert mh0.abstained_
        mh_neg = Rheon(device="cpu", random_state=0).fit(-X_ht, root=0)
        assert mh_neg.abstained_ == mh0.abstained_
        assert float(np.nanmax(np.abs(mh_neg.root_distance_ - mh0.root_distance_))) < 1e-11
        for k in range(5):
            Q, _ = np.linalg.qr(rng.standard_normal((15, 15)))
            mhq = Rheon(device="cpu", random_state=0).fit(X_ht @ Q, root=0)
            assert mhq.abstained_ == mh0.abstained_
            assert float(np.nanmax(np.abs(mhq.root_distance_ - mh0.root_distance_))) < 1e-11


def test_depth_confounded_real_trajectory_not_dropped_vs_random_depth_twin():
    """A genuine trajectory with 2x-3x depth correlated with pseudotime must stay active and match its random-depth twin."""
    for ratio in (2.0, 3.0):
        X_corr, C_corr, t_corr, rt_c = _make_arc_with_counts(n=400, g=300, seed=21 + int(ratio), depth_corr=True, depth_ratio=ratio)
        X_rand, C_rand, t_rand, rt_r = _make_arc_with_counts(n=400, g=300, seed=21 + int(ratio), depth_corr=False, depth_ratio=ratio)
        mc = Rheon(device="cpu", random_state=0).fit(X_corr, root=rt_c, counts=C_corr)
        mr = Rheon(device="cpu", random_state=0).fit(X_rand, root=rt_r, counts=C_rand)
        assert not mc.abstained_, f"Genuine {ratio}x depth-confounded trajectory falsely abstained!"
        assert not mr.abstained_, f"Random-depth twin ({ratio}x) falsely abstained!"
        sp_c = float(spearmanr(t_corr, mc.pseudotime_)[0])
        sp_r = float(spearmanr(t_rand, mr.pseudotime_)[0])
        assert sp_c > 0.85 and sp_r > 0.85

    # Monotone shift check: as true biological gene-program amplitude increases from 0 -> 0.5 -> 2.5, poisson_mp_ratio rises monotonically
    ratios = []
    for amp in (0.0, 0.6, 2.5):
        rng = np.random.default_rng(77)
        n, g = 400, 300
        t = rng.uniform(0.0, 1.0, size=n)
        gp = rng.uniform(0.0, 1.0, size=g)
        base = rng.dirichlet(np.full(g, 0.8))
        prog = np.exp(-0.5 * ((t[:, None] - gp[None, :]) / 0.22) ** 2)
        prog[:, int(0.35 * g):] = 0.0
        p_mat = base[None, :] * (1.0 + amp * prog)
        p_mat /= p_mat.sum(axis=1, keepdims=True)
        lib = 1200.0 * (3.0 ** t)
        C = rng.poisson(lib[:, None] * p_mat).astype(np.float64)
        rs = np.maximum(C.sum(axis=1, keepdims=True), 1.0)
        Xl = PCA(n_components=20, random_state=0).fit_transform(np.log1p(1e4 * C / rs))
        res = _is_poisson_compositional_null(Xl, C, seed=0)
        ratios.append(float(res["poisson_mp_ratio"]))
    assert ratios[0] <= 1.0 and ratios[2] > ratios[1] > ratios[0] and ratios[2] > 1.2


def test_imbalanced_10to1_disconnected_stack_isolation():
    """Stacking a 150-cell trajectory beside a 10x larger 1,500-cell Gaussian cloud at 10 SD & 50 SD must stay isolated and abstain the Gaussian."""
    rng = np.random.default_rng(303)
    n_a, n_b, D = 150, 1500, 15
    s = rng.uniform(0.0, 1.0, size=n_a)
    Q, _ = np.linalg.qr(rng.standard_normal((D, 2)))
    Xa = np.column_stack([3.0 * s, 1.0 * np.sin(np.pi * s)]) @ Q.T + rng.normal(0.0, 0.05, (n_a, D))
    Xb0 = rng.normal(0.0, 0.05, (n_b, D))
    rt = int(np.argmin(s))
    for sep in (10.0, 50.0):
        shift = np.zeros(D, dtype=np.float64); shift[0] = sep
        X_stack = np.vstack([Xa, Xb0 + shift])
        m = Rheon(device="cpu", random_state=0).fit(X_stack, root=rt)
        assert not bool(np.all(m.is_static_[:n_a])), f"Trajectory falsely abstained at sep={sep}"
        assert bool(np.all(m.is_static_[n_a:])), f"10x Gaussian cloud failed to abstain at sep={sep}"
        assert float(spearmanr(s, m.pseudotime_[:n_a])[0]) > 0.90
