"""Comprehensive unit, invariance, statistical-null, and CUDA parity test suite for Rheon v0.5.0."""
from __future__ import annotations
import numpy as np
import pytest
import scipy.sparse as sp
from scipy.special import logsumexp
from scipy.stats import spearmanr, pearsonr
from sklearn.metrics import roc_auc_score, average_precision_score

from rheon import Rheon, embed_anndata, project_velocity_to_embedding
from rheon.drivers import shannon_transcriptional_entropy


def _embed(Z: np.ndarray, D: int, rng: np.random.Generator, noise: float = 0.04) -> np.ndarray:
    Q, _ = np.linalg.qr(rng.standard_normal((D, Z.shape[1])))
    return Z @ Q.T + rng.normal(0.0, noise, (Z.shape[0], D))


def _phase_corr(t1: np.ndarray, t2: np.ndarray) -> float:
    """Exact rotation- and orientation-invariant circular phase alignment in [0, 1]."""
    m = np.isfinite(t1) & np.isfinite(t2)
    a, b = t1[m], t2[m]
    return float(max(abs(np.mean(np.exp(1j * (a - b)))), abs(np.mean(np.exp(1j * (a + b))))))


def test_gaussian_null_abstention_schwarz_bic():
    """Exact chi^2_{2r+1} Schwarz BIC abstains on isotropic Gaussian, 10:1 ellipsoid, and 5 separated clusters."""
    rng = np.random.default_rng(1)
    # 1. Isotropic 50D Gaussian
    X_iso = rng.standard_normal((1200, 50))
    m_iso = Rheon(device="cpu", random_state=0).fit(X_iso)
    assert m_iso.abstained_ and m_iso.n_cycles_ == 0 and m_iso.n_terminals_ == 0
    assert np.allclose(m_iso.velocity_, 0.0)

    # 2. 10:1 Stretched 50D Gaussian Ellipsoid
    X_ell = rng.standard_normal((1500, 50))
    X_ell[:, 0] *= 10.0
    m_ell = Rheon(device="cpu", random_state=0).fit(X_ell)
    assert m_ell.abstained_ and m_ell.n_cycles_ == 0 and m_ell.n_terminals_ == 0

    # 3. 5 Separated Isotropic Gaussian Clusters
    centers = rng.normal(0.0, 12.0, (5, 50))
    X_5 = np.vstack([centers[k] + rng.standard_normal((250, 50)) for k in range(5)])
    m_5 = Rheon(device="cpu", random_state=0).fit(X_5)
    assert m_5.abstained_ and m_5.n_cycles_ == 0 and m_5.n_terminals_ == 0


def test_asymmetric_bifurcation_gromov_fate_calibration():
    """5:1 asymmetric Y-bifurcation with root-referenced Gromov-product cores achieves low trunk bias."""
    rng = np.random.default_rng(2)
    n_tr, n_a, n_b = 450, 1400, 450
    s_tr, s_a, s_b = rng.uniform(0, 1, n_tr), rng.uniform(0, 5, n_a), rng.uniform(0, 1, n_b)
    Z = np.vstack([
        np.column_stack([s_tr, rng.normal(0, 0.06, n_tr), 0.3 * np.sin(2 * s_tr)]),
        np.column_stack([1.0 + s_a * np.cos(0.6), s_a * np.sin(0.6) + rng.normal(0, 0.06, n_a), 0.3 * np.sin(2 + s_a)]),
        np.column_stack([1.0 + s_b * np.cos(-0.6), s_b * np.sin(-0.6) + rng.normal(0, 0.06, n_b), 0.3 * np.sin(2 + s_b)]),
    ])
    t_true = np.concatenate([s_tr, 1.0 + s_a, 1.0 + s_b])
    X = _embed(Z, 40, rng, 0.04)
    m = Rheon(device="cpu", random_state=0).fit(X, root=int(np.argmin(t_true)))
    assert not m.abstained_ and m.n_roots_ == 1 and m.n_terminals_ == 2
    assert float(spearmanr(t_true, m.pseudotime_)[0]) > 0.99
    trunk_p = float(m.fate_probs_[:n_tr, 0].mean())
    assert abs(trunk_p - 0.5) < 0.08, f"Expected low asymmetric trunk bias, got {abs(trunk_p - 0.5):.4f}"


def test_convergent_y_and_convergent_diamond_hodge_separation():
    """Multi-root convergent Y and convergent diamond (zero false cycle via Hodge energy E_grad > E_harm)."""
    rng = np.random.default_rng(3)
    s1, s2, sm = rng.uniform(0, 1, 500), rng.uniform(0, 1, 500), rng.uniform(0, 1, 500)
    Z_cy = np.vstack([
        np.column_stack([-s1 * np.cos(0.5), s1 * np.sin(0.5) + rng.normal(0, 0.05, 500)]),
        np.column_stack([-s2 * np.cos(0.5), -s2 * np.sin(0.5) + rng.normal(0, 0.05, 500)]),
        np.column_stack([sm, rng.normal(0, 0.05, 500)]),
    ])
    t_cy = np.concatenate([1.0 - s1, 1.0 - s2, 1.0 + sm])
    m_cy = Rheon(device="cpu", random_state=0).fit(_embed(Z_cy, 35, rng, 0.04), potency_prior=np.exp(-0.5 * t_cy))
    assert m_cy.n_roots_ == 2 and float(spearmanr(t_cy, m_cy.pseudotime_)[0]) > 0.98

    th_top = rng.uniform(0.05, np.pi - 0.05, 800)
    th_bot = rng.uniform(0.05, np.pi - 0.05, 800)
    Z_dm = np.vstack([
        np.column_stack([-np.cos(th_top), np.sin(th_top) + rng.normal(0, 0.05, 800)]),
        np.column_stack([-np.cos(th_bot), -np.sin(th_bot) + rng.normal(0, 0.05, 800)]),
    ])
    t_dm = np.concatenate([th_top / np.pi, th_bot / np.pi])
    tl_dm = np.floor(t_dm * 4.0).clip(0, 3)
    m_dm = Rheon(device="cpu", random_state=0).fit(_embed(Z_dm, 35, rng, 0.04), time_labels=tl_dm)
    assert m_dm.n_cycles_ == 0 and float(spearmanr(t_dm, m_dm.pseudotime_)[0]) > 0.70


def test_cycles_ellipse_and_annulus_with_outlier_bridge():
    """Pure cycle, 4:1 ellipse, and annulus with interior outlier bridge cells."""
    rng = np.random.default_rng(4)
    th = rng.uniform(0, 2 * np.pi, 1400)
    X_cyc = _embed(np.column_stack([2.0 * np.cos(th), 2.0 * np.sin(th)]), 35, rng, 0.05)
    m_cyc = Rheon(device="cpu", random_state=0).fit(X_cyc)
    assert m_cyc.n_cycles_ == 1 and m_cyc.n_terminals_ == 0 and _phase_corr(th, m_cyc.cyclic_phase_) > 0.85

    X_ell = _embed(np.column_stack([4.0 * np.cos(th), 1.0 * np.sin(th)]), 35, rng, 0.04)
    m_ell = Rheon(device="cpu", random_state=0).fit(X_ell)
    assert m_ell.n_cycles_ == 1 and m_ell.n_terminals_ == 0 and _phase_corr(th, m_ell.cyclic_phase_) > 0.75

    r_ann = rng.uniform(1.8, 2.2, 1500)
    th_a = rng.uniform(0, 2 * np.pi, 1500)
    Z_ann = np.vstack([
        np.column_stack([r_ann * np.cos(th_a), r_ann * np.sin(th_a)]),
        np.column_stack([np.linspace(-1.5, 1.5, 6), np.zeros(6)]),
    ])
    m_ann = Rheon(device="cpu", random_state=0).fit(_embed(Z_ann, 35, rng, 0.04))
    assert m_ann.n_cycles_ == 1 and _phase_corr(th_a, m_ann.cyclic_phase_[:1500]) > 0.80


def test_cycle_to_branch_topology():
    """Proliferating ring exiting into a 2-fate bifurcation recovers phase, exit pseudotime, fates, and ring velocity."""
    rng = np.random.default_rng(5)
    th = rng.uniform(0, 2 * np.pi, 1200)
    s_tr, s_a, s_b = rng.uniform(0, 1.2, 600), rng.uniform(0, 1.5, 600), rng.uniform(0, 1.5, 600)
    Z = np.vstack([
        np.column_stack([np.cos(th) - 1.0, np.sin(th)]),
        np.column_stack([s_tr, rng.normal(0, 0.05, 600)]),
        np.column_stack([1.2 + s_a * np.cos(0.7), s_a * np.sin(0.7) + rng.normal(0, 0.05, 600)]),
        np.column_stack([1.2 + s_b * np.cos(-0.7), s_b * np.sin(-0.7) + rng.normal(0, 0.05, 600)]),
    ])
    t_exit = np.concatenate([np.zeros(1200), s_tr, 1.2 + s_a, 1.2 + s_b])
    m = Rheon(device="cpu", random_state=0).fit(_embed(Z, 35, rng, 0.04))
    assert m.n_cycles_ == 1 and m.n_terminals_ == 2
    assert _phase_corr(th, m.cyclic_phase_[:1200]) > 0.90
    fin_e = np.isfinite(m.pseudotime_[1200:])
    assert fin_e.mean() > 0.98 and float(spearmanr(t_exit[1200:][fin_e], m.pseudotime_[1200:][fin_e])[0]) > 0.95
    v_2d = project_velocity_to_embedding(m, Z)
    assert float(np.linalg.norm(v_2d[:1200], axis=1).mean()) > 1e-3


def test_unbalanced_timecourse_and_adversarial_velocity():
    """Unbalanced WFR recovers proliferation/apoptosis g(x) and rejects inverted external velocity."""
    rng = np.random.default_rng(6)
    s0 = rng.uniform(0.0, 0.3, 600)
    s1a, s1b = rng.uniform(0.3, 0.8, 900), rng.uniform(0.3, 0.8, 300)
    s2a, s2b = rng.uniform(0.8, 1.4, 1500), rng.uniform(0.8, 1.4, 150)
    Z = np.vstack([
        np.column_stack([s0, rng.normal(0, 0.05, len(s0))]),
        np.column_stack([s1a, (s1a - 0.3) * 1.2 + rng.normal(0, 0.05, len(s1a))]),
        np.column_stack([s1b, -(s1b - 0.3) * 1.2 + rng.normal(0, 0.05, len(s1b))]),
        np.column_stack([s2a, (s2a - 0.3) * 1.2 + rng.normal(0, 0.05, len(s2a))]),
        np.column_stack([s2b, -(s2b - 0.3) * 1.2 + rng.normal(0, 0.05, len(s2b))]),
    ])
    tl = np.concatenate([np.zeros(len(s0)), np.ones(len(s1a) + len(s1b)), np.full(len(s2a) + len(s2b), 2.0)])
    t_true = np.concatenate([s0, s1a, s1b, s2a, s2b])
    g_true = np.concatenate([np.zeros(len(s0)), np.ones(len(s1a)), -np.ones(len(s1b)), np.ones(len(s2a)), -np.ones(len(s2b))])
    m = Rheon(device="cpu", random_state=0).fit(_embed(Z, 35, rng, 0.04), time_labels=tl)
    assert m.n_roots_ == 1 and m.n_terminals_ == 2
    assert float(spearmanr(t_true, m.pseudotime_)[0]) > 0.95
    assert float(spearmanr(g_true, m.growth_rate_)[0]) > 0.55

    # Adversarial inverted velocity rejected cleanly
    s_inv = rng.uniform(0, 1, 1200)
    Z_inv = np.column_stack([3.0 * s_inv, 0.5 * np.sin(3 * s_inv)])
    Q, _ = np.linalg.qr(rng.standard_normal((30, 2)))
    X_inv = Z_inv @ Q.T + rng.normal(0, 0.04, (1200, 30))
    V_bad = np.column_stack([-np.ones(1200), np.zeros(1200)]) @ Q.T
    m_inv = Rheon(device="cpu", random_state=0).fit(X_inv, time_labels=np.floor(s_inv * 3).clip(0, 2), velocity_prior=V_bad)
    assert m_inv.vel_prior_weight_ == 0.0 and float(spearmanr(s_inv, m_inv.pseudotime_)[0]) > 0.85


def test_zero_drift_transform_conformal_ood_and_switch_genes():
    """Zero-drift transform(), conformal OOD AUROC, and bifurcation-switch driver genes."""
    rng = np.random.default_rng(7)
    N = 1800
    s = rng.uniform(0, 1, N)
    br = np.where(s < 0.4, 0, rng.choice([1, 2], size=N))
    y = np.where(br == 0, rng.normal(0, 0.05, N), np.where(br == 1, 1.5 * (s - 0.4), -1.5 * (s - 0.4)) + rng.normal(0, 0.05, N))
    Z = np.column_stack([3.0 * s, y])
    X = _embed(Z, 30, rng, 0.04)
    r_idx = int(np.argmin(s))
    m = Rheon(device="cpu", random_state=0).fit(X, root=r_idx)
    pt_before = m.pseudotime_.copy()
    tr_self = m.transform(X)
    assert np.allclose(m.pseudotime_, pt_before, equal_nan=True)
    assert float(np.nanmax(np.abs(tr_self["pseudotime"] - m.pseudotime_))) < 1e-12
    assert np.array_equal(tr_self["branch_labels"], m.branch_labels_)

    X_id = X[:300] + rng.normal(0, 0.02, (300, 30))
    X_ood = rng.standard_normal((300, 30)) * 0.5 + 8.0
    p_id = m.transform(X_id)["p_id"]
    p_ood = m.transform(X_ood)["p_id"]
    assert roc_auc_score(np.concatenate([np.ones(300), np.zeros(300)]), np.concatenate([p_id, p_ood])) > 0.99

    # Switch genes vs pan-pseudotime vs late terminal vs noise
    G = 80
    expr = rng.normal(0, 0.5, (N, G))
    sw_mask = np.zeros(G, dtype=bool); sw_mask[:8] = True
    dz_sig = np.where(br == 1, 1.0, np.where(br == 2, -1.0, 0.0)) * np.exp(-((s - 0.45) / 0.15) ** 2)
    for g in range(8): expr[:, g] += 3.0 * dz_sig
    for g in range(8, 30): expr[:, g] += 3.0 * s
    for g in range(30, 50): expr[:, g] += 3.0 * np.where((br == 1) & (s > 0.75), 1.0, 0.0)
    dr = m.driver_genes(expr)
    gs = np.max(np.abs(dr["scores"]), axis=1)
    assert average_precision_score(sw_mask, gs) > 0.95


def test_anndata_dropin_and_velocity_projection():
    """embed_anndata populates clean obs/obsm/uns keys and handles sparse CSR with empty last row."""
    anndata = pytest.importorskip("anndata")
    rng = np.random.default_rng(8)
    s = rng.uniform(0, 1, 400)
    Z = np.column_stack([3.0 * s, 0.6 * np.sin(3 * s)])
    X_pca = _embed(Z, 20, rng, 0.04)
    counts = rng.poisson(2.0, (400, 30)).astype(np.float32)
    counts[-1, :] = 0.0  # empty last CSR row!
    ad = anndata.AnnData(X=sp.csr_matrix(counts))
    ad.obsm["X_pca"] = X_pca
    ad.obsm["X_umap"] = Z
    ad, m = embed_anndata(ad, use_rep="X_pca", embedding_key="X_umap", root=int(np.argmin(s)), device="cpu")
    assert "rheon_pseudotime" in ad.obs and "rheon_velocity_umap" in ad.obsm
    assert np.all(np.isfinite(ad.obsm["rheon_velocity_umap"]))
    H = shannon_transcriptional_entropy(sp.csr_matrix([[1, 2, 0], [0, 0, 0], [3, 1, 1], [0, 0, 0]]))
    assert H.shape == (4,) and np.all(np.isfinite(H)) and H[1] == 0.0 and H[3] == 0.0


def test_cuda_cpu_parity_and_determinism():
    """CUDA and CPU agree closely and CUDA is bit-for-bit deterministic for identical random_state."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    rng = np.random.default_rng(9)
    N = 10_000
    s = rng.uniform(0, 1, N).astype(np.float32)
    br = np.where(s < 0.45, 0, rng.choice([1, 2], size=N))
    y = np.where(br == 0, rng.normal(0, 0.06, N), np.where(br == 1, 1.5 * (s - 0.45), -1.5 * (s - 0.45)) + rng.normal(0, 0.06, N)).astype(np.float32)
    X = _embed(np.column_stack([3.0 * s, y]), 30, rng, 0.04).astype(np.float32)
    r_idx = int(np.argmin(s))
    m_cpu = Rheon(device="cpu", random_state=0).fit(X, root=r_idx)
    m_g1 = Rheon(device="cuda", random_state=0).fit(X, root=r_idx)
    m_g2 = Rheon(device="cuda", random_state=0).fit(X, root=r_idx)
    fin_cg = np.isfinite(m_cpu.pseudotime_) & np.isfinite(m_g1.pseudotime_)
    assert fin_cg.mean() > 0.98 and float(spearmanr(m_cpu.pseudotime_[fin_cg], m_g1.pseudotime_[fin_cg])[0]) > 0.995
    assert np.array_equal(m_g1.sub_["lm_idx"], m_g2.sub_["lm_idx"])
    assert float(np.nanmax(np.abs(m_g1.pseudotime_ - m_g2.pseudotime_))) == 0.0


def test_edge_cases_validation_and_exact_invariances():
    """12-order scale invariance, rotation/translation invariance, constant abstention, and strict input validation."""
    rng = np.random.default_rng(10)
    s = rng.uniform(0, 1, 800)
    Z = np.column_stack([3.0 * s, 0.8 * np.sin(np.pi * s)])
    X = _embed(Z, 25, rng, 0.04)
    r_idx = int(np.argmin(s))
    m1 = Rheon(device="cpu", random_state=0).fit(X, root=r_idx)
    for sc_f in [1e-6, 1e-3, 1e3, 1e6]:
        ms = Rheon(device="cpu", random_state=0).fit(X * sc_f, root=r_idx)
        assert float(np.nanmax(np.abs(m1.pseudotime_ - ms.pseudotime_))) < 1e-9
    Q_rot, _ = np.linalg.qr(rng.standard_normal((25, 25)))
    mr = Rheon(device="cpu", random_state=0).fit(X @ Q_rot + 500.0, root=r_idx)
    assert float(np.nanmax(np.abs(m1.pseudotime_ - mr.pseudotime_))) < 1e-9

    # Constant input and unrooted isotropic Gaussian noise abstain cleanly
    assert Rheon(device="cpu", random_state=0).fit(np.ones((200, 15)) * 3.14).abstained_
    assert Rheon(device="cpu", random_state=0).fit(rng.standard_normal((600, 40))).abstained_

    # Strict validation
    X_sm = rng.standard_normal((100, 10))
    X_nan = X_sm.copy(); X_nan[0, 0] = np.nan
    with pytest.raises(ValueError): Rheon(device="cpu").fit(X_nan)
    with pytest.raises(ValueError): Rheon(device="cpu").fit(X_sm + 1j * X_sm)
    with pytest.raises(ValueError): Rheon(device="cpu").fit(X_sm, root=True)
    with pytest.raises(ValueError): Rheon(device="cpu").fit(X_sm, root=-1)
    with pytest.raises(ValueError): Rheon(device="cpu").fit(X_sm, root=np.arange(100))
    with pytest.raises(ValueError): Rheon(device="cpu").fit(X_sm, time_labels=np.concatenate([[np.inf], np.zeros(99)]))
    with pytest.raises(ValueError): Rheon(device="cpu").fit(X_sm, counts=[[1, 2]] * 10)


def test_sinkhorn_blas_exact_parity_with_log_domain():
    """Chizat-stabilized BLAS Sinkhorn matches pure log-domain reference to <1e-10 on all-landmark & stiff leaps."""
    from rheon.transport import solve_unbalanced_wfr_timecourse

    rng = np.random.default_rng(101)
    s = np.concatenate([rng.uniform(0.0, 1.0, 124), rng.uniform(2.5, 3.5, 123)])
    t_lab = np.concatenate([np.zeros(124), np.ones(123)])
    X = _embed(np.column_stack([s, rng.normal(0, 0.04, 247)]), 20, rng, 0.02)
    m = Rheon(device="cpu", random_state=0).fit(X, time_labels=t_lab)
    comp = m.sub_["components"][0]
    Dc = np.sqrt(np.maximum(comp["D2_c"], 0.0))
    cell_c = comp["cell_idx"]
    lm_c = comp["lm_idx"]
    a_lm = np.searchsorted(lm_c, m.sub_["argmax_lm"][cell_c])
    M = comp["M_c"]
    uniq_t = np.sort(np.unique(t_lab))
    rhos = np.zeros((len(uniq_t), M), dtype=np.float64)
    for k, tv in enumerate(uniq_t):
        r = np.bincount(a_lm[t_lab[cell_c] == tv], minlength=M).astype(np.float64)
        rhos[k] = np.maximum(r, 1e-12); rhos[k] /= rhos[k].sum()
    res = solve_unbalanced_wfr_timecourse(rhos, uniq_t, Dc, comp["K_c"], comp["mass_c"], comp["eps_c"], comp["d_c"])
    C = res["D_geo"] ** 2
    eps_bar = float(np.average(comp["eps_c"], weights=comp["mass_c"]))
    eps_ent = 2.0 * eps_bar
    tau_fr = res["delta_lms"] ** 2
    lam_ub = tau_fr / (tau_fr + eps_ent)
    K_log = -C / eps_ent
    u = np.zeros(M); v = np.zeros(M)
    la, lb = np.log(np.maximum(rhos[0], 1e-30)), np.log(np.maximum(rhos[1], 1e-30))
    for _ in range(5000):
        up = u
        u = lam_ub * (la - logsumexp(K_log + v[None, :], axis=1))
        v = lam_ub * (lb - logsumexp(K_log + u[:, None], axis=0))
        if float(np.max(np.abs(u - up))) < 1e-13:
            break
    lp = K_log + u[:, None] + v[None, :]
    Pi_ref = np.exp(lp - float(np.max(lp))); Pi_ref /= (Pi_ref.sum() + 1e-30)
    assert float(np.sum(np.abs(res["Pi_total"] - Pi_ref))) < 1e-10


def test_no_false_abstention_interior_root_and_large_n_shift():
    """Unrooted Y-trees never falsely abstain, interior root keeps both tips, and >50k +1e7 shift stays invariant."""
    rng = np.random.default_rng(55)
    for sd in range(4):
        r2 = np.random.default_rng(70 + sd)
        s_tr, s_a, s_b = r2.uniform(0, 1, 500), r2.uniform(0, 1, 500), r2.uniform(0, 1, 500)
        Z_y = np.vstack([
            np.column_stack([s_tr, r2.normal(0, 0.05, 500), 0.2 * np.sin(2 * s_tr)]),
            np.column_stack([1.0 + s_a * np.cos(0.7), s_a * np.sin(0.7) + r2.normal(0, 0.05, 500), 0.2 * np.sin(2 + s_a)]),
            np.column_stack([1.0 + s_b * np.cos(-0.7), s_b * np.sin(-0.7) + r2.normal(0, 0.05, 500), 0.2 * np.sin(2 + s_b)]),
        ])
        assert not Rheon(device="cpu", random_state=0).fit(_embed(Z_y, 40, r2, 0.04)).abstained_

    # Interior root on a 1D curve preserves both endpoint tips
    s_l = rng.uniform(0.0, 1.0, 1000)
    X_l = _embed(np.column_stack([4.0 * s_l, 0.6 * np.sin(np.pi * s_l)]), 25, rng, 0.04)
    m_mid = Rheon(device="cpu", random_state=0).fit(X_l, root=int(np.argmin(np.abs(s_l - 0.5))))
    assert m_mid.n_terminals_ == 2

    # +1e7 shift invariance above 50k cells via chunked float64 centering
    N_tr = 55_000
    s_tr = rng.uniform(0.0, 1.0, N_tr)
    X_tr = _embed(np.column_stack([3.0 * s_tr, 0.8 * np.sin(np.pi * s_tr)]), 15, rng, 0.05)
    r_tr = int(np.argmin(s_tr))
    m_b = Rheon(device="cpu", random_state=0).fit(X_tr, root=r_tr)
    m_s = Rheon(device="cpu", random_state=0).fit(X_tr + 1e7, root=r_tr)
    assert float(spearmanr(m_b.pseudotime_, m_s.pseudotime_)[0]) > 0.999


def test_timecourse_preserves_isolated_static_cluster_and_anndata_no_silent_counts_swap():
    """Verify timecourse + separate static Gaussian cluster flags the static cluster, and embed_anndata matches Rheon.fit."""
    anndata = pytest.importorskip("anndata")
    rng = np.random.default_rng(77)
    # 1. Branching 3-timepoint trajectory + separated 400-cell static Gaussian cluster
    s = rng.uniform(0.0, 1.0, 1200)
    br = np.where(s < 0.4, 0, rng.choice([1, 2], size=1200))
    y = np.where(br == 0, rng.normal(0, 0.05, 1200), np.where(br == 1, 1.5 * (s - 0.4), -1.5 * (s - 0.4)) + rng.normal(0, 0.05, 1200))
    X_traj = _embed(np.column_stack([3.0 * s, y]), 30, rng, 0.04)
    X_stat = rng.standard_normal((400, 30)) * 0.4 + 12.0
    X_mix = np.vstack([X_traj, X_stat])
    tl_mix = np.concatenate([np.floor(s * 3.0).clip(0, 2), rng.choice([0.0, 1.0, 2.0], size=400)])
    m_mix = Rheon(device="cpu", random_state=0).fit(X_mix, time_labels=tl_mix)
    assert m_mix.is_static_[1200:].mean() > 0.95, "Static Gaussian cluster beside timecourse must be flagged static!"
    assert m_mix.is_static_[:1200].mean() < 0.05 and float(spearmanr(s, m_mix.pseudotime_[:1200])[0]) > 0.90

    # 2. embed_anndata with log1p non-negative floats in adata.X produces exact same unrooted result as Rheon.fit(X_pca)
    ad = anndata.AnnData(X=np.log1p(rng.poisson(2.0, (1200, 25)).astype(np.float32)))
    ad.obsm["X_pca"] = X_traj
    m_direct = Rheon(device="cpu", random_state=0).fit(X_traj)
    _, m_ad = embed_anndata(ad, use_rep="X_pca", embedding_key=None, device="cpu", random_state=0)
    assert np.allclose(m_direct.pseudotime_, m_ad.pseudotime_, equal_nan=True)


def test_v040_bobrowski_kahle_blob_calibration_and_long_tail_lollipop():
    """Self-scaled Bobrowski-Kahle 2-D H^1 null produces zero false cycles on contractible blobs while preserving long-tail rings."""
    rng = np.random.default_rng(19)
    # 1. Contractible blobs with explicit root=0 so H^1 always runs (5-D Gaussian, 3-D cube, 4-D ball, 2-D disk)
    g4 = rng.standard_normal((1200, 4))
    Z_4ball = (g4 / np.linalg.norm(g4, axis=1, keepdims=True)) * (rng.uniform(0.0, 1.0, (1200, 1)) ** 0.25)
    for Z_blob in [
        rng.standard_normal((1200, 5)),
        rng.uniform(-1.0, 1.0, (1200, 3)),
        Z_4ball,
    ]:
        m_b = Rheon(device="cpu", random_state=0).fit(_embed(Z_blob, 30, rng, 0.03), root=0)
        assert m_b.n_cycles_ == 0

    # 2. Ring with a long tail (L = 4x radius) still detects the cycle cleanly!
    th = rng.uniform(0.0, 2 * np.pi, 1200)
    Z_tail = np.vstack([
        np.column_stack([np.cos(th) - 1.0, np.sin(th)]),
        np.column_stack([rng.uniform(0.0, 4.0, 1000), rng.normal(0.0, 0.05, 1000)]),
    ])
    m_t = Rheon(device="cpu", random_state=0).fit(_embed(Z_tail, 30, rng, 0.04))
    assert m_t.n_cycles_ == 1 and _phase_corr(th, m_t.cyclic_phase_[:1200]) > 0.90


def test_v040_disjoint_leap_two_fate_and_diamond_recovery():
    """Unified inter-slice geodesic WFR, within-slice Morse modes, and spectral resolvent recover disjoint leaps and diamonds."""
    rng = np.random.default_rng(14)
    Z0 = np.column_stack([rng.uniform(0.0, 0.5, 500), rng.normal(0.0, 0.06, 500)])
    Z1a = np.column_stack([rng.uniform(2.0, 2.5, 300), 1.5 + rng.normal(0.0, 0.06, 300)])
    Z1b = np.column_stack([rng.uniform(2.0, 2.5, 300), -1.5 + rng.normal(0.0, 0.06, 300)])
    Z2a = np.column_stack([rng.uniform(4.0, 4.5, 300), 2.5 + rng.normal(0.0, 0.06, 300)])
    Z2b = np.column_stack([rng.uniform(4.0, 4.5, 300), -2.5 + rng.normal(0.0, 0.06, 300)])
    Z = np.vstack([Z0, Z1a, Z1b, Z2a, Z2b])
    tl = np.concatenate([np.zeros(500), np.ones(600), np.full(600, 2.0)])
    m = Rheon(device="cpu", random_state=0).fit(_embed(Z, 30, rng, 0.04), time_labels=tl)
    assert not m.abstained_ and m.n_roots_ == 1 and m.n_terminals_ == 2
    assert float(spearmanr(Z[:, 0], m.pseudotime_)[0]) > 0.88
    p_a = float(m.fate_probs_[1100:1400, 0].mean())
    p_b = float(m.fate_probs_[1400:1700, 0].mean())
    assert abs(p_a - p_b) > 0.85

def torch_available() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def test_v041_cpu_cuda_exact_parity_and_median_guarded_potency():
    """Exact CPU==CUDA landmark/pseudotime parity (N<=50k) and median-guarded potency partitioning."""
    rng = np.random.default_rng(41)
    # 1. Exact CPU vs CUDA parity on a 20,000-cell multi-branch dataset (where N >= 16384 streaming path triggers!)
    s = rng.uniform(0.0, 1.0, 20000)
    br = np.where(s < 0.4, 0, rng.choice([1, 2], size=20000))
    y = np.where(br == 0, rng.normal(0, 0.06, 20000), np.where(br == 1, 1.5 * (s - 0.4), -1.5 * (s - 0.4)) + rng.normal(0, 0.06, 20000))
    X_big = _embed(np.column_stack([3.0 * s, y, 0.5 * np.sin(np.pi * s)]), 30, rng, 0.04).astype(np.float32)
    r_idx = int(np.argmin(s))
    m_cpu = Rheon(device="cpu", random_state=0).fit(X_big, root=r_idx)
    if torch_available():
        m_gpu = Rheon(device="cuda", random_state=0).fit(X_big, root=r_idx)
        assert np.array_equal(m_cpu.sub_["lm_idx"], m_gpu.sub_["lm_idx"])
        assert m_cpu.n_roots_ == m_gpu.n_roots_ and m_cpu.n_terminals_ == m_gpu.n_terminals_
        assert float(np.nanmax(np.abs(m_cpu.pseudotime_ - m_gpu.pseudotime_))) < 1e-10

    # 2. Median-guarded potency partitioning: one terminal has an extreme low-entropy drop (like erythroid globin),
    #    second terminal has mildly below-median entropy, true root has high entropy -> MUST keep 1 root & 2 terminals!
    s_tr, s_a, s_b = rng.uniform(0, 1, 500), rng.uniform(0, 1, 500), rng.uniform(0, 1, 500)
    Z_y = np.vstack([
        np.column_stack([s_tr, rng.normal(0, 0.05, 500)]),
        np.column_stack([1.0 + s_a * np.cos(0.7), s_a * np.sin(0.7) + rng.normal(0, 0.05, 500)]),
        np.column_stack([1.0 + s_b * np.cos(-0.7), s_b * np.sin(-0.7) + rng.normal(0, 0.05, 500)]),
    ])
    # Root near 7.6, branch A drops mildly to 6.85 (still below trunk median 7.05), branch B plunges to 5.5!
    pot = np.concatenate([
        7.6 - 0.6 * s_tr,
        7.0 - 0.15 * s_a,
        7.0 - 1.5 * s_b,
    ])
    X_y = _embed(Z_y, 25, rng, 0.04)
    m_pot = Rheon(device="cpu", random_state=0).fit(X_y, potency_prior=pot)
    assert not m_pot.abstained_ and m_pot.n_roots_ == 1 and m_pot.n_terminals_ == 2
    t_true = np.concatenate([s_tr, 1.0 + s_a, 1.0 + s_b])
    assert float(spearmanr(t_true, m_pot.pseudotime_, nan_policy="omit")[0]) > 0.95

    # 3. 5:1 asymmetric-branch potency tree AND upper-tail-root potency preserve 1 root & 2 terminals
    s_tr2, s_a2, s_b2 = rng.uniform(0, 1, 400), rng.uniform(0, 2.0, 1500), rng.uniform(0, 0.7, 300)
    Z_asym = np.vstack([
        np.column_stack([s_tr2, rng.normal(0, 0.05, 400)]),
        np.column_stack([1.0 + s_a2 * np.cos(0.7), s_a2 * np.sin(0.7) + rng.normal(0, 0.05, 1500)]),
        np.column_stack([1.0 + s_b2 * np.cos(-0.7), s_b2 * np.sin(-0.7) + rng.normal(0, 0.05, 300)]),
    ])
    t_asym = np.concatenate([s_tr2, 1.0 + s_a2, 1.0 + s_b2])
    m_asym = Rheon(device="cpu", random_state=0).fit(_embed(Z_asym, 25, rng, 0.04), potency_prior=np.exp(-0.5 * t_asym))
    assert m_asym.n_roots_ == 1 and m_asym.n_terminals_ == 2
    assert float(spearmanr(t_asym, m_asym.pseudotime_, nan_policy="omit")[0]) > 0.98

    # 4. Constant potency_prior marks orientation_identifiable=False cleanly
    m_const_p = Rheon(device="cpu", random_state=0).fit(X_y, potency_prior=np.ones(len(X_y)))
    assert not m_const_p.components_[0]["orientation_identifiable"]


def test_v041_low_dim_manifolds_no_false_abstention_and_nulls_abstain():
    """Single unified Gaussian-null law with exact zero-padding isometry: full-rank stars, crosses, and circles do not abstain, while Gaussians abstain across all D."""
    rng = np.random.default_rng(42)
    # 1. 2-D convex 3-branch tree (no ambient padding!)
    pts = [rng.normal(0.0, 0.40, (200, 2))]
    for ang in [0.0, 2 * np.pi / 3, 4 * np.pi / 3]:
        d = np.array([np.cos(ang), np.sin(ang)])
        pts += [rng.normal(st * 1.8 * d, 0.40, (200, 2)) for st in (1, 2)]
        t = rng.uniform(0.0, 3.6, (100, 1))
        pts.append(t * d + rng.normal(0.0, 0.28, (100, 2)))
    X_3br = np.vstack(pts).astype(np.float32)
    m_3br = Rheon(device="cpu", random_state=42).fit(X_3br)
    assert not m_3br.abstained_ and m_3br.n_terminals_ >= 2
    m_3br_r = Rheon(device="cpu", random_state=42).fit(X_3br, root=0)
    assert not m_3br_r.abstained_ and m_3br_r.n_terminals_ == 3

    # 2. 2-D noiseless circle
    th = rng.uniform(0.0, 2 * np.pi, 1000)
    m_c2 = Rheon(device="cpu", random_state=0).fit(np.column_stack([np.cos(th), np.sin(th)]).astype(np.float32))
    assert not m_c2.abstained_ and m_c2.n_cycles_ == 1 and m_c2.n_terminals_ == 0

    # 3. Gaussian nulls abstain cleanly across ALL dimensions (D = 2, 3, 5, 50)
    for d_g in (2, 3, 5, 50):
        assert Rheon(device="cpu", random_state=42).fit(rng.normal(0.0, 1.0, (1200, d_g)).astype(np.float32)).abstained_

    # 4. Dimension-free full-rank 4-D & 6-D stars AND antipodal +- crosses (D=2, 4) do NOT falsely abstain
    for d_star in (4, 6):
        pts_s = [rng.normal(0.0, 0.12, (200, d_star))]
        for j in range(d_star):
            e_j = np.zeros(d_star); e_j[j] = 1.0
            pts_s.append(rng.uniform(0.0, 3.0, (200, 1)) * e_j + rng.normal(0.0, 0.15, (200, d_star)))
        m_st = Rheon(device="cpu", random_state=0).fit(np.vstack(pts_s).astype(np.float32), root=0)
        assert not m_st.abstained_ and m_st.n_terminals_ >= d_star - 1
    for d_cr in (3, 4):
        pts_c = [rng.uniform(-3.0, 3.0, (300, 1)) * np.eye(d_cr)[j] + rng.normal(0.0, 0.10, (300, d_cr)) for j in range(d_cr)]
        assert not Rheon(device="cpu", random_state=0).fit(np.vstack(pts_c).astype(np.float32)).abstained_
    pts_c2 = [rng.uniform(-3.0, 3.0, (500, 1)) * np.eye(2)[j] + rng.normal(0.0, 0.10, (500, 2)) for j in range(2)]
    assert not Rheon(device="cpu", random_state=0).fit(np.vstack(pts_c2).astype(np.float32), root=0).abstained_

    # 5. Exact zero-padding isometric invariance (appending zero columns never flips abstention or pseudotime!)
    for X_raw in [
        rng.normal(0.0, 1.0, (1000, 3)).astype(np.float32),
        X_3br,
    ]:
        X_pad = np.hstack([X_raw, np.zeros((len(X_raw), 47), dtype=np.float32)])
        m_raw = Rheon(device="cpu", random_state=0).fit(X_raw)
        m_pad = Rheon(device="cpu", random_state=0).fit(X_pad)
        assert m_raw.abstained_ == m_pad.abstained_
        if not m_raw.abstained_:
            assert float(np.nanmax(np.abs(m_raw.pseudotime_ - m_pad.pseudotime_))) < 1e-9


def test_explicit_int_root_matches_mask_after_wfr_component_merge():
    """An explicit integer root in a non-first merged temporal component must match the equivalent boolean mask."""
    t = np.repeat([0, 1], 32)
    X = np.zeros((64, 5), dtype=np.float64)
    X[:, 0] = np.tile(np.linspace(0.0, 1.0, 32), 2) + 2.0 * t
    m_int = Rheon(device="cpu", random_state=0).fit(X, time_labels=t, root=32)
    m_mask = Rheon(device="cpu", random_state=0).fit(X, time_labels=t, root=(np.arange(64) == 32))
    assert m_int.sub_["n_components"] == 2 and len(m_int.components_) == 1
    assert np.array_equal(m_int.roots_, m_mask.roots_)
    assert np.array_equal(m_int.terminals_, m_mask.terminals_)
    assert np.allclose(m_int.pseudotime_, m_mask.pseudotime_, atol=1e-12)


def test_marchenko_pastur_median_matches_analytical_cdf_and_noise_scale():
    """MP bulk median must invert the MP CDF (decreasing in beta) so sigma_mp^2 is unbiased."""
    from scipy.integrate import quad
    from rheon.geometry import gavish_donoho_denoise, marchenko_pastur_median_approx

    for beta in (1e-4, 0.05, 0.25, 0.5, 0.9, 1.0):
        mu = marchenko_pastur_median_approx(beta)
        lo, hi = (1.0 - np.sqrt(beta)) ** 2, (1.0 + np.sqrt(beta)) ** 2
        assert lo <= mu <= hi
        pdf = lambda x: np.sqrt(max((hi - x) * (x - lo), 0.0)) / (2.0 * np.pi * beta * x)
        cdf_at_mu, _ = quad(pdf, lo, mu)
        assert abs(cdf_at_mu - 0.5) < 1e-6, f"beta={beta}: mu={mu}, cdf={cdf_at_mu}"

    # Unbiased noise variance recovery on a rank-3 spiked unit-variance Gaussian matrix (beta = 0.5).
    rng = np.random.default_rng(0)
    U = rng.standard_normal((512, 3))
    V = rng.standard_normal((3, 256))
    X = 3.0 * (U @ V) + rng.standard_normal((512, 256))
    res = gavish_donoho_denoise(X)
    est_var = float(res["sigma_mp2"]) * float(res["rms_scale"]) ** 2
    assert res["r_gd"] == 3
    assert abs(est_var - 1.0) < 0.08, f"expected unit noise variance, got {est_var:.4f}"


def test_v050_calibrated_orientation_identifiability_and_depth_unbiased_entropy():
    """Calibrated FWER orientation_identifiable stops false positives on undirected lineages & shuffled priors, and streaming Renyi-2 entropy is depth-unbiased."""
    from rheon.drivers import shannon_transcriptional_entropy

    rng = np.random.default_rng(50)
    # 1. Undirected symmetric T0->T1 lineage with symmetric Poisson counts (true entropy identical at both ends)
    N, G = 1000, 160
    t_true = rng.uniform(0.0, 1.0, N)
    rates = np.zeros((N, G), dtype=np.float64)
    rates[:, :80] = 0.5 + 4.0 * t_true[:, None]
    rates[:, 80:] = 0.5 + 4.0 * (1.0 - t_true)[:, None]
    counts = rng.poisson(rates).astype(np.float32)
    X_log = np.log1p(counts / np.maximum(counts.sum(axis=1, keepdims=True), 1.0) * 1e4)
    U, s, _ = np.linalg.svd(X_log - X_log.mean(0, keepdims=True), full_matrices=False)
    X_pca = (U[:, :20] * s[:20]).astype(np.float32)

    fp_sym = sum(
        int(Rheon(device="cpu", random_state=sd).fit(X_pca, counts=counts).components_[0].get("orientation_identifiable", False))
        for sd in range(6)
    )
    assert fp_sym <= 1

    # 2. Exact row-permutation invariance (canonical cell ordering!)
    perm = rng.permutation(N)
    m0 = Rheon(device="cpu", random_state=0).fit(X_pca, counts=counts)
    mp = Rheon(device="cpu", random_state=0).fit(X_pca[perm], counts=counts[perm])
    assert float(np.nanmax(np.abs(m0.pseudotime_[perm] - mp.pseudotime_))) < 1e-9

    # 3. Shuffled potency prior on a Y-tree must NOT falsely certify orientation_identifiable
    s_tr, s_a, s_b = rng.uniform(0, 1, 350), rng.uniform(0, 1, 350), rng.uniform(0, 1, 350)
    Zy = np.vstack([
        np.column_stack([s_tr, rng.normal(0, 0.05, 350)]),
        np.column_stack([1.0 + s_a * np.cos(0.7), s_a * np.sin(0.7) + rng.normal(0, 0.05, 350)]),
        np.column_stack([1.0 + s_b * np.cos(-0.7), s_b * np.sin(-0.7) + rng.normal(0, 0.05, 350)]),
    ]).astype(np.float32)
    fp_shuf = sum(
        int(Rheon(device="cpu", random_state=0).fit(Zy, potency_prior=np.random.default_rng(200 + i).standard_normal(len(Zy))).components_[0].get("orientation_identifiable", False))
        for i in range(15)
    )
    assert fp_shuf <= 2

    # 4. Real monotonic potency prior IS certified orientation_identifiable=True
    t_y = np.concatenate([s_tr, 1.0 + s_a, 1.0 + s_b])
    m_real = Rheon(device="cpu", random_state=0).fit(Zy, potency_prior=np.exp(-0.5 * t_y))
    assert m_real.components_[0]["orientation_identifiable"] is True
    assert float(spearmanr(t_y, m_real.pseudotime_)[0]) > 0.95

    # 5. Streaming unbiased Renyi-2 entropy has near-zero library-size bias on constant-profile Zipfian counts
    w_g = 1.0 / (np.arange(1, 501) ** 1.1)
    p_tr = w_g / w_g.sum()
    libs = rng.integers(400, 2500, size=1000)
    C_sp = sp.csr_matrix(np.vstack([rng.multinomial(int(L), p_tr) for L in libs]))
    H_est = shannon_transcriptional_entropy(C_sp)
    assert abs(float(spearmanr(H_est, libs)[0])) < 0.15


def test_v050_kritchman_nadler_mp_rank_invariance():
    """Self-consistent Kritchman-Nadler MP denoising recovers exact true rank invariant to supplied PC count D > r_true + 2, with zero false spikes on Gaussians."""
    from rheon.geometry import gavish_donoho_denoise

    rng = np.random.default_rng(51)
    Z12 = (rng.uniform(0.0, 1.0, (1200, 12)) - 0.5) * np.geomspace(4.0, 0.6, 12)[None, :]
    Q80, _ = np.linalg.qr(rng.standard_normal((80, 12)))
    for sig_n in (0.05, 0.10):
        X80_s = Z12 @ Q80.T + np.random.default_rng(51).normal(0.0, sig_n, (1200, 80))
        Up_s, sp_s, _ = np.linalg.svd(X80_s - X80_s.mean(0, keepdims=True), full_matrices=False)
        Xpcs_s = Up_s * sp_s[None, :]
        # Exact rank 12 invariant across PC15..PC80 (v0.4.1 truncated PC15->5, PC20->7)
        for dp in (15, 20, 30, 50, 80):
            assert gavish_donoho_denoise(Xpcs_s[:, :dp], seed=0, device="cpu")["r_gd"] == 12
    # Pure Gaussian noise still yields r_mp == 0
    assert gavish_donoho_denoise(rng.standard_normal((1200, 20)), seed=0, device="cpu")["r_mp"] == 0


def test_v050_1d_gaussian_calibration_megascale_enrichment_and_time_orientation():
    """1-D Gaussians abstain cleanly up to N=6,000, strong potency on plain arcs certifies orientation_identifiable=True, shuffled time_labels stay calibrated, and megascale streaming enrichment captures a rare separated lineage."""
    rng = np.random.default_rng(52)
    # 1. Pure 1-D Gaussians at N = 3,000 and N = 6,000 abstain cleanly (no bandwidth-cap fragmentation)
    for n_g in (3000, 6000):
        mg = Rheon(device="cpu", random_state=0).fit(rng.standard_normal((n_g, 1)).astype(np.float32))
        assert mg.abstained_ and mg.n_cycles_ == 0 and float(np.mean(mg.is_static_)) == 1.0

    # 2. Plain curved arc with strong monotonic potency prior certifies orientation_identifiable=True
    sa = rng.uniform(0.0, 1.0, 1000)
    Xa = (np.column_stack([4.0 * sa, 1.2 * np.sin(np.pi * sa)]) + rng.normal(0.0, 0.05, (1000, 2))).astype(np.float32)
    ma = Rheon(device="cpu", random_state=0).fit(Xa, potency_prior=np.exp(-2.0 * sa))
    assert ma.components_[0]["orientation_identifiable"] is True
    assert float(spearmanr(sa, ma.pseudotime_)[0]) > 0.99

    # 3. Shuffled uninformative time_labels on a Y-tree must NOT falsely certify orientation_identifiable
    s_tr, s_a, s_b = rng.uniform(0, 1, 350), rng.uniform(0, 1, 350), rng.uniform(0, 1, 350)
    Zy = np.vstack([
        np.column_stack([s_tr, rng.normal(0, 0.05, 350)]),
        np.column_stack([1.0 + s_a * np.cos(0.7), s_a * np.sin(0.7) + rng.normal(0, 0.05, 350)]),
        np.column_stack([1.0 + s_b * np.cos(-0.7), s_b * np.sin(-0.7) + rng.normal(0, 0.05, 350)]),
    ]).astype(np.float32)
    fp_t = sum(
        int(Rheon(device="cpu", random_state=0).fit(Zy, time_labels=np.random.default_rng(300 + k).integers(0, 3, size=len(Zy)).astype(float)).components_[0].get("orientation_identifiable", False))
        for k in range(15)
    )
    assert fp_t <= 2

    # 4. Megascale N = 55,000 streaming RPCholesky + residual enrichment covers a rare 0.4% separated lineage
    sm = rng.uniform(0.0, 1.0, 54_780)
    sr = rng.uniform(0.0, 1.0, 220)
    X_big = np.vstack([
        np.column_stack([4.0 * sm, 0.5 * np.sin(np.pi * sm)]) + rng.normal(0.0, 0.06, (len(sm), 2)),
        np.column_stack([4.0 * sr, 8.0 + 0.5 * np.sin(np.pi * sr)]) + rng.normal(0.0, 0.06, (len(sr), 2)),
    ]).astype(np.float32)
    mb = Rheon(device="cpu", random_state=0).fit(X_big)
    assert int(np.sum(mb.sub_["lm_idx"] >= len(sm))) >= 4
    assert mb.sub_["n_components"] >= 2 and mb.fate_probs_.dtype == np.float32


def test_v050_sparse_backed_continuous_time_driver_fdr_and_static_velocity_zero():
    """Sparse CSR parity, backed='r' AnnData support, continuous float time_labels, driver FDR, static velocity=0, and global fate_offset."""
    import tempfile

    rng = np.random.default_rng(53)
    s_tr, s_a, s_b = rng.uniform(0, 1, 350), rng.uniform(0, 1, 350), rng.uniform(0, 1, 350)
    Zy = np.vstack([
        np.column_stack([s_tr, rng.normal(0, 0.05, 350)]),
        np.column_stack([1.0 + s_a * np.cos(0.7), s_a * np.sin(0.7) + rng.normal(0, 0.05, 350)]),
        np.column_stack([1.0 + s_b * np.cos(-0.7), s_b * np.sin(-0.7) + rng.normal(0, 0.05, 350)]),
    ]).astype(np.float32)
    t_cont = np.concatenate([s_tr, 1.0 + s_a, 1.0 + s_b]) + rng.normal(0, 0.015, len(Zy))

    # 1. Sparse CSR == Dense parity
    m_dn = Rheon(device="cpu", random_state=0).fit(Zy, root=int(np.argmin(s_tr)))
    m_sp = Rheon(device="cpu", random_state=0).fit(sp.csr_matrix(Zy), root=int(np.argmin(s_tr)))
    assert float(np.nanmax(np.abs(m_dn.pseudotime_ - m_sp.pseudotime_))) < 1e-10

    # 2. Continuous float time_labels (1,050 unique values) auto-binned into bounded Sinkhorn slices
    m_ct = Rheon(device="cpu", random_state=0).fit(Zy, time_labels=t_cont)
    assert len(m_ct.sub_["uniq_t"]) <= 64
    assert float(spearmanr(t_cont, m_ct.pseudotime_)[0]) > 0.95
    assert "converged" in m_ct.summary()

    # 3. Driver genes return calibrated p_values and BH q_values separating true switch gene from noise
    expr_sw = np.column_stack([
        np.where(np.arange(len(Zy)) >= 350, np.where(np.arange(len(Zy)) < 700, 3.0, 0.0), 1.5) + rng.normal(0, 0.2, len(Zy)),
        rng.normal(0, 1.0, (len(Zy), 39)),
    ])
    dg = m_dn.driver_genes(sp.csr_matrix(expr_sw))
    assert dg["p_values"].shape == (40, 2) and dg["q_values"].shape == (40, 2)
    assert float(dg["q_values"][0].min()) < 1e-6 and float(np.median(dg["q_values"][1:])) > 0.2

    # 4. Velocity strictly zero on static cells in both fit() and transform(), and global branch_labels_ offset
    X_stat = rng.normal(25.0, 0.4, (300, 2)).astype(np.float32)
    X_mix = np.vstack([Zy, X_stat])
    m_mix = Rheon(device="cpu", random_state=0).fit(X_mix, root=int(np.argmin(s_tr)))
    assert np.any(m_mix.is_static_)
    assert float(np.max(np.abs(m_mix.velocity_[m_mix.is_static_]))) == 0.0
    tr_mix = m_mix.transform(X_stat[:40])
    assert float(np.max(np.abs(tr_mix["velocity"][tr_mix["is_static"]]))) == 0.0

    # 5. Backed read-only .h5ad support via embed_anndata
    anndata = pytest.importorskip("anndata")
    with tempfile.TemporaryDirectory() as td:
        h5p = f"{td}/backed_test.h5ad"
        ad_w = anndata.AnnData(X=sp.csr_matrix(rng.poisson(2.0, (len(Zy), 20)).astype(np.float32)))
        ad_w.obsm["X_pca"] = Zy
        ad_w.write_h5ad(h5p)
        ad_r = anndata.read_h5ad(h5p, backed="r")
        try:
            _, m_bk = embed_anndata(ad_r, use_rep="X_pca", root=int(np.argmin(s_tr)), device="cpu")
            assert float(spearmanr(t_cont, m_bk.pseudotime_)[0]) > 0.95
        finally:
            ad_r.file.close()


def test_backed_sparse_anndata_fit_counts_and_transform(tmp_path):
    """Verify backed CSR/CSC AnnData X works in fit(), counts=, and transform() with exact in-memory parity."""
    anndata = pytest.importorskip("anndata")
    rng = np.random.default_rng(7)
    N, D = 240, 40
    t = np.linspace(0.0, 1.0, N)
    emb = np.column_stack([3.0 * t, np.sin(np.pi * t), rng.normal(0.0, 0.05, size=(N, 4))])
    centers = np.linspace(0.0, 1.0, D)
    rates = 8.0 * np.exp(-0.5 * ((t[:, None] - centers[None, :]) / 0.18) ** 2)
    X_counts = rng.poisson(rates).astype(np.float32)

    for fmt, ctor in (("csr", sp.csr_matrix), ("csc", sp.csc_matrix)):
        X_sp = ctor(X_counts)
        h5_path = tmp_path / f"backed_{fmt}.h5ad"
        anndata.AnnData(X=X_sp).write_h5ad(h5_path)
        ab = anndata.read_h5ad(h5_path, backed="r")
        try:
            m_mem = Rheon(random_state=0).fit(X_sp)
            m_bk = Rheon(random_state=0).fit(ab.X)
            assert np.all(np.isfinite(m_bk.pseudotime_))
            assert np.allclose(m_mem.pseudotime_, m_bk.pseudotime_, atol=1e-12)

            tr_mem = m_mem.transform(X_sp)
            tr_bk = m_bk.transform(ab.X)
            assert np.allclose(tr_mem["pseudotime"], tr_bk["pseudotime"], atol=1e-12)

            mc_mem = Rheon(random_state=0).fit(emb, counts=X_sp)
            mc_bk = Rheon(random_state=0).fit(emb, counts=ab.X)
            assert np.all(np.isfinite(mc_bk.pseudotime_))
            assert np.allclose(mc_mem.pseudotime_, mc_bk.pseudotime_, atol=1e-12)
        finally:
            ab.file.close()


def test_v060_lambert_w_pilot_and_s3_scale_permutation_invariance():
    """Asymmetric self-included Berry-Harlim pilot avoids Lambert-W collapse at K=50, 200; N>16384 1e-5 scale is permutation-invariant."""
    from scipy.spatial.distance import cdist
    from rheon.geometry import _berry_harlim_pilot, local_berry_harlim_bandwidths, _first_persistent_peak_1d

    rng = np.random.default_rng(60)
    for K in (50, 200):
        centers = rng.standard_normal((K, 50))
        centers /= np.linalg.norm(centers, axis=1, keepdims=True)
        centers *= 10.0
        parts = []
        for k in range(K):
            v = rng.standard_normal(50)
            v /= np.linalg.norm(v)
            parts.append(centers[k] + rng.uniform(0.0, 1.0, 40)[:, None] * v[None, :] + rng.normal(0.0, 0.02, (40, 50)))
        X_raw = np.vstack(parts)
        rms = float(np.sqrt(np.mean(np.sum((X_raw - X_raw.mean(0)) ** 2, axis=1))))
        D2_in = cdist(parts[0], parts[0], "sqeuclidean") / (rms ** 2)
        eps_in = float(np.median(D2_in[D2_in > 0]) / 4.0)
        Xp = (X_raw[rng.permutation(len(X_raw))] - X_raw.mean(0)) / rms
        ep, _ = _berry_harlim_pilot(Xp[: min(len(Xp), 4096)])
        assert ep / eps_in < 5.0, f"K={K} pilot collapsed: {ep / eps_in:.1f}x"
        Zp = (np.vstack([p[:6] for p in parts]) - X_raw.mean(0)) / rms
        ea, _, _ = local_berry_harlim_bandwidths(Zp, np.ones(len(Zp)) / len(Zp), ep, sigma_mp2=0.0)
        assert float(np.median(ea)) / eps_in < 5.0, f"K={K} local BH collapsed: {np.median(ea) / eps_in:.1f}x"

    # 1-D persistence picks first persistent peak over taller second peak, and argmax on unimodal
    d_bimod = np.array([0.1, 0.5, 1.8, 0.2, 0.05, 0.3, 4.5, 1.2, 0.2])
    assert _first_persistent_peak_1d(d_bimod) == 2
    d_unimod = np.array([0.1, 0.4, 1.2, 2.5, 1.8, 0.6, 0.1])
    assert _first_persistent_peak_1d(d_unimod) == 3

    # S3: N = 20,000 preserves exact 1e-5 scale invariance and high permutation consistency
    N3 = 20_000
    s3 = rng.uniform(0.0, 1.0, N3)
    X_s3_raw = _embed(np.column_stack([3.0 * s3, 0.6 * np.sin(np.pi * s3)]), 20, rng, 0.04)
    X_s3 = X_s3_raw * 1e-5
    perm = rng.permutation(N3)
    r3 = int(np.argmin(s3))
    r3p = int(np.where(perm == r3)[0][0])
    m_raw = Rheon(device="cpu", random_state=0).fit(X_s3_raw, root=r3)
    m0 = Rheon(device="cpu", random_state=0).fit(X_s3, root=r3)
    mp = Rheon(device="cpu", random_state=0).fit(X_s3[perm], root=r3p)
    assert float(np.max(np.abs(m_raw.sub_["gd"]["X_den"] - m0.sub_["gd"]["X_den"]))) < 1e-12
    assert float(spearmanr(m0.pseudotime_[perm], mp.pseudotime_)[0]) > 0.99


def test_v060_doob_h_transform_hierarchical_tree_and_switch_genes():
    """Exact Doob h-transform committors eliminate hierarchical Gromov-core inversion and Arm-A switch-gene blindness."""
    from scipy.sparse.csgraph import shortest_path
    from rheon.tpt import solve_tpt_and_pseudotime
    from rheon.drivers import score_switch_genes

    h = 0.2
    edges, coords = [], [(0.0, 0.0)]

    def _chain(start, n_steps, dx, dy):
        cur, out = start, []
        for _ in range(n_steps):
            nxt = len(coords)
            coords.append((coords[cur][0] + dx, coords[cur][1] + dy))
            edges.append((cur, nxt))
            out.append(nxt)
            cur = nxt
        return out

    trunk = _chain(0, 10, h, 0.0)
    b1 = trunk[-1]
    arm_a = _chain(b1, 50, h, h)
    trunk_bc = _chain(b1, 40, h, -h)
    b2 = trunk_bc[-1]
    arm_b = _chain(b2, 2, h, 0.2 * h)
    arm_c = _chain(b2, 2, h, -0.2 * h)

    V = len(coords)
    Zc = np.array(coords, dtype=np.float64)
    A = np.zeros((V, V), dtype=np.float64)
    for u, v in edges:
        A[u, v] = A[v, u] = 1.0
    deg = A.sum(axis=1, keepdims=True)
    P = 0.5 * (np.eye(V) + A / deg)
    pi = deg[:, 0] / deg.sum()
    edge_mask = A > 0
    edge_len = np.where(edge_mask, h, np.inf)
    D_geo = shortest_path(sp.csr_matrix(A * h), directed=False)

    res = solve_tpt_and_pseudotime(P, pi, D_geo, edge_mask, edge_len, [0], [arm_a[-1], arm_b[-1], arm_c[-1]], Zc)
    fp = res["fate_probs"]
    # Exact [1/3, 1/3, 1/3] at root and B1 (v0.5.0 Gromov cores produced [0.9529, 0.0235, 0.0235]!)
    assert np.allclose(fp[0], [1.0 / 3.0] * 3, atol=1e-4)
    assert np.allclose(fp[b1], [1.0 / 3.0] * 3, atol=1e-4)
    assert float(np.mean(fp[arm_a, 0] > 0.999)) < 0.05

    # Early switch genes on Arm A are recovered (v0.5.0 Gromov cores clamped 98% of Arm A -> AUROC 0.01)
    rng = np.random.default_rng(61)
    n_per = 15
    nh = np.repeat(np.arange(V), n_per)
    expr = rng.normal(0.0, 0.5, (len(nh), 60))
    sw = np.zeros(60, dtype=bool)
    sw[:6] = True
    expr[np.isin(nh, arm_a[2:18]), :6] += 3.0
    expr[:, 6:20] += (2.0 * res["pseudotime"][nh] / max(float(res["pseudotime"].max()), 1e-6))[:, None]
    scores = score_switch_genes(expr, nh, res["pseudotime"], fp)
    assert float(roc_auc_score(sw, scores[:, 0])) > 0.98

    # Committed-only landmarks (zero uncommitted support) must return score 0 / p = 1 (no fallback cliff)
    fp_comm = np.tile([0.9, 0.1], (80, 1))
    fp_comm[40:] = [0.1, 0.9]
    nh_c = np.repeat(np.arange(80), 5)
    expr_c = rng.normal(0.0, 0.3, (400, 10))
    expr_c[:200, :3] += 4.0
    sc_c, pv_c, _ = score_switch_genes(expr_c, nh_c, np.linspace(0.0, 1.0, 80), fp_comm, return_stats=True)
    assert np.allclose(sc_c, 0.0) and np.allclose(pv_c, 1.0)

    # Exactly 2 uncommitted landmarks on pure noise (df < 1) must stay p = 1, q = 1 (no 100% FDR from df floor)
    fp_two = fp_comm.copy()
    fp_two[0] = [0.45, 0.55]
    fp_two[1] = [0.55, 0.45]
    expr_null = rng.standard_normal((400, 100))
    _, pv_two, qv_two = score_switch_genes(expr_null, nh_c, np.linspace(0.0, 1.0, 80), fp_two, return_stats=True)
    assert np.allclose(pv_two, 1.0) and np.allclose(qv_two, 1.0)


def test_v060_finite_time_tpt_dt_scaling_and_velocity_tilt():
    """Finite-time TPT runs cleanly at T=16, uneven dt_k, and actively tilts WFR when velocity_prior aligns with time."""
    rng = np.random.default_rng(62)
    # 1. T=16 chain (beyond v0.5.0 stationary-dist 1e-30 collapse wall)
    T_n, m_per = 16, 40
    ts = np.repeat(np.arange(T_n, dtype=float), m_per)
    s_true = ts / (T_n - 1) + rng.normal(0.0, 0.01, len(ts))
    Z = np.column_stack([8.0 * s_true, 0.4 * np.sin(3.0 * np.pi * s_true) + rng.normal(0.0, 0.04, len(ts))])
    m = Rheon(device="cpu", random_state=0).fit(_embed(Z, 20, rng, 0.03), time_labels=ts)
    assert np.all(np.isfinite(m.pseudotime_)) and float(spearmanr(s_true, m.pseudotime_)[0]) > 0.99

    # 2. Aligned velocity_prior actively tilts WFR when combined with time_labels (v0.5.0 silently dropped it)
    sv = rng.uniform(0.0, 1.0, 900)
    Zv = np.column_stack([4.0 * sv, 0.4 * np.sin(3.0 * sv) + rng.normal(0.0, 0.05, 900)])
    Qv, _ = np.linalg.qr(rng.standard_normal((20, 2)))
    Xv = Zv @ Qv.T + rng.normal(0.0, 0.03, (900, 20))
    tlv = np.floor(sv * 3.0).clip(0, 2)
    V_al = np.column_stack([np.ones(900), np.zeros(900)]) @ Qv.T
    m_base = Rheon(device="cpu", random_state=0).fit(Xv, time_labels=tlv)
    m_al = Rheon(device="cpu", random_state=0).fit(Xv, time_labels=tlv, velocity_prior=V_al)
    m_inv = Rheon(device="cpu", random_state=0).fit(Xv, time_labels=tlv, velocity_prior=-V_al)
    # Model-level check: per-component re-solve with tilt forced to None matches no-velocity global fit (<= 1e-11)
    import rheon.model as _rm
    _orig_wfr = _rm.solve_unbalanced_wfr_timecourse
    calls = {"tilted_cleared": 0}

    def _zero_tilt_wfr(*args, **kwargs):
        if kwargs.get("omega_tilt") is not None:
            calls["tilted_cleared"] += 1
            kwargs["omega_tilt"] = None
        return _orig_wfr(*args, **kwargs)

    _rm.solve_unbalanced_wfr_timecourse = _zero_tilt_wfr
    try:
        m_al_notilt = Rheon(device="cpu", random_state=0).fit(Xv, time_labels=tlv, velocity_prior=V_al)
    finally:
        _rm.solve_unbalanced_wfr_timecourse = _orig_wfr
    assert calls["tilted_cleared"] >= 1
    assert float(np.max(np.abs(m_al_notilt.growth_rate_ - m_base.growth_rate_))) < 1e-11
    assert float(np.nanmax(np.abs(m_al_notilt.pseudotime_ - m_base.pseudotime_))) < 1e-11
    assert m_al.vel_prior_weight_ > 0.0
    assert float(np.max(np.abs(m_al.growth_rate_ - m_base.growth_rate_))) > 1e-5
    assert m_inv.vel_prior_weight_ == 0.0


def test_v060_weighted_hodge_orthogonality():
    """Cocycle exports w_e satisfying exact W_e-orthogonality B^T W_e eta ~ 0, and _hodge_decompose_cycle preserves Pythagorean sum."""
    from rheon.topology import weighted_rips_h1
    from rheon.model import _hodge_decompose_cycle

    rng = np.random.default_rng(63)
    th = rng.uniform(0.0, 2.0 * np.pi, 120)
    Z = np.column_stack([2.0 * np.cos(th), 2.0 * np.sin(th)])
    from scipy.spatial.distance import cdist
    D = cdist(Z, Z, "euclidean")
    h1 = weighted_rips_h1(Z, D, np.full(len(Z), 0.1), 1.0, seed=0, n_null_draws=19)
    assert h1["n_cycles"] == 1
    coc = h1["cocycles"][0]
    assert "w_e" in coc and len(coc["w_e"]) == len(coc["edges_u"])
    # Check B^T W_e eta ~ 0
    eu, ev, eta, w_e = coc["edges_u"], coc["edges_v"], coc["eta_e"], coc["w_e"]
    n_e, Ms = len(eu), len(coc["sub_idx"])
    B = sp.csr_matrix(
        (np.concatenate([-np.ones(n_e), np.ones(n_e)]), (np.concatenate([np.arange(n_e), np.arange(n_e)]), np.concatenate([eu, ev]))),
        shape=(n_e, Ms),
    )
    resid = float(np.linalg.norm(B.T @ (w_e * eta))) / max(float(np.linalg.norm(w_e * eta)), 1e-12)
    assert resid < 1e-4

    # Pure gradient flow has e_harm ~ 0 and e_grad > 0
    phi_test = Z[:, 0]
    J_grad = phi_test[None, :] - phi_test[:, None]
    e_h, e_g, _ = _hodge_decompose_cycle(J_grad, coc)
    assert e_g > 10.0 * e_h and e_h / (e_g + 1e-12) < 1e-4

