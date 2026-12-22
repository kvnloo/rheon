"""
v0.9.5 component-conditional lift and NaN-safe driver regression tests:
  1. Same-component conditional Nystrom lift (CPU & CUDA, fit(), transform(), project_velocity_to_embedding()).
  2. Post-WFR-merge comp_lm_ consistency and unvisited zero-cell landmark static safety.
  3. drivers.py NaN/Inf gene isolation in score_switch_genes, _benjamini_hochberg, and rank_driver_genes.
"""
from __future__ import annotations

import warnings
import numpy as np
import pytest
import scipy.sparse as sp
try:
    import torch
except ImportError:
    torch = None

from rheon import Rheon
from rheon.anndata_io import project_velocity_to_embedding
from rheon.drivers import _benjamini_hochberg, rank_driver_genes, score_switch_genes
from rheon.geometry import nystrom_lift_streaming


def _devices() -> list[str]:
    return ["cpu", "cuda"] if (torch is not None and torch.cuda.is_available()) else ["cpu"]


def _make_y_plus_tight_static_clumps(seed: int = 7):
    """Build a 2D Y-trajectory beside tight static clumps that reproduces the v0.9.4 static-root contradiction."""
    rng = np.random.default_rng(seed)
    n1 = 1000
    s0 = rng.uniform(0.0, 1.0, n1)
    s1 = rng.uniform(0.0, 1.0, n1)
    s2 = rng.uniform(0.0, 1.0, n1)
    Z_y = np.vstack([
        np.column_stack([4.0 * s0, rng.normal(0.0, 0.4, n1)]),
        np.column_stack([4.0 + 4.0 * s1, 3.0 * s1 + rng.normal(0.0, 0.4, n1)]),
        np.column_stack([4.0 + 4.0 * s2, -3.0 * s2 + rng.normal(0.0, 0.4, n1)]),
    ])
    n_clumps = 45
    clumps = []
    for k in range(n_clumps):
        t = (k + 0.5) / n_clumps
        cx = 0.3 + 7.4 * t
        sgn = 1.0 if (k % 2 == 0) else -1.0
        cy = sgn * (0.95 + 0.15 * (k % 3)) if cx < 4.0 else sgn * (0.2 + 0.25 * (k % 3))
        clumps.append(np.column_stack([
            cx + rng.normal(0.0, 0.015, 25),
            cy + rng.normal(0.0, 0.015, 25),
        ]))
    X = np.vstack([Z_y] + clumps).astype(np.float64)
    # Cell 217 is owned by a static component adjacent to the active Y-trajectory
    # (in v0.9.4: warns pseudotime=NaN yet yields finite pseudotime=0.403, root_distance=NaN, fate=0.623)
    return X, 217


@pytest.mark.parametrize("device", _devices())
def test_kernel_static_root_ring_no_cross_component_leakage(device: str):
    """Exact-landmark static root surrounded by 60 active landmarks must stay 100% static with root_distance=0."""
    M_act = 60
    ang = np.linspace(0.0, 2.0 * np.pi, M_act, endpoint=False)
    Z_act = 0.65 * np.column_stack([np.cos(ang), np.sin(ang)])
    Z = np.vstack([np.zeros((1, 2)), Z_act]).astype(np.float64)
    eps_a = np.concatenate([[0.005], np.full(M_act, 0.04, dtype=np.float64)])
    lm_comp = np.concatenate([[0], np.ones(M_act, dtype=np.int64)])

    phi_lm = np.concatenate([[np.nan], np.full(M_act, 0.5, dtype=np.float64)])
    rd_lm = np.concatenate([[0.0], np.full(M_act, np.nan, dtype=np.float64)])
    static_lm = np.concatenate([[1.0], np.zeros(M_act, dtype=np.float64)])
    fate_lm = np.vstack([np.zeros((1, 2)), np.tile([0.6, 0.4], (M_act, 1))])
    vel_lm = np.vstack([np.zeros((1, 2)), np.ones((M_act, 2))])

    # 20 query cells sitting identically on the static root landmark (0, 0) + 20 on active ring
    X_q = np.vstack([np.zeros((20, 2)), Z_act[:20]]).astype(np.float64)

    unmasked = nystrom_lift_streaming(
        X_q, Z, eps_a,
        fields_1d={"pseudotime": phi_lm, "root_distance": rd_lm, "is_static_prob": static_lm},
        fields_2d={"fate_probs": fate_lm, "velocity": vel_lm},
        device=device,
    )
    masked = nystrom_lift_streaming(
        X_q, Z, eps_a,
        fields_1d={"pseudotime": phi_lm, "root_distance": rd_lm, "is_static_prob": static_lm},
        fields_2d={"fate_probs": fate_lm, "velocity": vel_lm},
        device=device,
        lm_comp=lm_comp,
    )

    # Confirm the unmasked lift indeed leaked foreign active mass onto the exact static root
    assert float(unmasked["is_static_prob"][0]) < 0.5
    assert np.isfinite(unmasked["pseudotime"][0])
    assert np.isnan(unmasked["root_distance"][0])

    # Masked lift must keep z_cell and argmax_lm bit-for-bit identical while isolating components
    np.testing.assert_array_equal(masked["z_cell"], unmasked["z_cell"])
    np.testing.assert_array_equal(masked["argmax_lm"], unmasked["argmax_lm"])

    np.testing.assert_allclose(masked["is_static_prob"][:20], 1.0, atol=1e-15)
    assert np.all(np.isnan(masked["pseudotime"][:20]))
    np.testing.assert_allclose(masked["root_distance"][:20], 0.0, atol=1e-15)
    np.testing.assert_array_equal(masked["fate_probs"][:20], 0.0)
    np.testing.assert_array_equal(masked["velocity"][:20], 0.0)

    # Active cells stay purely active
    np.testing.assert_allclose(masked["is_static_prob"][20:], 0.0, atol=1e-15)
    np.testing.assert_allclose(masked["pseudotime"][20:], 0.5, atol=1e-14)
    assert np.all(np.isnan(masked["root_distance"][20:]))


@pytest.mark.parametrize("device", _devices())
def test_fit_and_transform_static_root_warning_contract(device: str):
    """End-to-end fit() and transform() on a static clump rooted beside an active Y-trajectory honor the warning contract."""
    X, root_idx = _make_y_plus_tight_static_clumps(seed=7)

    with warnings.catch_warnings(record=True) as wrec:
        warnings.simplefilter("always")
        m = Rheon(device=device, random_state=0).fit(X, root=root_idx)

    # Warning must fire for rooted static component
    warn_msgs = [str(w.message) for w in wrec if issubclass(w.category, UserWarning)]
    assert any("pseudotime_ is set to NaN" in msg for msg in warn_msgs), f"Missing static-root warning: {warn_msgs}"

    # Ownership agreement across EVERY cell in fit()
    assert m.comp_lm_.shape == (m.sub_["M"],)
    assert m.comp_lm_.dtype == np.int64
    np.testing.assert_array_equal(m.is_static_, m.static_lm_[m.sub_["argmax_lm"]])

    # Rooted static cell contract in fit()
    assert bool(m.is_static_[root_idx]) is True
    assert np.isnan(m.pseudotime_[root_idx])
    assert np.isfinite(m.root_distance_[root_idx])
    assert float(np.max(np.abs(m.fate_probs_[m.is_static_]))) == 0.0 if m.fate_probs_.shape[1] > 0 else True
    assert float(np.max(np.abs(m.velocity_[m.is_static_]))) == 0.0
    assert float(np.max(np.abs(m.fate_entropy_[m.is_static_]))) == 0.0

    # Active cells still have finite pseudotime (not collapsed)
    assert int(np.sum(~m.is_static_)) > 500
    assert np.all(np.isfinite(m.pseudotime_[~m.is_static_]))

    # Exact same contract in transform() on the static root cell and all static-owned cells
    tr_root = m.transform(X[root_idx : root_idx + 1])
    assert bool(tr_root["is_static"][0]) is True
    assert np.isnan(tr_root["pseudotime"][0])
    assert np.isfinite(tr_root["root_distance"][0])
    if tr_root["fate_probs"].shape[1] > 0:
        assert float(np.max(np.abs(tr_root["fate_probs"]))) == 0.0
    assert float(np.max(np.abs(tr_root["velocity"]))) == 0.0

    static_cells = np.flatnonzero(m.is_static_)[:64]
    tr_stat = m.transform(X[static_cells])
    assert np.all(tr_stat["is_static"])
    assert np.all(np.isnan(tr_stat["pseudotime"]))
    if tr_stat["fate_probs"].shape[1] > 0:
        assert float(np.max(np.abs(tr_stat["fate_probs"]))) == 0.0
    assert float(np.max(np.abs(tr_stat["velocity"]))) == 0.0

    # Embedding velocity projection must also zero velocity on static clump
    v_emb = project_velocity_to_embedding(m, X)
    assert v_emb.shape == X.shape
    assert float(np.max(np.abs(v_emb[m.is_static_]))) == 0.0


@pytest.mark.parametrize("device", _devices())
def test_wfr_merged_timecourse_updates_comp_lm_and_smooth_bridge(device: str):
    """When WFR unites disconnected geometric components via time_labels, comp_lm_ must reflect the merged component."""
    rng = np.random.default_rng(42)
    n_c = 300
    X0 = np.hstack([rng.normal(0.0, 0.25, (n_c, 1)), rng.normal(0.0, 0.25, (n_c, 2))])
    X1 = np.hstack([rng.normal(4.0, 0.25, (n_c, 1)), rng.normal(0.0, 0.25, (n_c, 2))])
    X = np.vstack([X0, X1]).astype(np.float64)
    t = np.concatenate([np.zeros(n_c), np.ones(n_c)])

    m = Rheon(device=device, random_state=0).fit(X, time_labels=t)
    # Must genuinely start as 2 disconnected geometric components and merge to 1 via WFR!
    assert len(m.sub_["components"]) == 2, f"Expected 2 pre-WFR geometric components, got {len(m.sub_['components'])}"
    assert len(m.components_) == 1, f"Expected WFR merge into 1 component, got {len(m.components_)}"
    assert len(np.unique(m.comp_lm_)) == 1
    np.testing.assert_array_equal(m.sub_["comp_lm"], m.comp_lm_)
    np.testing.assert_array_equal(m.sub_["comp_cell"], m.comp_lm_[m.sub_["argmax_lm"]])

    # Bridge queries between x=0 and x=4 must match unmasked single-component Nystrom lift bit-for-bit
    X_bridge = np.column_stack([np.linspace(1.6, 2.4, 9), np.zeros(9), np.zeros(9)])
    tr = m.transform(X_bridge)

    gd = m.sub_["gd"]
    proj = gd["V_r"] * (gd["shrink"] / float(gd["rms_scale"]))[None, :]
    X_den_b = (X_bridge - gd["mean"]) @ proj
    ref = nystrom_lift_streaming(
        X_den_b, m.sub_["Z"], m.sub_["eps_a"],
        fields_1d={"pseudotime": m.phi_lm_},
        fields_2d={"velocity": m.vel_lm_orig_},
        device=device,
        lm_comp=None,
    )
    np.testing.assert_array_equal(tr["pseudotime"], ref["pseudotime"])
    np.testing.assert_array_equal(tr["velocity"], ref["velocity"])

    # Confirm stale pre-WFR 2-component labels WOULD have created a real artificial jump at the bridge midpoint!
    stale_comp = np.zeros(m.sub_["M"], dtype=np.int64)
    for cid, comp in enumerate(m.sub_["components"]):
        stale_comp[comp["lm_idx"]] = cid
    stale_ref = nystrom_lift_streaming(
        X_den_b, m.sub_["Z"], m.sub_["eps_a"],
        fields_1d={"pseudotime": m.phi_lm_},
        fields_2d={},
        device=device,
        lm_comp=stale_comp,
    )
    assert float(np.max(np.abs(tr["pseudotime"] - stale_ref["pseudotime"]))) > 1e-2


def test_project_velocity_to_embedding_isolates_active_components():
    """project_velocity_to_embedding must not bleed velocity across two nearby disconnected active components."""
    rng = np.random.default_rng(101)
    s1 = rng.uniform(0.0, 1.0, 350)
    s2 = rng.uniform(0.0, 1.0, 350)
    # Two separated arcs in 2D
    X1 = np.column_stack([3.0 * s1, 0.2 * np.sin(3.0 * s1) + rng.normal(0, 0.04, 350)])
    X2 = np.column_stack([3.0 * s2, 3.0 + 0.2 * np.sin(3.0 * s2) + rng.normal(0, 0.04, 350)])
    X = np.vstack([X1, X2])
    m = Rheon(device="cpu", random_state=0).fit(X)
    assert len(np.unique(m.comp_lm_)) >= 2

    v_emb = project_velocity_to_embedding(m, X)
    # Compare against explicit same-component reference
    sub = m.sub_
    M = sub["M"]
    am = sub["argmax_lm"]
    cnt = np.bincount(am, minlength=M).astype(np.float64)
    emb_lm = np.zeros((M, 2), dtype=np.float64)
    for d in range(2):
        emb_lm[:, d] = np.bincount(am, weights=X[:, d], minlength=M) / np.maximum(cnt, 1.0)
    zero_c = cnt == 0
    if np.any(zero_c):
        emb_lm[zero_c] = X[sub["lm_idx"][zero_c]]
    v_emb_lm = (m.P_dir_lm_ @ emb_lm) - (m.P_dir_lm_.sum(axis=1, keepdims=True) * emb_lm)
    ref = nystrom_lift_streaming(
        sub["X_den"], sub["Z"], sub["eps_a"],
        fields_1d={}, fields_2d={"v_emb": v_emb_lm},
        device="cpu",
        lm_comp=m.comp_lm_,
        owner_lm=am,
    )["v_emb"]
    ref[m.is_static_] = 0.0
    np.testing.assert_array_equal(v_emb, ref)


@pytest.mark.parametrize("device", _devices())
def test_multicomponent_lift_matches_per_component_reference_and_owner_fallback(device: str):
    """7-component lift matches separate per-component lifts to machine precision, and handles explicit far owner_lm."""
    rng = np.random.default_rng(7)
    n_comp = 7
    m_per = 12
    M = n_comp * m_per
    D = 4
    Z_list, c_list = [], []
    for c in range(n_comp):
        center = rng.normal(0.0, 2.5, size=(1, D))
        Z_list.append(center + rng.normal(0.0, 0.3, size=(m_per, D)))
        c_list.append(np.full(m_per, c, dtype=np.int64))
    Z = np.vstack(Z_list)
    lm_comp = np.concatenate(c_list)
    eps_a = rng.uniform(0.05, 0.4, size=M)
    phi_lm = rng.uniform(0.0, 1.0, size=M)
    fate_lm = rng.uniform(0.0, 1.0, size=(M, 3))
    vel_lm = rng.normal(0.0, 1.0, size=(M, D))
    theta_lm = rng.uniform(0.0, 2.0 * np.pi, size=M)

    X_q = Z[rng.integers(0, M, size=300)] + rng.normal(0.0, 0.25, size=(300, D))

    res = nystrom_lift_streaming(
        X_q, Z, eps_a,
        fields_1d={"phi": phi_lm},
        fields_2d={"fate": fate_lm, "vel": vel_lm},
        theta_lm=theta_lm,
        device=device,
        lm_comp=lm_comp,
    )
    # Build exact per-component reference
    am = res["argmax_lm"]
    q_comp = lm_comp[am]
    ref_phi = np.empty(len(X_q), dtype=np.float64)
    ref_fate = np.empty((len(X_q), 3), dtype=np.float64)
    ref_vel = np.empty((len(X_q), D), dtype=np.float64)
    ref_th = np.empty(len(X_q), dtype=np.float64)
    for c in range(n_comp):
        idx_q = np.flatnonzero(q_comp == c)
        if len(idx_q) == 0:
            continue
        idx_l = np.flatnonzero(lm_comp == c)
        sub_r = nystrom_lift_streaming(
            X_q[idx_q], Z[idx_l], eps_a[idx_l],
            fields_1d={"phi": phi_lm[idx_l]},
            fields_2d={"fate": fate_lm[idx_l], "vel": vel_lm[idx_l]},
            theta_lm=theta_lm[idx_l],
            device="cpu",
            lm_comp=None,
        )
        ref_phi[idx_q] = sub_r["phi"]
        ref_fate[idx_q] = sub_r["fate"]
        ref_vel[idx_q] = sub_r["vel"]
        ref_th[idx_q] = sub_r["cyclic_phase"]

    np.testing.assert_allclose(res["phi"], ref_phi, rtol=0.0, atol=1e-13)
    np.testing.assert_allclose(res["fate"], ref_fate, rtol=0.0, atol=1e-13)
    np.testing.assert_allclose(res["vel"], ref_vel, rtol=0.0, atol=1e-13)
    # Wrap-aware angular difference
    ang_diff = np.abs(np.angle(np.exp(1j * (res["cyclic_phase"] - ref_th))))
    assert float(np.max(ang_diff)) < 1e-12

    # Explicit far owner_lm fallback: force every query to belong to component 0 even when A[i, owner] << max(A[i])
    Z_far = np.vstack([np.zeros((3, 2)), np.full((3, 2), 100.0)])
    eps_far = np.full(6, 0.25)
    comp_far = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
    phi_far = np.array([0.1, 0.2, 0.3, 0.9, 0.9, 0.9])
    X_near1 = np.full((5, 2), 100.0)
    # Without pre-exp -inf fallback, exp(-100^2 / 1) would underflow to 0.0!
    fb = nystrom_lift_streaming(
        X_near1, Z_far, eps_far,
        fields_1d={"phi": phi_far},
        fields_2d={},
        device=device,
        lm_comp=comp_far,
        owner_lm=np.zeros(5, dtype=np.int64),
    )
    assert np.all(np.isfinite(fb["phi"]))
    np.testing.assert_allclose(fb["phi"], 0.2, atol=1e-12)


@pytest.mark.parametrize("device", _devices())
def test_single_component_bit_identity_and_tie_row_permutation_invariance(device: str):
    """Single-component lm_comp is bit-identical to lm_comp=None; cross-component tie is query-row permutation invariant."""
    rng = np.random.default_rng(123)
    Z = rng.normal(0.0, 1.0, size=(32, 6))
    X_q = rng.normal(0.0, 1.0, size=(200, 6))
    eps_a = rng.uniform(0.1, 0.5, size=32)
    phi = rng.uniform(0.0, 1.0, size=32)
    vel = rng.normal(0.0, 1.0, size=(32, 6))

    r0 = nystrom_lift_streaming(X_q, Z, eps_a, {"phi": phi}, {"vel": vel}, device=device, lm_comp=None)
    r1 = nystrom_lift_streaming(
        X_q, Z, eps_a, {"phi": phi}, {"vel": vel}, device=device,
        lm_comp=np.zeros(32, dtype=np.int64),
    )
    for k in ("phi", "vel", "z_cell", "argmax_lm"):
        np.testing.assert_array_equal(r0[k], r1[k])

    # Exact midpoint tie between comp 0 at (-1, 0) and comp 1 at (+1, 0)
    Z_tie = np.array([[-1.0, 0.0], [1.0, 0.0]], dtype=np.float64)
    eps_tie = np.array([0.5, 0.5], dtype=np.float64)
    comp_tie = np.array([0, 1], dtype=np.int64)
    phi_tie = np.array([0.1, 0.9], dtype=np.float64)
    X_tie = np.array([[0.0, 0.0], [-0.5, 0.0], [0.5, 0.0], [0.0, 0.0]], dtype=np.float64)
    t_fwd = nystrom_lift_streaming(X_tie, Z_tie, eps_tie, {"phi": phi_tie}, {}, device=device, lm_comp=comp_tie)
    t_rev = nystrom_lift_streaming(X_tie[::-1].copy(), Z_tie, eps_tie, {"phi": phi_tie}, {}, device=device, lm_comp=comp_tie)
    np.testing.assert_array_equal(t_fwd["phi"], t_rev["phi"][::-1])
    np.testing.assert_array_equal(t_fwd["argmax_lm"], t_rev["argmax_lm"][::-1])
    # Must pick owner's clock (0.1), never average (0.5) across components
    assert float(t_fwd["phi"][0]) == 0.1


def test_unvisited_zero_cell_landmark_marked_static(monkeypatch):
    """Any landmark skipped by geometry because its component owns 0 cells must be marked static and isolated."""
    import rheon.model as rmod

    rng = np.random.default_rng(77)
    s = rng.uniform(0.0, 1.0, 220)
    X = np.column_stack([3.0 * s, 0.3 * np.sin(3.0 * s) + rng.normal(0.0, 0.04, 220)])
    orig_build = rmod.build_mesoscopic_substrate

    def _wrapped_build(*args, **kwargs):
        sub = orig_build(*args, **kwargs)
        # Drop the last landmark from components to simulate a zero-cell unvisited component from geometry.py:1912
        M = sub["M"]
        ghost_lm = M - 1
        assert len(sub["components"]) >= 1
        c0 = dict(sub["components"][0])
        keep = c0["lm_idx"] != ghost_lm
        c0["lm_idx"] = c0["lm_idx"][keep]
        c0["M_c"] = len(c0["lm_idx"])
        c0["Z_c"] = sub["Z"][c0["lm_idx"]]
        c0["D2_c"] = sub["D2"][np.ix_(c0["lm_idx"], c0["lm_idx"])]
        c0["eps_c"] = sub["eps_a"][c0["lm_idx"]]
        mc = sub["mass"][c0["lm_idx"]]
        c0["mass_c"] = mc / (mc.sum() + 1e-30)
        c0["K_c"] = c0["K_c"][np.ix_(keep, keep)]
        c0["adj_local_c"] = c0["adj_local_c"][np.ix_(keep, keep)]
        c0["op_one"] = None  # force clean static/skip path if needed; only checking unvisited ghost landmark
        sub["components"] = [c0]
        comp_lm_orig = np.asarray(sub["comp_lm"], dtype=np.int64).copy()
        comp_lm_orig[ghost_lm] = int(comp_lm_orig.max()) + 1
        sub["comp_lm"] = comp_lm_orig
        return sub

    monkeypatch.setattr(rmod, "build_mesoscopic_substrate", _wrapped_build)
    m = Rheon(device="cpu", random_state=0).fit(X)
    ghost = m.sub_["M"] - 1
    assert bool(m.static_lm_[ghost]) is True
    assert int(m.comp_lm_[ghost]) != int(m.comp_lm_[0])
    # Out-of-sample query landing directly on the ghost landmark must stay static with NaN pseudotime
    tr = m.transform(X[m.sub_["lm_idx"][ghost] : m.sub_["lm_idx"][ghost] + 1])
    assert bool(tr["is_static"][0]) is True
    assert np.isnan(tr["pseudotime"][0])


def test_empty_latent_sets_comp_lm():
    """D == 0 early-return path initializes comp_lm_ cleanly as empty int64."""
    X_empty = np.zeros((30, 0), dtype=np.float64)
    m = Rheon(device="cpu", random_state=0).fit(X_empty)
    assert m.comp_lm_.shape == (0,)
    assert m.comp_lm_.dtype == np.int64
    tr = m.transform(np.zeros((5, 0), dtype=np.float64))
    assert np.all(tr["is_static"])


def test_drivers_nan_gene_isolation_exact_bh_and_ranking():
    """A single NaN (or Inf) gene must not turn all BH q-values NaN or rank first in driver_genes."""
    rng = np.random.default_rng(55)
    n_tr, n_a, n_b = 250, 250, 250
    s_tr = rng.uniform(0.0, 1.0, n_tr)
    s_a = rng.uniform(0.0, 1.0, n_a)
    s_b = rng.uniform(0.0, 1.0, n_b)
    Zy = np.vstack([
        np.column_stack([2.0 * s_tr, rng.normal(0, 0.05, n_tr)]),
        np.column_stack([2.0 + 2.0 * s_a, 1.5 * s_a + rng.normal(0, 0.05, n_a)]),
        np.column_stack([2.0 + 2.0 * s_b, -1.5 * s_b + rng.normal(0, 0.05, n_b)]),
    ])
    m = Rheon(device="cpu", random_state=0).fit(Zy, root=int(np.argmin(s_tr)))
    assert m.n_fates_ >= 2

    # 39 clean genes: 2 true switch genes + 37 noise genes
    N = len(Zy)
    sw1 = np.where(np.arange(N) >= n_tr, np.where(np.arange(N) < n_tr + n_a, 3.0, 0.0), 1.5)
    expr_clean = np.column_stack([
        sw1 + rng.normal(0, 0.2, N),
        -sw1 + rng.normal(0, 0.2, N),
        rng.normal(0, 1.0, (N, 37)),
    ])
    names_clean = [f"G{i}" for i in range(39)]
    dg_clean = m.driver_genes(expr_clean, gene_names=names_clean, top_n=10)

    # Append 1 NaN gene and 1 Inf gene (dense AND sparse CSR)
    nan_col = rng.normal(0, 1.0, (N, 1))
    nan_col[10, 0] = np.nan
    inf_col = rng.normal(0, 1.0, (N, 1))
    inf_col[25, 0] = np.inf
    expr_bad = np.hstack([nan_col, expr_clean, inf_col])
    names_bad = ["NAN_GENE"] + names_clean + ["INF_GENE"]

    for mat in (expr_bad, sp.csr_matrix(expr_bad)):
        dg_bad = m.driver_genes(mat, gene_names=names_bad, top_n=10)
        # Valid genes keep exact finite scores, p_values, AND q_values matching the clean run (within 1-ULP GEMM blocking)!
        np.testing.assert_allclose(dg_bad["scores"][1:40], dg_clean["scores"], rtol=0.0, atol=1e-14)
        np.testing.assert_allclose(dg_bad["p_values"][1:40], dg_clean["p_values"], rtol=0.0, atol=1e-14)
        np.testing.assert_allclose(dg_bad["q_values"][1:40], dg_clean["q_values"], rtol=0.0, atol=1e-14)
        assert np.all(np.isfinite(dg_bad["q_values"]))

        # NaN and Inf genes get exact score=0.0, p=1.0, q=1.0
        for idx in (0, 40):
            np.testing.assert_array_equal(dg_bad["scores"][idx], 0.0)
            np.testing.assert_array_equal(dg_bad["p_values"][idx], 1.0)
            np.testing.assert_array_equal(dg_bad["q_values"][idx], 1.0)

        # Neither NaN nor Inf gene may appear in top_genes (let alone rank first!)
        for k in range(m.n_fates_):
            top_names = [nm for nm, _ in dg_bad["top_genes"][k]]
            assert "NAN_GENE" not in top_names
            assert "INF_GENE" not in top_names
            assert len(top_names) > 0
            assert top_names == [nm for nm, _ in dg_clean["top_genes"][k]]
            np.testing.assert_allclose(
                [val for _, val in dg_bad["top_genes"][k]],
                [val for _, val in dg_clean["top_genes"][k]],
                rtol=0.0,
                atol=1e-14,
            )

    # Direct _benjamini_hochberg and rank_driver_genes guards on raw NaN inputs
    q_dir = _benjamini_hochberg(np.array([0.001, np.nan, 0.02, np.inf]))
    np.testing.assert_allclose(q_dir, [0.002, 1.0, 0.02, 1.0], rtol=0.0, atol=1e-15)

    raw_scores = np.array([[np.nan, -0.5], [0.4, 0.0], [0.4, 0.8], [-1.0, np.nan]])
    rk = rank_driver_genes(raw_scores, gene_names=["nan_g", "g1", "g2", "g3"], top_n=5)
    assert rk[0] == [("g1", 0.4), ("g2", 0.4)]  # stable tie order, excludes NaN and negatives
    assert rk[1] == [("g2", 0.8)]  # excludes 0.0, negative, and NaN

    # All-NaN expression matrix returns clean zeros/ones/empty rankings
    expr_all_nan = np.full((N, 4), np.nan)
    dg_all_nan = m.driver_genes(expr_all_nan, gene_names=["a", "b", "c", "d"])
    np.testing.assert_array_equal(dg_all_nan["scores"], 0.0)
    np.testing.assert_array_equal(dg_all_nan["p_values"], 1.0)
    np.testing.assert_array_equal(dg_all_nan["q_values"], 1.0)
    for k in range(m.n_fates_):
        assert dg_all_nan["top_genes"][k] == []
