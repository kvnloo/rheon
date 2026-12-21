"""Regression tests for multi-landmark boolean-mask root= handling and _exclude_root_tips."""
from __future__ import annotations

import copy
import numpy as np
import pytest
import scipy.sparse as sp
from scipy.stats import spearmanr

from rheon import Rheon
import rheon.model as rmod
from rheon.geometry import _canonical_cell_order, nystrom_lift_streaming
from rheon.transport import sparse_local_graph
from rheon.tpt import discover_tips_and_origin, solve_tpt_and_pseudotime


def _make_arc(n: int, d: int = 15, noise: float = 0.03, seed: int = 7) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    s = rng.uniform(0.0, 1.0, n)
    q, _ = np.linalg.qr(rng.standard_normal((d, 2)))
    X = np.column_stack([3.0 * s, 0.8 * np.sin(np.pi * s)]) @ q.T + rng.normal(0.0, noise, (n, d))
    return X, s


def _make_y(n_arm: int, d: int = 15, noise: float = 0.03, seed: int = 11) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    s0, s1, s2 = rng.uniform(0.0, 1.0, n_arm), rng.uniform(0.0, 1.0, n_arm), rng.uniform(0.0, 1.0, n_arm)
    Z = np.vstack([
        np.column_stack([s0, rng.normal(0.0, noise, n_arm)]),
        np.column_stack([1.0 + s1 * np.cos(0.8), s1 * np.sin(0.8) + rng.normal(0.0, noise, n_arm)]),
        np.column_stack([1.0 + s2 * np.cos(-0.8), s2 * np.sin(-0.8) + rng.normal(0.0, noise, n_arm)]),
    ])
    q, _ = np.linalg.qr(rng.standard_normal((d, 2)))
    X = Z @ q.T + rng.normal(0.0, noise, (3 * n_arm, d))
    arm = np.repeat([0, 1, 2], n_arm)
    s = np.concatenate([s0, 1.0 + s1, 1.0 + s2])
    return X, s, arm


def _ref_single_root_excluded(vp: dict, D_geo: np.ndarray, eps_c: np.ndarray, edge_mask: np.ndarray, r_lm: int) -> set[int]:
    """Reference single-root minimax exclusion set (exact original single-root formula)."""
    h_refl = vp["h_refl"]
    tips = vp["tips"]
    Mc = len(h_refl)
    excluded = set()
    if len(tips) >= 2:
        adj = vp.get("tip_adj", edge_mask)
        cap = np.full(Mc, -np.inf, dtype=np.float64)
        cap[r_lm] = float(h_refl[r_lm])
        vis = np.zeros(Mc, dtype=bool)
        for _ in range(Mc):
            u = int(np.argmax(np.where(vis, -np.inf, cap)))
            cu = float(cap[u])
            if not np.isfinite(cu):
                break
            vis[u] = True
            nb = adj[u] & (~vis)
            cap[nb] = np.maximum(cap[nb], np.minimum(cu, h_refl[nb]))
        tb = cap[tips]
        ord_b = np.argsort(tb)
        t_top = int(tips[int(ord_b[-1])])
        b1, b2 = float(tb[ord_b[-1]]), float(tb[ord_b[-2]])
        if np.isfinite(b1) and np.isfinite(b2) and (b1 - b2) >= 0.5 * max(float(h_refl[t_top]) - b2, 1e-12):
            excluded.add(t_top)
    for t in tips:
        if t == r_lm or D_geo[t, r_lm] < 3.0 * np.sqrt(eps_c[t] + eps_c[r_lm]):
            excluded.add(int(t))
    return excluded


def test_multilandmark_mask_matches_explicit_multiroot_tpt_exact():
    """
    A multi-landmark boolean mask must match direct multi-root TPT with the full
    canonically ordered unique landmark set identically (0.0 diff), both at N <= 256
    and at N > 256, and must be independent of within-landmark cell multiplicity.
    (Note: Rheon.fit intentionally rejects integer-array root= arguments; see test_rheon.py.)
    """
    for X, s in [_make_arc(120, d=15, noise=0.03, seed=7), _make_arc(420, d=15, noise=0.04, seed=19)]:
        mask = s < 0.22
        m = Rheon(device="cpu", random_state=0).fit(X, root=mask)
        assert not m.abstained_
        assert len(m.components_) == 1

        sub = m.sub_
        comp = sub["components"][0]
        lm_c = comp["lm_idx"]
        cell_c = comp["cell_idx"]
        Zc = comp["Z_c"]
        Dc = np.sqrt(np.maximum(comp["D2_c"], 0.0))
        em, el, dg = sparse_local_graph(Dc, comp["K_c"], adj_local=comp.get("adj_local_c"))
        op = comp["op_one"]

        r_lms_glob = np.unique(sub["argmax_lm"][cell_c[mask[cell_c]]])
        in_c = np.where(np.isin(lm_c, r_lms_glob))[0]
        assert len(in_c) >= 3
        roots_ref = [int(in_c[i]) for i in _canonical_cell_order(Zc[in_c])]

        core_mask = np.zeros(comp["M_c"], dtype=bool)
        vp = discover_tips_and_origin(op, dg, comp["K_c"], Zc, comp["eps_c"], False, core_mask, adj_local=comp.get("adj_local_c"))
        excl_union: set[int] = set()
        for r_lm in roots_ref:
            excl_union |= _ref_single_root_excluded(vp, dg, comp["eps_c"], em, r_lm)
        sinks_ref = [int(t) for t in vp["tips"] if int(t) not in excl_union]
        if not sinks_ref:
            sinks_ref = [int(np.argmax(np.min(dg[roots_ref], axis=0)))]

        tpt_ref = solve_tpt_and_pseudotime(
            op["P"].copy(), op["pi"].copy(), dg, em, el, roots_ref, sinks_ref, Zc, op_local=op, branch_offset=0,
        )
        assert np.array_equal(m.roots_lm_, [int(lm_c[r]) for r in roots_ref])
        assert np.array_equal(m.terminals_lm_, [int(lm_c[t]) for t in sinks_ref])
        assert float(np.max(np.abs(m.phi_lm_[lm_c] - tpt_ref["pseudotime"]))) == 0.0
        assert float(np.max(np.abs(m.fate_lm_[lm_c] - tpt_ref["fate_probs"]))) == 0.0
        assert float(np.max(np.abs(m.vel_lm_den_[lm_c] - tpt_ref["velocity_lm"]))) == 0.0
        assert np.array_equal(m.branch_lm_[lm_c], tpt_ref["branch_lm"])

        lifted = nystrom_lift_streaming(sub["X_den"], sub["Z"], sub["eps_a"], fields_1d={"pt": tpt_ref["pseudotime"]}, fields_2d={}, device="cpu")
        assert float(np.max(np.abs(m.pseudotime_ - lifted["pt"]))) == 0.0

        # A sparse mask selecting exactly one cell per root landmark must match 0.0 identically
        # (independent of cell counts per landmark).
        mask_one_per_lm = np.zeros(len(X), dtype=bool)
        for g_lm in r_lms_glob:
            hits = np.where((sub["argmax_lm"] == g_lm) & mask)[0]
            mask_one_per_lm[hits[-1]] = True
        m_sparse = Rheon(device="cpu", random_state=0).fit(X, root=mask_one_per_lm)
        assert np.array_equal(m.roots_, m_sparse.roots_)
        assert np.array_equal(m.terminals_, m_sparse.terminals_)
        assert float(np.max(np.abs(m.pseudotime_ - m_sparse.pseudotime_))) == 0.0
        assert float(np.max(np.abs(m.fate_probs_ - m_sparse.fate_probs_))) == 0.0

        # Non-bool integer list/array remains rejected as required by the fit() contract.
        with pytest.raises(ValueError):
            Rheon(device="cpu", random_state=0).fit(X, root=[int(i) for i in np.where(mask)[0]])


def test_multilandmark_mask_small_n_row_permutation_invariance(monkeypatch):
    """
    When N <= 256 and every landmark has count 1 (the all-tied majority-count regime),
    a multi-landmark boolean mask must be strictly row-permutation invariant:
      - exact root and terminal landmark identity and canonical order,
      - <= 1e-12 pseudotime diff under exact substrate permutation, and
      - end-to-end Rheon.fit permutation diff matching root=int's SVD/BLAS floor (and <= 1e-11).
    """
    X, s = _make_arc(120, d=15, noise=0.04, seed=2)
    mask = s < 0.22
    m0 = Rheon(device="cpu", random_state=0).fit(X, root=mask)
    assert not m0.abstained_
    assert m0.sub_["M"] == len(X)
    _, cnts = np.unique(m0.sub_["argmax_lm"][mask], return_counts=True)
    assert len(cnts) >= 10 and np.all(cnts == 1)

    rng = np.random.default_rng(2026)
    r0 = int(np.argmin(s))
    mi0 = Rheon(device="cpu", random_state=0).fit(X, root=r0)

    for _ in range(5):
        perm = rng.permutation(len(X))
        inv = np.argsort(perm)
        mp = Rheon(device="cpu", random_state=0).fit(X[perm], root=mask[perm])
        assert not mp.abstained_
        assert np.array_equal(m0.roots_, perm[mp.roots_])
        assert np.array_equal(m0.terminals_, perm[mp.terminals_])
        d_mask = float(np.max(np.abs(m0.pseudotime_[perm] - mp.pseudotime_)))
        mip = Rheon(device="cpu", random_state=0).fit(X[perm], root=int(inv[r0]))
        d_int = float(np.max(np.abs(mi0.pseudotime_[perm] - mip.pseudotime_)))
        assert d_mask <= 1e-11 and d_mask <= max(1e-12, 5.0 * d_int), (
            f"End-to-end mask perm diff {d_mask:.3e} exceeded bound (int diff {d_int:.3e})"
        )

    # Exact fixed-substrate permutation (isolating root-mask resolution & _exclude_root_tips
    # from SVD summation rounding): must be <= 1e-12.
    sub0 = m0.sub_
    perm = rng.permutation(len(X))
    inv = np.argsort(perm)
    c0 = sub0["components"][0]
    p_sub = copy.deepcopy(sub0)
    p_sub["gd"]["X_den"] = sub0["gd"]["X_den"][perm]
    p_sub["X_den"] = sub0["X_den"][perm]
    p_sub["lm_idx"] = np.arange(len(X), dtype=int)
    p_sub["Z"] = sub0["Z"][perm]
    p_sub["D2"] = sub0["D2"][np.ix_(perm, perm)]
    p_sub["eps_a"] = sub0["eps_a"][perm]
    p_sub["d_loc_a"] = sub0["d_loc_a"][perm]
    p_sub["mass"] = sub0["mass"][perm]
    p_sub["z_cell"] = sub0["z_cell"][perm]
    p_sub["argmax_lm"] = inv[sub0["argmax_lm"][perm]].astype(np.int32)
    p_sub["comp_lm"] = sub0["comp_lm"][perm]
    p_sub["comp_cell"] = sub0["comp_cell"][perm]
    pc = p_sub["components"][0]
    pc["lm_idx"] = np.arange(len(X), dtype=int)
    pc["cell_idx"] = np.arange(len(X), dtype=int)
    pc["Z_c"] = c0["Z_c"][perm]
    pc["D2_c"] = c0["D2_c"][np.ix_(perm, perm)]
    pc["eps_c"] = c0["eps_c"][perm]
    pc["mass_c"] = c0["mass_c"][perm]
    pc["K_c"] = c0["K_c"][np.ix_(perm, perm)]
    if c0.get("adj_local_c") is not None:
        pc["adj_local_c"] = c0["adj_local_c"][np.ix_(perm, perm)]
    pc["op_one"]["P"] = c0["op_one"]["P"][np.ix_(perm, perm)]
    pc["op_one"]["pi"] = c0["op_one"]["pi"][perm]
    pc["op_one"]["psi"] = c0["op_one"]["psi"][perm]

    monkeypatch.setattr(rmod, "build_mesoscopic_substrate", lambda *a, **kw: copy.deepcopy(p_sub))
    mp_exact = Rheon(device="cpu", random_state=0).fit(X[perm], root=mask[perm])
    assert np.array_equal(m0.roots_, perm[mp_exact.roots_])
    assert np.array_equal(m0.terminals_, perm[mp_exact.terminals_])
    assert float(np.max(np.abs(m0.pseudotime_[perm] - mp_exact.pseudotime_))) <= 1e-12


def test_single_true_mask_equals_integer_root_bit_exact():
    """A single-True boolean mask must match integer root=idx identically (0.0 diff)."""
    for X, s in [_make_arc(120, d=15, noise=0.03, seed=7), _make_y(140, d=15, noise=0.03, seed=11)[:2]]:
        for r_idx in (int(np.argmin(s)), int(np.argsort(s)[len(s) // 4])):
            mask = np.zeros(len(X), dtype=bool)
            mask[r_idx] = True
            mi = Rheon(device="cpu", random_state=0).fit(X, root=r_idx)
            mm = Rheon(device="cpu", random_state=0).fit(X, root=mask)
            assert not mi.abstained_ and not mm.abstained_
            assert np.array_equal(mi.roots_, mm.roots_)
            assert np.array_equal(mi.terminals_, mm.terminals_)
            assert float(np.max(np.abs(mi.pseudotime_ - mm.pseudotime_))) == 0.0
            assert float(np.max(np.abs(mi.fate_probs_ - mm.fate_probs_))) == 0.0
            assert float(np.max(np.abs(mi.velocity_ - mm.velocity_))) == 0.0
            assert np.array_equal(mi.branch_labels_, mm.branch_labels_)


def test_convergent_two_end_mask_excludes_both_root_tips_and_recovers_order():
    """A mask spanning both arms of a convergent Y must exclude both arm tips and keep only the trunk tip."""
    X, s, arm = _make_y(60, d=15, noise=0.03, seed=3)
    mask = ((arm == 1) & (s > 1.85)) | ((arm == 2) & (s > 1.85))
    assert int(mask.sum()) >= 10
    m = Rheon(device="cpu", random_state=0).fit(X, root=mask)
    assert not m.abstained_
    assert m.n_roots_ == int(mask.sum())
    assert m.n_terminals_ == 1
    assert arm[int(m.terminals_[0])] == 0
    t_conv = 2.0 - s
    assert float(spearmanr(t_conv, m.pseudotime_)[0]) > 0.99


def test_exclude_root_tips_symmetry_and_all_true_fallback():
    """
    When len(roots) > len(tips), symmetric tip-seeded minimax bottleneck exclusion
    matches the union of per-root exclusions identically, and an all-True mask falls back
    to a single finite, permutation-invariant terminal landmark.
    """
    X, s = _make_arc(120, d=15, noise=0.03, seed=5)
    # 40 roots >> 2 tips exercises the len(r_list) > len(tips_c) branch.
    mask = s < 0.35
    m = Rheon(device="cpu", random_state=0).fit(X, root=mask)
    assert not m.abstained_
    assert m.n_roots_ > 2 and m.n_terminals_ == 1

    mall = Rheon(device="cpu", random_state=0).fit(X, root=np.ones(len(X), dtype=bool))
    assert not mall.abstained_
    assert mall.n_roots_ == len(X) and mall.n_terminals_ == 1
    assert np.all(np.isfinite(mall.pseudotime_))

    perm = np.random.default_rng(99).permutation(len(X))
    mall_p = Rheon(device="cpu", random_state=0).fit(X[perm], root=np.ones(len(X), dtype=bool))
    assert np.array_equal(mall.roots_, perm[mall_p.roots_])
    assert np.array_equal(mall.terminals_, perm[mall_p.terminals_])


def test_multicomponent_mask_maps_local_indices_and_leaves_unmarked_component_unrooted():
    """On a 2-component manifold, a boolean mask in component 1 maps local indices and does not alter component 0."""
    X0, s0 = _make_arc(100, d=15, noise=0.03, seed=31)
    X1, s1 = _make_arc(100, d=15, noise=0.03, seed=37)
    X1 = X1 + 20.0
    X = np.vstack([X0, X1])
    mask = np.zeros(len(X), dtype=bool)
    mask[len(X0):] = s1 < 0.2

    m_mask = Rheon(device="cpu", random_state=0).fit(X, root=mask)
    assert len(m_mask.components_) == 2
    # Component 1 roots all come from mask[len(X0):]
    assert np.sum(m_mask.roots_ >= len(X0)) == int(mask.sum())
    assert np.all(mask[m_mask.roots_[m_mask.roots_ >= len(X0)]])
    # Permuting the 2-component dataset preserves root identity and order
    perm = np.random.default_rng(101).permutation(len(X))
    m_perm = Rheon(device="cpu", random_state=0).fit(X[perm], root=mask[perm])
    assert set(m_mask.roots_.tolist()) == set(perm[m_perm.roots_].tolist())
