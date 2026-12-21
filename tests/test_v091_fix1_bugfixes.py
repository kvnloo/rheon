"""Unit tests for v0.9.1 Item #5 bugfixes:
1. model.py _exclude_root_tips fallback excludes dropped excluded_owners (with canonical tie-break).
2. tpt.py discover_tips_and_origin sparse-neighbor repair is simultaneous and permutation-invariant.
"""
from __future__ import annotations

import numpy as np
import pytest

import rheon
import rheon.model as rmod
import rheon.tpt as tpt


def test_exclude_root_tips_fallback_excludes_dropped_owners(monkeypatch):
    """When all tips are dropped so the farthest-from-root fallback runs, excluded_owners must not be re-selected."""
    # Construct a simple 1-D arc (active trajectory) where we monkeypatch discover_tips_and_origin
    # to trigger the exact fallback path: 2 tips where tip_owner is the root's own basin peak
    # (dropped into excluded_owners) AND has the largest D_geo from root via a warped geodesic,
    # while the other tip lies inside the root zone (< 3*sqrt(eps_t + eps_r)) so kept == [].
    rng = np.random.default_rng(9101)
    th = np.linspace(0.0, 0.85 * np.pi, 400)
    Z = np.column_stack([2.0 * np.cos(th), 2.0 * np.sin(th)])
    Q, _ = np.linalg.qr(rng.standard_normal((12, 2)))
    X = Z @ Q.T + rng.normal(0.0, 0.01, (400, 12))
    root_cell = 0

    orig_disc = rmod.discover_tips_and_origin
    orig_slg = rmod.sparse_local_graph
    captured = {}

    def _fake_slg(Dc, Kc, adj_local=None):
        em, el, D_geo = orig_slg(Dc, Kc, adj_local=adj_local)
        captured["M_c"] = Dc.shape[0]
        captured["D_geo_shape"] = D_geo.shape
        return em, el, D_geo

    def _fake_disc(op_one, D_geo, K_c, Z_c, eps_c, has_cycle, cycle_core_mask, adj_local=None):
        vp = orig_disc(op_one, D_geo, K_c, Z_c, eps_c, has_cycle, cycle_core_mask, adj_local=adj_local)
        Mc = Z_c.shape[0]
        # Identify landmark closest to root_cell (which is at s=0 -> min along axis)
        # Choose root_lm as whichever landmark is queried; here find the two farthest landmarks
        # Make h_refl high along the whole component except a valley before tip_near,
        # and place the root's owned tip at the farthest node so excluded_owners = {t_far}!
        d_from_0 = D_geo[0]
        t_far = int(np.argmax(d_from_0))
        # Find a second landmark very close to 0 (inside 3*sqrt(eps))
        d_nz = np.where(np.arange(Mc) == 0, np.inf, d_from_0)
        t_near = int(np.argmin(d_nz))
        # Build h_refl & tip_adj so root (lm 0) connects with full height to t_far (cap = 10.0)
        # and has low bottleneck (cap = 1.0) to t_near -> excluded_owners = {t_far},
        # while t_near is within 3*sqrt(eps_t + eps_r) of root -> kept == []!
        h_fake = np.full(Mc, 10.0, dtype=np.float64)
        h_fake[t_near] = 1.0
        adj_fake = np.zeros((Mc, Mc), dtype=bool)
        adj_fake[0, t_far] = adj_fake[t_far, 0] = True
        adj_fake[0, t_near] = adj_fake[t_near, 0] = True
        # Ensure D_geo[t_near, 0] is strictly inside the root exclusion radius
        D_geo[t_near, 0] = D_geo[0, t_near] = 0.0
        # Ensure D_geo[t_far, :] makes t_far the unique farthest node from EVERY landmark
        D_geo[:, t_far] = D_geo[t_far, :] = 1e6
        D_geo[t_far, t_far] = 0.0
        # Actually link EVERY landmark to t_far with full height 10.0 so whichever lm is explicit_root_lm
        # has widest_cap(root, t_far)=10.0 vs widest_cap(root, t_near)=1.0 -> excluded_owners={t_far}!
        adj_fake[:, t_far] = adj_fake[t_far, :] = True
        adj_fake[:, t_near] = adj_fake[t_near, :] = True
        np.fill_diagonal(adj_fake, False)
        D_geo[t_near, :] = D_geo[:, t_near] = 0.0
        captured["t_far"] = t_far
        vp = dict(vp)
        vp["h_refl"] = h_fake
        vp["tips"] = [t_far, t_near]
        vp["tip_adj"] = adj_fake
        return vp

    monkeypatch.setattr(rmod, "discover_tips_and_origin", _fake_disc)
    monkeypatch.setattr(rmod, "sparse_local_graph", _fake_slg)

    m = rheon.Rheon(device="cpu", random_state=0).fit(X, root=root_cell)
    assert not m.abstained_
    assert "t_far" in captured
    assert captured["t_far"] not in list(m.terminals_lm_), (
        f"Fallback re-selected excluded owner tip {captured['t_far']} in terminals_lm_={m.terminals_lm_}"
    )


def test_discover_tips_sparse_neighbor_repair_order_invariant():
    """Simultaneous sparse-neighbor repair in discover_tips_and_origin is exact under vertex permutations."""
    # Construct a 12-node graph with two adjacent degree-1 nodes (0 and 1) whose nearest
    # neighbors include each other; sequential repair depends on whether 0 precedes 1!
    Mc = 12
    rng = np.random.default_rng(9102)
    Z_c = np.column_stack([
        np.array([0.0, 0.3, 1.0, 1.2, 1.4, 2.0, 2.2, 2.5, 3.0, 3.3, 3.6, 4.0]),
        np.array([0.0, 0.1, 0.0, 0.2, -0.1, 0.0, 0.3, -0.2, 0.0, 0.2, -0.1, 0.0]),
    ])
    diff = Z_c[:, None, :] - Z_c[None, :, :]
    D_geo = np.sqrt(np.sum(diff * diff, axis=2))
    eps_c = np.full(Mc, 0.25, dtype=np.float64)
    K_c = np.exp(-(D_geo ** 2) / (4.0 * 0.25))
    # Adjacency where nodes 0 and 1 each have degree 1 (connected ONLY to each other? No:
    # connect 0--2 (deg 1) and 1--3 (deg 1), with 0 and 1 closer to each other than to 4..11,
    # so repairing 0 connects 0--1 and bumps deg(1) to 2!)
    adj0 = np.zeros((Mc, Mc), dtype=bool)
    for i in range(2, Mc - 1):
        adj0[i, i + 1] = adj0[i + 1, i] = True
    for i in range(2, Mc - 2):
        adj0[i, i + 2] = adj0[i + 2, i] = True
    adj0[0, 2] = adj0[2, 0] = True
    adj0[1, 3] = adj0[3, 1] = True
    assert adj0[0].sum() == 1 and adj0[1].sum() == 1

    # Build a reversible Markov operator op_one on K_c
    W = K_c.copy()
    np.fill_diagonal(W, 0.0)
    deg = W.sum(axis=1)
    P = 0.5 * (np.eye(Mc) + W / deg[:, None])
    pi = deg / deg.sum()
    sp_i = np.sqrt(pi)
    S = (sp_i[:, None] * P) / sp_i[None, :]
    S = 0.5 * (S + S.T)
    evals, evecs = np.linalg.eigh(S)
    order = np.argsort(evals)[::-1]
    evals = np.clip(evals[order], -1.0, 1.0)
    psi = evecs[:, order] / sp_i[:, None]
    mu = np.maximum(1.0 - evals, 0.0) / 0.25
    op_one = {"P": P, "pi": pi, "evals": evals, "psi": psi, "mu": mu}
    cmask = np.zeros(Mc, dtype=bool)

    vp0 = tpt.discover_tips_and_origin(op_one, D_geo, K_c, Z_c, eps_c, False, cmask, adj_local=adj0)
    e0 = int(vp0["tip_adj"].sum()) // 2
    adj_ref = vp0["tip_adj"]
    basin_ref = vp0["tip_basin"]

    for sd in range(10):
        perm = np.random.default_rng(sd).permutation(Mc)
        inv = np.empty_like(perm)
        inv[perm] = np.arange(Mc)
        op_p = {
            "P": P[np.ix_(perm, perm)],
            "pi": pi[perm],
            "evals": evals,
            "psi": psi[perm],
            "mu": mu,
        }
        vpp = tpt.discover_tips_and_origin(
            op_p, D_geo[np.ix_(perm, perm)], K_c[np.ix_(perm, perm)],
            Z_c[perm], eps_c[perm], False, cmask[perm], adj_local=adj0[np.ix_(perm, perm)],
        )
        ep = int(vpp["tip_adj"].sum()) // 2
        assert ep == e0, f"perm {sd}: edge count shifted {e0} -> {ep}"
        assert np.array_equal(vpp["tip_adj"][np.ix_(inv, inv)], adj_ref), f"perm {sd}: tip_adj differs"
        basin_back = perm[vpp["tip_basin"][inv]]
        assert np.array_equal(basin_back, basin_ref), f"perm {sd}: tip_basin differs"
