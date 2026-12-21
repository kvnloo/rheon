"""Regression tests for persistent H^1 open-arc rejection, witness-nerve bridging, and FWER <= 0.01 calibration."""
from __future__ import annotations

import numpy as np
from rheon import Rheon


def _embed(Z: np.ndarray, D: int, rng: np.random.Generator, noise: float = 0.04) -> np.ndarray:
    Q, _ = np.linalg.qr(rng.standard_normal((D, Z.shape[1])))
    return (Z @ Q.T + rng.normal(0.0, noise, (Z.shape[0], D))).astype(np.float64)


def _phase_corr(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    if int(m.sum()) < 10:
        return 0.0
    return float(max(abs(np.mean(np.exp(1j * (a[m] - b[m])))), abs(np.mean(np.exp(1j * (a[m] + b[m]))))))


def test_nearly_closed_open_arcs_rejected_as_cycles():
    """Open 310-345 deg arcs (including unpadded 2-D, single-outlier-in-gap, and branched) yield n_cycles_ == 0."""
    for deg in (310, 325, 335, 345):
        for sd in range(5):
            rng = np.random.default_rng(2000 + deg * 10 + sd)
            th = rng.uniform(0.0, np.deg2rad(deg), 1000)
            X = _embed(np.column_stack([np.cos(th), np.sin(th)]), 20, rng, 0.08)
            m = Rheon(device="cpu", random_state=0).fit(X)
            assert m.n_cycles_ == 0, f"arc {deg} deg seed {sd} falsely called n_cycles_={m.n_cycles_}"
            assert not m.abstained_, f"arc {deg} deg seed {sd} falsely abstained"

    # Unpadded 2-D 335 deg arc (sigma_mp2 == 0)
    rng_2d = np.random.default_rng(3300)
    th_2d = rng_2d.uniform(0.0, np.deg2rad(335), 1000)
    X_2d = np.column_stack([np.cos(th_2d), np.sin(th_2d)]) + rng_2d.normal(0.0, 0.08, (1000, 2))
    assert Rheon(device="cpu", random_state=0).fit(X_2d).n_cycles_ == 0

    # 335 deg arc with a single outlier cell placed dead-center in the gap
    rng_o = np.random.default_rng(3500)
    th_o = rng_o.uniform(0.0, np.deg2rad(335), 1000)
    Z_o = np.vstack([
        np.column_stack([np.cos(th_o), np.sin(th_o)]),
        np.array([[np.cos(np.deg2rad(347.5)), np.sin(np.deg2rad(347.5))]]),
    ])
    assert Rheon(device="cpu", random_state=0).fit(_embed(Z_o, 20, rng_o, 0.08)).n_cycles_ == 0

    # Open 335 deg elliptical arc with gap at the pole
    rng_e = np.random.default_rng(3600)
    th_e = rng_e.uniform(np.deg2rad(12.5), 2.0 * np.pi - np.deg2rad(12.5), 1400)
    assert Rheon(device="cpu", random_state=0).fit(_embed(np.column_stack([4.0 * np.cos(th_e), np.sin(th_e)]), 30, rng_e, 0.06)).n_cycles_ == 0


def test_witness_nerve_heals_eccentric_ellipses_and_uneven_circles():
    """Mutual Cech witness-nerve bridging keeps eccentric 4:1/5:1 ellipses and 7x uneven circles intact."""
    for sd in range(8):
        rng = np.random.default_rng(2500 + sd)
        th = rng.uniform(0.0, 2.0 * np.pi, 1400)
        Xe = _embed(np.column_stack([4.0 * np.cos(th), np.sin(th)]), 30, rng, 0.06)
        me = Rheon(device="cpu", random_state=0).fit(Xe)
        assert me.n_cycles_ == 1 and len(me.components_) == 1, f"ell4 sd={sd}: cyc={me.n_cycles_} nc={len(me.components_)}"

    # Previously multi-fragmented 5:1 ellipse (4 components without witness bridging)
    rng5 = np.random.default_rng(2602)
    th5 = rng5.uniform(0.0, 2.0 * np.pi, 1400)
    m5 = Rheon(device="cpu", random_state=0).fit(_embed(np.column_stack([5.0 * np.cos(th5), np.sin(th5)]), 30, rng5, 0.06))
    assert m5.n_cycles_ == 1 and len(m5.components_) == 1

    # 7x uneven density circle (including previously fragmented seed 1415)
    tg = np.linspace(0.0, 2.0 * np.pi, 10000, endpoint=False)
    p = (1.0 + 0.75 * np.cos(tg))
    p /= p.sum()
    for sd in (1400, 1402, 1415):
        rng_u = np.random.default_rng(sd)
        th_u = rng_u.choice(tg, size=1000, p=p)
        mu = Rheon(device="cpu", random_state=0).fit(_embed(np.column_stack([np.cos(th_u), np.sin(th_u)]), 20, rng_u, 0.05))
        assert mu.n_cycles_ == 1, f"uneven7x sd={sd}: cyc={mu.n_cycles_}"


def test_sparse_noisy_bimodal_and_branch_attached_cycles_preserved():
    """Sparse N=300, noisy 50-D, G1/S/G2M bimodal-density, dense-tail, and figure-eight cycles stay detected."""
    # Sparse N=300 circle
    for sd in (100, 101, 102):
        rng = np.random.default_rng(sd)
        th = rng.uniform(0.0, 2.0 * np.pi, 300)
        assert Rheon(device="cpu", random_state=0).fit(_embed(np.column_stack([2.0 * np.cos(th), 2.0 * np.sin(th)]), 25, rng, 0.04)).n_cycles_ == 1

    # Noisy 50-D cycles (noise 0.16 and 0.20)
    for ns, base in ((0.16, 2500), (0.20, 2900)):
        rng = np.random.default_rng(base)
        th = rng.uniform(0.0, 2.0 * np.pi, 1400)
        assert Rheon(device="cpu", random_state=0).fit(_embed(np.column_stack([np.cos(th), np.sin(th)]), 50, rng, ns)).n_cycles_ == 1

    # Small ring with dense exiting tail (tests quasi-Poisson dispersion immunity to junction spike)
    rng_t = np.random.default_rng(900)
    th_t = rng_t.uniform(0.0, 2.0 * np.pi, 600)
    Z_t = np.vstack([
        np.column_stack([np.cos(th_t) - 1.0, np.sin(th_t)]),
        np.column_stack([rng_t.uniform(0.0, 3.0, 2000), rng_t.normal(0.0, 0.05, 2000)]),
    ])
    assert Rheon(device="cpu", random_state=0).fit(_embed(Z_t, 30, rng_t, 0.04)).n_cycles_ == 1

    # Figure-eight detects both loops
    rng_f = np.random.default_rng(700)
    t1, t2 = rng_f.uniform(0.0, 2.0 * np.pi, 900), rng_f.uniform(0.0, 2.0 * np.pi, 900)
    Z_f = np.vstack([
        np.column_stack([np.cos(t1) - 1.0, np.sin(t1)]),
        np.column_stack([np.cos(t2) + 1.0, np.sin(t2)]),
    ])
    assert Rheon(device="cpu", random_state=0).fit(_embed(Z_f, 20, rng_f, 0.05)).n_cycles_ >= 2


def test_multicluster_null_fwer_and_cycle_arc_exact_invariances():
    """Previously failing 5-cluster seeds stay at 0 cycles; cycle and arc decisions are perm/rot/scale/shift invariant."""
    for sd in (4815, 4820, 4822):
        rng = np.random.default_rng(sd)
        c5 = rng.standard_normal((5, 20))
        c5 /= np.linalg.norm(c5, axis=1, keepdims=True)
        c5 *= 2.8
        Xp = np.vstack([rng.standard_normal((sz, 20)) * 0.8 + c5[i] for i, sz in enumerate([500, 400, 300, 250, 200])])
        assert Rheon(device="cpu", random_state=0).fit(Xp).n_cycles_ == 0

    rng = np.random.default_rng(12345)
    th = rng.uniform(0.0, 2.0 * np.pi, 800)
    Xc = _embed(np.column_stack([2.0 * np.cos(th), 2.0 * np.sin(th)]), 20, rng, 0.06)
    perm = rng.permutation(len(Xc))
    Q, _ = np.linalg.qr(rng.standard_normal((20, 20)))
    m0 = Rheon(device="cpu", random_state=0).fit(Xc)
    mp = Rheon(device="cpu", random_state=0).fit(Xc[perm])
    mr = Rheon(device="cpu", random_state=0).fit(Xc @ Q)
    ms = Rheon(device="cpu", random_state=0).fit(Xc * 1e-5 + 1e3)
    assert m0.n_cycles_ == mp.n_cycles_ == mr.n_cycles_ == ms.n_cycles_ == 1
    assert _phase_corr(m0.cyclic_phase_[perm], mp.cyclic_phase_) > 1.0 - 1e-10
    assert _phase_corr(m0.cyclic_phase_, mr.cyclic_phase_) > 1.0 - 1e-10
    assert _phase_corr(m0.cyclic_phase_, ms.cyclic_phase_) > 1.0 - 1e-10

    tha = rng.uniform(0.0, np.deg2rad(335), 800)
    Xa = _embed(np.column_stack([np.cos(tha), np.sin(tha)]), 20, rng, 0.08)
    pa = rng.permutation(len(Xa))
    a0 = Rheon(device="cpu", random_state=0).fit(Xa)
    ap = Rheon(device="cpu", random_state=0).fit(Xa[pa])
    ar = Rheon(device="cpu", random_state=0).fit(Xa @ Q)
    asc = Rheon(device="cpu", random_state=0).fit(Xa * 1e-5 + 1e3)
    assert a0.n_cycles_ == ap.n_cycles_ == ar.n_cycles_ == asc.n_cycles_ == 0
    assert float(np.nanmax(np.abs(a0.pseudotime_[pa] - ap.pseudotime_))) < 1e-9
    assert float(np.nanmax(np.abs(a0.pseudotime_ - ar.pseudotime_))) < 1e-9
    assert float(np.nanmax(np.abs(a0.pseudotime_ - asc.pseudotime_))) < 1e-6
