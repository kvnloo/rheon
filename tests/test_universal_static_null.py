"""Regression tests for universal non-Gaussian static-null abstention."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from rheon import Rheon
import rheon.geometry as geom


def _embed(Z: np.ndarray, D: int, rng: np.random.Generator, noise: float = 0.04) -> np.ndarray:
    Q, _ = np.linalg.qr(rng.standard_normal((D, Z.shape[1])))
    return Z @ Q.T + rng.normal(0.0, noise, (len(Z), D))


def test_uniform_convex_solids_abstain():
    """Uniform convex solids abstain cleanly both natively and embedded in higher-D noise."""
    rng = np.random.default_rng(101)
    u = np.sqrt(rng.uniform(0.0, 1.0, 1200))
    th = rng.uniform(0.0, 2.0 * np.pi, 1200)
    disk = np.column_stack([u * np.cos(th), u * np.sin(th)])
    square = rng.uniform(-1.0, 1.0, (1200, 2))
    cube = rng.uniform(-1.0, 1.0, (1200, 3))
    g5 = rng.standard_normal((1200, 5))
    ball5 = (g5 / np.linalg.norm(g5, axis=1, keepdims=True)) * (rng.uniform(0.0, 1.0, (1200, 1)) ** 0.2)
    simplex = rng.dirichlet(np.ones(4), 1200)

    for name, X in [
        ("disk", disk),
        ("disk_emb15", _embed(disk, 15, rng, 0.03)),
        ("square", square),
        ("cube", cube),
        ("ball5", ball5),
        ("simplex3", simplex),
    ]:
        st = geom.test_component_static_null(X, {"M_c": 100, "force_mp_static": False}, seed=0)
        assert st["is_static"] is True, f"{name} failed to abstain: {st}"

    # Full Rheon.fit abstains with zero cycles on both unrooted and rooted uniform disk.
    m_ur = Rheon(device="cpu", random_state=0).fit(disk)
    assert m_ur.abstained_ is True and m_ur.n_cycles_ == 0
    m_rt = Rheon(device="cpu", random_state=0).fit(disk, root=0)
    assert m_rt.abstained_ is True and m_rt.n_cycles_ == 0


def test_overlapping_isotropic_mixtures_and_heavy_tails_abstain():
    """Overlapping bimodal, multi-cluster isotropic mixtures, and heavy-tailed isotropic clouds abstain."""
    rng = np.random.default_rng(202)
    for sep in (2.2, 2.8, 3.5, 5.0):
        shift = np.zeros(10)
        shift[0] = sep
        Xb = np.vstack([rng.standard_normal((600, 10)), rng.standard_normal((600, 10)) + shift])
        st = geom.test_component_static_null(Xb, {"M_c": 100, "force_mp_static": False}, seed=0)
        assert st["is_static"] is True, f"bimodal sep={sep} failed to abstain: {st}"

    # Imbalanced 2-cluster mixture
    shift = np.zeros(10)
    shift[0] = 3.5
    X_imb = np.vstack([rng.standard_normal((900, 10)), rng.standard_normal((250, 10)) + shift])
    assert geom.test_component_static_null(X_imb, {"M_c": 100, "force_mp_static": False}, seed=0)["is_static"] is True

    # Overlapping 5-cluster isotropic mixture in 20-D (unequal sizes & variances)
    centers = rng.standard_normal((5, 20))
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    centers *= 3.0
    Xp = np.vstack([
        rng.standard_normal((sz, 20)) * sg + centers[i]
        for i, (sz, sg) in enumerate([(500, 0.7), (400, 0.8), (300, 1.0), (200, 0.8), (150, 1.1)])
    ])
    assert geom.test_component_static_null(Xp, {"M_c": 100, "force_mp_static": False}, seed=0)["is_static"] is True

    # Heavy-tailed isotropic clouds
    assert geom.test_component_static_null(rng.standard_t(3, (1000, 10)), {"M_c": 100, "force_mp_static": False}, seed=0)["is_static"] is True
    assert geom.test_component_static_null(rng.laplace(0.0, 1.0, (1000, 10)), {"M_c": 100, "force_mp_static": False}, seed=0)["is_static"] is True


def test_developmental_manifolds_and_symmetric_stars_remain_active():
    """1-D rods, curved arcs, Y-trees, curved 2-D sheets, and true 5-arm stars never falsely abstain."""
    rng = np.random.default_rng(303)
    X_rod = _embed(rng.uniform(0.0, 4.0, (1000, 1)), 20, rng, 0.08)
    s = rng.uniform(0.0, 1.0, 800)
    X_arc = _embed(np.column_stack([3.0 * s, 0.8 * np.sin(np.pi * s)]), 15, rng, 0.04)
    u, v = rng.uniform(0.0, 3.0, 1200), rng.uniform(0.0, 1.2, 1200)
    X_sheet = _embed(np.column_stack([u, v, 0.8 * np.sin(u)]), 15, rng, 0.03)
    # True 5-fold symmetric star (evades 4th-order spherical moments)
    arms = []
    for k in range(5):
        r = rng.uniform(0.0, 1.0, 300)
        arms.append(np.column_stack([r * np.cos(2.0 * np.pi * k / 5.0), r * np.sin(2.0 * np.pi * k / 5.0)]))
    X_star5 = _embed(np.vstack(arms), 15, rng, 0.03)

    for name, X in [("rod", X_rod), ("arc", X_arc), ("sheet", X_sheet), ("star5", X_star5)]:
        st = geom.test_component_static_null(X, {"M_c": 100, "force_mp_static": False}, seed=0)
        assert st["is_static"] is False, f"{name} falsely abstained: {st}"


def test_static_disk_beside_active_arc_and_invariances():
    """A separated static disk is flagged static without affecting an active arc; decision is invariant."""
    rng = np.random.default_rng(404)
    s = rng.uniform(0.0, 1.0, 700)
    X_arc = np.hstack([3.0 * s[:, None], 0.8 * np.sin(np.pi * s)[:, None], np.zeros((700, 13))]) + rng.normal(0.0, 0.04, (700, 15))
    u = np.sqrt(rng.uniform(0.0, 1.0, 700))
    th = rng.uniform(0.0, 2.0 * np.pi, 700)
    X_disk = np.hstack([np.zeros((700, 2)), u[:, None] * np.cos(th)[:, None], u[:, None] * np.sin(th)[:, None], np.full((700, 1), 20.0), np.zeros((700, 10))]) + rng.normal(0.0, 0.04, (700, 15))
    m = Rheon(device="cpu", random_state=0).fit(np.vstack([X_arc, X_disk]))
    assert m.is_static_[:700].mean() < 0.05
    assert m.is_static_[700:].mean() > 0.95

    Q, _ = np.linalg.qr(rng.standard_normal((15, 15)))
    perm = rng.permutation(700)
    for X_base, expected in [(X_arc, False), (X_disk, True)]:
        for Xt in [
            X_base * 1e-5,
            X_base * 1e5,
            X_base + 1e6,
            X_base @ Q,
            X_base[perm],
            np.hstack([X_base, np.zeros((700, 20))]),
            X_base.astype(np.float32),
            sp.csr_matrix(X_base),
        ]:
            st = geom.test_component_static_null(Xt, {"M_c": 100, "force_mp_static": False}, seed=0)
            assert st["is_static"] is expected
