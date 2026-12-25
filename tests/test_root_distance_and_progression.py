"""Regression tests for Rheon v0.9.0-r6b: root_distance_, orientation_identifiable_, and root-independent certification."""
from __future__ import annotations

import warnings
import numpy as np
import pytest
import scipy.sparse as sp
from scipy.stats import spearmanr

from rheon import Rheon
import rheon.geometry as geom


def _embed(Z: np.ndarray, D: int, rng: np.random.Generator, noise: float) -> np.ndarray:
    Q, _ = np.linalg.qr(rng.standard_normal((D, Z.shape[1])))
    return Z @ Q.T + rng.normal(0.0, noise, (len(Z), D))


def test_unrooted_root_distance_is_none_and_empty_latent():
    """Unrooted fits return root_distance_=None; empty (N, 0) rooted fits return all-NaN root_distance_."""
    rng = np.random.default_rng(11)
    s = rng.uniform(0.0, 1.0, 200)
    X = _embed(np.column_stack([3.0 * s, 0.8 * np.sin(np.pi * s)]), 10, rng, 0.04)
    mu = Rheon(device="cpu", random_state=0).fit(X)
    assert mu.root_distance_ is None
    assert mu.orientation_identifiable_ is False
    assert mu.summary()["orientation_identifiable"] is False
    assert mu.transform(X[:15])["root_distance"] is None

    for X_empty in (np.empty((40, 0), dtype=np.float32), sp.csr_matrix((40, 0), dtype=np.float64)):
        with pytest.warns(UserWarning, match="zero-column"):
            meu = Rheon(device="cpu", random_state=0).fit(X_empty)
        assert meu.root_distance_ is None
        assert meu.orientation_identifiable_ is False
        assert meu.transform(X_empty[:5])["root_distance"] is None

        with pytest.warns(UserWarning, match="zero-column.*root_distance_"):
            mer = Rheon(device="cpu", random_state=0).fit(X_empty, root=0)
        assert mer.root_distance_.shape == (40,) and mer.root_distance_.dtype == np.float64
        assert bool(np.all(np.isnan(mer.root_distance_)))
        assert bool(np.all(np.isnan(mer.pseudotime_)))
        assert mer.orientation_identifiable_ is False
        tr = mer.transform(X_empty[:7])
        assert tr["root_distance"].shape == (7,) and bool(np.all(np.isnan(tr["root_distance"])))
        assert bool(np.all(np.isnan(tr["pseudotime"])))


def test_abstained_rooted_emits_warning_nan_pseudotime_and_finite_root_distance():
    """On abstained rooted clouds, pseudotime_ is strictly NaN, warning is emitted, and root_distance_ is in [0, 1]."""
    rng = np.random.default_rng(22)
    u = np.sqrt(rng.uniform(0.0, 1.0, 400))
    th = rng.uniform(0.0, 2.0 * np.pi, 400)
    X_disk = np.column_stack([u * np.cos(th), u * np.sin(th)])
    X_gauss = rng.standard_normal((300, 10))
    X_const = np.full((60, 5), 2.5, dtype=np.float64)

    for name, X in (("disk", X_disk), ("gauss", X_gauss)):
        with pytest.warns(UserWarning, match="root_distance_"):
            m = Rheon(device="cpu", random_state=0).fit(X, root=0)
        assert m.abstained_ is True, name
        assert m.orientation_identifiable_ is False, name
        assert bool(np.all(m.is_static_)), name
        assert bool(np.all(np.isnan(m.pseudotime_))), name
        assert m.root_distance_ is not None and m.root_distance_.shape == (len(X),)
        assert m.root_distance_.dtype == np.float64
        assert bool(np.all(np.isfinite(m.root_distance_))), name
        assert float(np.min(m.root_distance_)) >= 0.0 and float(np.max(m.root_distance_)) <= 1.0
        # Even a cloud without an order is ordered by distance in the coordinates that the engine compares cells in.
        p = geom.project(X)
        y = p.inverse_rows(p.metric())
        assert float(spearmanr(m.root_distance_, np.linalg.norm(y - y[0], axis=1))[0]) > 0.60, name
        tr = m.transform(X)
        assert bool(np.all(np.isnan(tr["pseudotime"])))
        assert float(np.max(np.abs(tr["root_distance"] - m.root_distance_))) < 1e-12

    with pytest.warns(UserWarning, match="root_distance_"):
        mc = Rheon(device="cpu", random_state=0).fit(X_const, root=0)
    assert mc.abstained_ is True
    assert bool(np.all(np.isnan(mc.pseudotime_)))
    assert bool(np.all(mc.root_distance_ == 0.0))
    assert bool(np.all(mc.transform(X_const[:8])["root_distance"] == 0.0))


def test_orientation_identifiable_attribute_matches_components():
    """Model-level orientation_identifiable_ matches any(c.orientation_identifiable) and rejects shuffled time."""
    rng = np.random.default_rng(29)
    s = rng.uniform(0.0, 1.0, 250)
    X = _embed(np.column_stack([3.0 * s, 0.8 * np.sin(np.pi * s)]), 12, rng, 0.04)

    mu = Rheon(device="cpu", random_state=0).fit(X)
    assert mu.orientation_identifiable_ is False

    mr = Rheon(device="cpu", random_state=0).fit(X, root=int(np.argmin(s)))
    assert mr.orientation_identifiable_ is True
    assert mr.summary()["orientation_identifiable"] is True

    mt = Rheon(device="cpu", random_state=0).fit(X, time_labels=s)
    assert mt.orientation_identifiable_ is True

    msh = Rheon(device="cpu", random_state=0).fit(X, time_labels=rng.permutation(s))
    assert msh.orientation_identifiable_ is False
    for m in (mu, mr, mt, msh):
        expected = any(bool(c.get("orientation_identifiable", False)) for c in m.components_)
        assert m.orientation_identifiable_ is expected


def test_every_cell_has_a_distance_from_the_root():
    """Cells of other components lie beyond the place where their piece is joined; inside the component of the root the order is that of pseudotime_."""
    rng = np.random.default_rng(33)
    s = rng.uniform(0.0, 1.0, 300)
    X_arc = np.hstack([3.0 * s[:, None], 0.8 * np.sin(np.pi * s)[:, None], np.zeros((300, 8))]) + rng.normal(0, 0.03, (300, 10))
    u = np.sqrt(rng.uniform(0.0, 1.0, 300))
    th = rng.uniform(0.0, 2.0 * np.pi, 300)
    X_disk = np.hstack([np.zeros((300, 2)), u[:, None] * np.cos(th)[:, None], u[:, None] * np.sin(th)[:, None], np.full((300, 1), 25.0), np.zeros((300, 5))]) + rng.normal(0, 0.03, (300, 10))
    X = np.vstack([X_arc, X_disk])
    r_arc = int(np.argmin(s))

    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        ma = Rheon(device="cpu", random_state=0).fit(X, root=r_arc)
    assert not any("root_distance_" in str(w.message) for w in rec)
    assert len(ma.components_) == 2
    assert float(spearmanr(ma.pseudotime_[:300], ma.root_distance_[:300])[0]) > 0.99

    with pytest.warns(UserWarning, match="root_distance_"):
        md = Rheon(device="cpu", random_state=0).fit(X, root=300)
    assert bool(np.all(np.isnan(md.pseudotime_[300:])))
    assert bool(np.all(np.isfinite(md.pseudotime_[:300])))
    # The walk has to leave the disk before it reaches the arc.
    assert float(np.mean(md.root_distance_[:300, None] > md.root_distance_[None, 300:])) > 0.75

    mask = np.zeros(600, dtype=bool)
    mask[r_arc] = True
    mask[300] = True
    with pytest.warns(UserWarning, match="root_distance_"):
        mb = Rheon(device="cpu", random_state=0).fit(X, root=mask)
    for m, root in ((ma, [r_arc]), (md, [300]), (mb, [r_arc, 300])):
        assert bool(np.all(np.isfinite(m.root_distance_)))
        assert bool(np.all(m.root_distance_[root] == 0.0))
        assert float(m.root_distance_.min()) == 0.0 and float(m.root_distance_.max()) == 1.0


@pytest.mark.parametrize("roots", [[3], [3, 140]])
def test_the_root_distance_is_the_averaged_rank_of_arrival(roots):
    """The definition, by dense algebra, where the fit certifies all cells and where it certifies none."""
    from scipy.stats import rankdata
    from rheon.geometry import project
    from rheon.graph import lifetime, neighborhood, tract_size, transport

    rng = np.random.default_rng(12)
    s = np.sort(rng.uniform(0.0, 1.0, 180))
    path = _embed(np.column_stack([4.0 * s, np.sin(np.pi * s)]), 10, rng, 0.05)
    cloud = rng.standard_normal((180, 10))
    for X, static in ((path, False), (cloud, True)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            m = Rheon(device="cpu", random_state=0).fit(X, root=roots)
        assert m.abstained_ is static
        p = project(X)
        y, k, n = p.metric(), tract_size(len(X)), len(X)
        local = neighborhood(y, k)
        w = transport(y, local).p.toarray()
        at = [int(np.flatnonzero(p.order == r)[0]) for r in roots]
        # The chance to be at the root after the next step, before the walk dies; the root itself is seen from its neighbors.
        green = np.linalg.inv(np.eye(n) - np.exp(-1 / lifetime(n)) * w)[:, at].sum(axis=1)
        source = np.log(green)
        if len(roots) == 1:
            source[at[0]] = np.log(w[at[0]] @ green) - 1 / lifetime(n)
        work = w @ (source.max() - source)
        reference = local.average(rankdata(np.round(work, 9)))
        reference = (reference - reference.min()) / np.ptp(reference)
        reference[at] = 0.0
        assert np.max(np.abs(m.root_distance_[p.order] - reference)) < 1e-9


def test_singleton_outlier_root_no_crash():
    """Rooting on an isolated singleton component gives 0 at that cell and a finite distance everywhere else."""
    rng = np.random.default_rng(44)
    X = rng.standard_normal((120, 8))
    X[0] = np.array([100.0] + [0.0] * 7)
    with pytest.warns(UserWarning, match="root_distance_"):
        m = Rheon(device="cpu", random_state=0).fit(X, root=0)
    assert m.abstained_ is True
    assert bool(np.all(np.isnan(m.pseudotime_)))
    assert m.root_distance_[0] == 0.0
    assert bool(np.all(np.isfinite(m.root_distance_))) and float(m.root_distance_.max()) == 1.0


def test_root_gives_direction_never_evidence_and_whitened_tangent_rotation():
    """Certify verdict is strictly invariant to moving root=; whitened tangent rotation certifies curved paths."""
    rng = np.random.default_rng(55)
    # 1. Static nulls: identical abstain verdict across None, random, end-group, and most-extreme root
    ell = rng.standard_normal((250, 20)) * np.r_[10.0, 5.0, 2.5, np.ones(17)]
    c5 = rng.standard_normal((5, 20)); c5 /= np.linalg.norm(c5, axis=1, keepdims=True); c5 *= 2.8
    X_c5 = np.vstack([rng.standard_normal((sz, 20)) * 0.8 + c5[i] for i, sz in enumerate([100, 80, 60, 50, 40])])
    X_c3 = np.vstack([rng.standard_normal((100, 20)) + np.r_[p, np.zeros(19)] for p in (-3.0, 0.0, 3.0)])
    u = np.sqrt(rng.uniform(0.0, 1.0, 300)); th = rng.uniform(0.0, 2.0 * np.pi, 300)
    X_dk = _embed(np.column_stack([u * np.cos(th), u * np.sin(th)]), 15, rng, 0.02)

    for name, Xn in (
        ("gauss", rng.standard_normal((150, 20))),
        ("ell_3axis", ell),
        ("t3", rng.standard_t(3.0, (200, 20))),
        ("disk2", X_dk),
        ("c3_row", X_c3),
        ("c5_ov", X_c5),
    ):
        rb = int(np.argmax(np.sum((Xn - Xn.mean(0)) ** 2, axis=1)))
        rr = int(rng.integers(0, len(Xn)))
        verdicts = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            for rc in (None, 0, rr, rb):
                mn = Rheon(device="cpu", random_state=0).fit(Xn, root=rc)
                verdicts.append(bool(mn.abstained_))
                if mn.abstained_:
                    assert bool(np.all(np.isnan(mn.pseudotime_)))
        assert all(v == verdicts[0] for v in verdicts), f"{name} verdict changed with root: {verdicts}"
        assert verdicts[0] is True, f"{name} falsely certified"

    # 2. Curved arc where whitened tangent rotation detects structure: certified both rooted (either end) and unrooted
    rg = np.random.default_rng(70000 + 20 * 100 + 250 + 2)
    th_a = rg.uniform(0.0, np.pi, 250)
    R = 20.0 / np.pi
    X_arc = rg.standard_normal((250, 20))
    X_arc[:, 0] += R * np.cos(th_a)
    X_arc[:, 1] += R * np.sin(th_a)
    r_lo = int(np.argmin(th_a))
    r_hi = int(np.argmax(th_a))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        mu = Rheon(device="cpu", random_state=0).fit(X_arc)
        mlo = Rheon(device="cpu", random_state=0).fit(X_arc, root=r_lo)
        mhi = Rheon(device="cpu", random_state=0).fit(X_arc, root=r_hi)
    assert mu.abstained_ is False
    assert mlo.abstained_ is False
    assert mhi.abstained_ is False
    assert float(spearmanr(th_a, mlo.pseudotime_)[0]) > 0.85
    assert float(spearmanr(th_a, mhi.pseudotime_)[0]) < -0.85

    # Exact permutation, rotation, scale/shift, and seed invariance on root_distance_
    perm = rg.permutation(250)
    rp = int(np.where(perm == r_lo)[0][0])
    Q, _ = np.linalg.qr(rg.standard_normal((20, 20)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        mp = Rheon(device="cpu", random_state=0).fit(X_arc[perm], root=rp)
        mrot = Rheon(device="cpu", random_state=0).fit(X_arc @ Q, root=r_lo)
        msc = Rheon(device="cpu", random_state=0).fit(X_arc * 1e-4 + 1e3, root=r_lo)
        msd = Rheon(device="cpu", random_state=42).fit(X_arc, root=r_lo)
    assert float(np.max(np.abs(mlo.root_distance_[perm] - mp.root_distance_))) < 1e-10
    assert float(np.max(np.abs(mlo.root_distance_ - mrot.root_distance_))) < 1e-10
    assert float(np.max(np.abs(mlo.root_distance_ - msc.root_distance_))) < 1e-6
    assert float(np.max(np.abs(mlo.root_distance_ - msd.root_distance_))) == 0.0


def test_poisson_veto_and_boolean_mask_tie_invariance_and_anndata():
    """Poisson veto stays active with root=, boolean-mask ties are permutation-invariant, embed_anndata writes rheon_root_distance."""
    from sklearn.decomposition import PCA
    from rheon import embed_anndata

    rng = np.random.default_rng(66)
    n, g = 600, 300
    L = 500.0 * (20.0 ** np.linspace(0.0, 1.0, n))
    C = rng.poisson(np.outer(L, rng.dirichlet(np.full(g, 0.5)))).astype(np.float64)
    X_log = PCA(n_components=15, random_state=0).fit_transform(np.log1p(1e4 * C / np.maximum(C.sum(1, keepdims=True), 1.0)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        mp = Rheon(device="cpu", random_state=0).fit(X_log, root=0, counts=C)
    assert mp.abstained_ is True and bool(np.all(np.isnan(mp.pseudotime_)))

    s = np.linspace(0.0, 1.0, 100)
    X = _embed(np.column_stack([3.0 * s, 0.8 * np.sin(np.pi * s)]), 10, rng, 0.03)
    mask = np.zeros(100, dtype=bool); mask[0] = True; mask[1] = True
    perm = rng.permutation(100)
    m0 = Rheon(device="cpu", random_state=0).fit(X, root=mask)
    mperm = Rheon(device="cpu", random_state=0).fit(X[perm], root=mask[perm])
    assert float(np.max(np.abs(m0.root_distance_[perm] - mperm.root_distance_))) < 1e-10
    assert float(np.max(np.abs(m0.pseudotime_[perm] - mperm.pseudotime_))) < 1e-10

    ad = pytest.importorskip("anndata")
    a1 = ad.AnnData(X=X.copy()); a1.obsm["X_pca"] = X
    a1, m1 = embed_anndata(a1, device="cpu", random_state=0)
    assert "rheon_root_distance" not in a1.obs and m1.root_distance_ is None

    a2 = ad.AnnData(X=X.copy()); a2.obsm["X_pca"] = X
    a2, m2 = embed_anndata(a2, root=0, device="cpu", random_state=0)
    assert "rheon_root_distance" in a2.obs and m2.root_distance_ is not None
    assert float(np.max(np.abs(a2.obs["rheon_root_distance"].to_numpy() - m2.root_distance_))) == 0.0

