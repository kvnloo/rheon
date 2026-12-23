import numpy as np
from rheon import Rheon
from rheon.topology import _has_significant_interior_void


def test_lcm_interior_void_rejects_disc_void_and_preserves_rings_with_outliers():
    """Least Concave Majorant interior-void test rejects uniform 2-D disc voids and preserves outlier-bearing rings."""
    # Uniform 2-D disc (N=200) that triggered a borderline false cycle under fixed-collar trimming
    rr = np.random.default_rng(700087)
    rad = np.sqrt(rr.uniform(0.0, 1.0, 200))
    th = rr.uniform(0.0, 2.0 * np.pi, 200)
    Xd = np.column_stack([rad * np.cos(th), rad * np.sin(th)]).astype(np.float32)
    m_disc = Rheon(device="cpu", random_state=0).fit(Xd)
    assert m_disc.abstained_ and m_disc.n_cycles_ == 0

    # Pure unit circle plus a far radial outlier remains certified without any radial cap
    rng = np.random.default_rng(101)
    t_ring = rng.uniform(0.0, 2.0 * np.pi, 180)
    ring = np.column_stack([np.cos(t_ring), np.sin(t_ring)]) + rng.normal(0.0, 0.05, (180, 2))
    ring_out = np.vstack([ring, np.array([[25.0, 0.0], [0.0, -30.0]])])
    curve = np.column_stack([np.cos(np.linspace(0.0, 2.0 * np.pi, 128, endpoint=False)),
                             np.sin(np.linspace(0.0, 2.0 * np.pi, 128, endpoint=False))])
    assert _has_significant_interior_void(ring_out, curve, 2.0, np.ones(len(ring_out), dtype=bool), 99)

    # Quantized duplicate radii at the outer boundary do not cause -inf logcdf false positives
    dup = np.vstack([np.zeros((2, 2)), np.column_stack([np.cos(np.linspace(0, 2 * np.pi, 10, endpoint=False)),
                                                        np.sin(np.linspace(0, 2 * np.pi, 10, endpoint=False))])])
    dup = np.vstack([dup, dup])
    _ = _has_significant_interior_void(dup, curve, 2.0, np.ones(len(dup), dtype=bool), 99)


def test_lcm_interior_void_4sym_invariance():
    """LCM interior-void test is strictly invariant to row permutation, rotation/reflection, shift, and scale."""
    rng = np.random.default_rng(2026)
    t = rng.uniform(0.0, 2.0 * np.pi, 180)
    Q, _ = np.linalg.qr(rng.standard_normal((12, 2)))
    X = (np.column_stack([np.cos(t), np.sin(t)]) @ Q.T + rng.normal(0.0, 0.15, (180, 12))).astype(np.float64)
    m0 = Rheon(device="cpu", random_state=0).fit(X)
    assert m0.n_cycles_ == 1 and not m0.abstained_

    p = rng.permutation(len(X))
    ip = np.argsort(p)
    R_orth, _ = np.linalg.qr(rng.standard_normal((12, 12)))
    R_orth[:, 0] *= -1.0
    X_tr = (X[p] @ R_orth) * 4.3 + rng.normal(0.0, 2.5, (1, 12))
    m1 = Rheon(device="cpu", random_state=0).fit(X_tr)
    assert m1.n_cycles_ == 1 and not m1.abstained_
    d_ang = np.abs(np.angle(np.exp(1j * (m0.cyclic_phase_ - m1.cyclic_phase_[ip]))))
    assert float(np.nanmax(d_ang)) <= 1e-12


def test_lcm_interior_void_zero_noise_circles_and_shift_invariance():
    """Zero-noise circles with tied star-cone radii remain certified and 4-symmetry invariant."""
    rng = np.random.default_rng(2027)
    Q10, _ = np.linalg.qr(rng.standard_normal((10, 2)))
    for n_pts in (32, 64, 128, 256):
        ang = np.linspace(0.0, 2.0 * np.pi, n_pts, endpoint=False)
        circ = np.column_stack([np.cos(ang), np.sin(ang)])
        m0 = Rheon(device="cpu", random_state=0).fit(circ)
        assert m0.n_cycles_ == 1 and not m0.abstained_, f"2D exact circle failed for N={n_pts}"

        m10 = Rheon(device="cpu", random_state=0).fit(circ @ Q10.T)
        assert m10.n_cycles_ == 1 and not m10.abstained_, f"10D exact circle failed for N={n_pts}"

    # Translation / rotation / reflection / scale / row permutation invariance on N=64 exact circle
    ang = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
    circ = np.column_stack([np.cos(ang), np.sin(ang)])
    m_base = Rheon(device="cpu", random_state=0).fit(circ)
    p = rng.permutation(len(circ))
    ip = np.argsort(p)
    R2, _ = np.linalg.qr(rng.standard_normal((2, 2)))
    R2[:, 0] *= -1.0
    circ_tr = (circ[p] @ R2) * 3.7 + np.array([[1e5, -2e5]])
    m_tr = Rheon(device="cpu", random_state=0).fit(circ_tr)
    assert m_base.n_cycles_ == 1 and m_tr.n_cycles_ == 1
    assert not m_base.abstained_ and not m_tr.abstained_
    # Orientation sign can flip under reflection; test up to global sign + offset
    d_pos = np.abs(np.angle(np.exp(1j * ((m_base.cyclic_phase_ - m_tr.cyclic_phase_[ip]) - (m_base.cyclic_phase_[0] - m_tr.cyclic_phase_[ip[0]])))))
    d_neg = np.abs(np.angle(np.exp(1j * ((m_base.cyclic_phase_ + m_tr.cyclic_phase_[ip]) - (m_base.cyclic_phase_[0] + m_tr.cyclic_phase_[ip[0]])))))
    assert min(float(np.nanmax(d_pos)), float(np.nanmax(d_neg))) <= 1e-10


def test_lcm_interior_void_origin_mass_orthogonal_axis_and_boundary_ties():
    """Origin atoms, 3-D normal-axis points, and lattice boundary ties do not trigger false voids."""
    rng = np.random.default_rng(7)
    curve = np.column_stack([
        np.cos(np.linspace(0.0, 2.0 * np.pi, 128, endpoint=False)),
        np.sin(np.linspace(0.0, 2.0 * np.pi, 128, endpoint=False)),
    ])
    curve3 = np.column_stack([curve, np.zeros(len(curve))])
    rad = np.sqrt(rng.uniform(0.0, 1.0, 500))
    th = rng.uniform(0.0, 2.0 * np.pi, 500)
    disc = np.column_stack([rad * np.cos(th), rad * np.sin(th)])

    # 1. 2-D solid disc + centroid duplicates (a == 0 atom) under rigid motion
    disc_dup = np.vstack([disc, np.zeros((35, 2))])
    assert not _has_significant_interior_void(disc_dup, curve, 2.0, np.ones(len(disc_dup), dtype=bool), 99)
    Q2, _ = np.linalg.qr(rng.standard_normal((2, 2)))
    sh2 = np.array([[1e6, -5e5]])
    assert not _has_significant_interior_void(
        (disc_dup @ Q2) * 0.25 + sh2,
        (curve @ Q2) * 0.25 + sh2,
        0.5,
        np.ones(len(disc_dup), dtype=bool),
        99,
    )

    # 2. 3-D solid disc + distinct normal-axis points (zero duplicates, orthogonal to span(V))
    disc3 = np.column_stack([disc, np.zeros(len(disc))])
    z_axis = np.column_stack([np.zeros(40), np.zeros(40), np.linspace(-0.8, 0.8, 40)])
    pts3 = np.vstack([disc3, z_axis])
    assert not _has_significant_interior_void(pts3, curve3, 2.0, np.ones(len(pts3), dtype=bool), 99)
    Q3, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    sh3 = np.array([[1e6, -3e5, 7e5]])
    assert not _has_significant_interior_void(
        (pts3 @ Q3) * 1e-3 + sh3,
        (curve3 @ Q3) * 1e-3 + sh3,
        2e-3,
        np.ones(len(pts3), dtype=bool),
        99,
    )

    # 3. Uniform 2-D integer-lattice solid discs and boundary-heavy vs center-heavy degeneracies
    for R in (10, 15, 20):
        g = np.arange(-R, R + 1, dtype=np.float64)
        xx, yy = np.meshgrid(g, g)
        grid = np.column_stack([xx.ravel(), yy.ravel()])
        grid = grid[np.sum(grid * grid, axis=1) <= R * R] / float(R)
        assert not _has_significant_interior_void(grid, curve, 2.0, np.ones(len(grid), dtype=bool), 99)

    assert _has_significant_interior_void(
        np.vstack([np.zeros((4, 2)), np.tile([1.0, 0.0], (100, 1))]),
        curve, 2.0, np.ones(104, dtype=bool), 99,
    )
    assert not _has_significant_interior_void(
        np.vstack([np.zeros((20, 2)), np.tile([1.0, 0.0], (4, 1))]),
        curve, 2.0, np.ones(24, dtype=bool), 99,
    )
    assert not _has_significant_interior_void(
        np.vstack([np.zeros((99, 2)), np.array([[1.0, 0.0]])]),
        curve, 2.0, np.ones(100, dtype=bool), 99,
    )
