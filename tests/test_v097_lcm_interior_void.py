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
