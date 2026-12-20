"""Regression tests for Rheon v0.8.1: seed determinism and rooted static-null abstention."""
import numpy as np
from scipy.stats import spearmanr
from rheon import Rheon


def test_ten_seed_determinism_on_bottleneck_trajectory():
    """Changing only random_state across 10 seeds yields identical rooted pseudotime on a bottlenecked lineage."""
    rng = np.random.default_rng(2026)
    # Dense early cluster + sparse transitional bottleneck + dense mature cloud in 15-D
    s_early = rng.uniform(0.0, 0.25, 350)
    s_mid = rng.uniform(0.25, 0.65, 120)
    s_late = rng.uniform(0.65, 1.0, 730)
    s = np.concatenate([s_early, s_mid, s_late])
    curve = np.column_stack([3.0 * s, 1.2 * np.sin(np.pi * s), 0.5 * np.cos(2.0 * np.pi * s)])
    Q, _ = np.linalg.qr(rng.standard_normal((15, 3)))
    X = (curve @ Q.T + rng.normal(0.0, 0.08, (len(s), 15))).astype(np.float64)
    root_idx = int(np.argmin(s))

    seeds = (0, 1, 2, 3, 4, 5, 6, 7, 8, 42)
    pt0 = None
    rhos = []
    for sd in seeds:
        m = Rheon(device="cpu", random_state=sd).fit(X, root=root_idx)
        assert m.abstained_ is False
        assert m.n_cycles_ == 0
        if pt0 is None:
            pt0 = m.pseudotime_.copy()
        else:
            assert float(np.max(np.abs(m.pseudotime_ - pt0))) == 0.0
        rhos.append(float(spearmanr(s, m.pseudotime_)[0]))
    assert min(rhos) > 0.90
    assert (max(rhos) - min(rhos)) == 0.0


def test_rooted_structureless_nulls_abstain_including_megascale():
    """Supplying root= does not bypass static-null abstention on structureless clouds (standard & N=80k)."""
    rng = np.random.default_rng(5050)
    n = 1500
    Q20, _ = np.linalg.qr(rng.standard_normal((20, 2)))
    Q20_3, _ = np.linalg.qr(rng.standard_normal((20, 3)))
    rr = np.sqrt(rng.uniform(0.0, 1.0, n))
    th = rng.uniform(0.0, 2.0 * np.pi, n)

    ell = rng.standard_normal((n, 30))
    ell[:, 0] *= 10.0
    bim = rng.standard_normal((n, 20))
    bim[n // 2 :, 0] += 3.0
    five_cl = np.vstack([rng.standard_normal((300, 20)) + np.array([i * 15.0] + [0.0] * 19) for i in range(5)])

    nulls = {
        "iso_gauss_30d": rng.standard_normal((n, 30)),
        "ellipsoid_10to1": ell,
        "student_t3": rng.standard_t(3.0, size=(n, 30)),
        "uniform_disk_2d": np.column_stack([rr * np.cos(th), rr * np.sin(th)]) @ Q20.T + rng.normal(0.0, 0.02, (n, 20)),
        "uniform_cube_3d": rng.uniform(-1.0, 1.0, (n, 3)) @ Q20_3.T + rng.normal(0.0, 0.02, (n, 20)),
        "bimodal_sep3": bim,
        "five_clusters": five_cl,
    }
    mask_root = np.zeros(n, dtype=bool)
    mask_root[:5] = True

    for name, X in nulls.items():
        m_int = Rheon(device="cpu", random_state=0).fit(X, root=0)
        assert m_int.abstained_ is True and m_int.n_cycles_ == 0, f"rooted(0) failed to abstain on {name}"
        m_msk = Rheon(device="cpu", random_state=0).fit(X, root=mask_root)
        assert m_msk.abstained_ is True and m_msk.n_cycles_ == 0, f"rooted(mask) failed to abstain on {name}"

    # Megascale streaming path (N = 80,000 > 50,000): both Gaussian and 2-D disk abstain with root=0
    n80 = 80_000
    X_g80 = rng.standard_normal((n80, 30)).astype(np.float32)
    m_g80 = Rheon(device="cpu", random_state=0).fit(X_g80, root=0)
    assert m_g80.abstained_ is True and m_g80.n_cycles_ == 0

    rr80 = np.sqrt(rng.uniform(0.0, 1.0, n80))
    th80 = rng.uniform(0.0, 2.0 * np.pi, n80)
    X_d80 = (np.column_stack([rr80 * np.cos(th80), rr80 * np.sin(th80)]) @ Q20.T + rng.normal(0.0, 0.02, (n80, 20))).astype(np.float32)
    m_d80 = Rheon(device="cpu", random_state=0).fit(X_d80, root=0)
    assert m_d80.abstained_ is True and m_d80.n_cycles_ == 0

    # Active rooted trajectory still stays non-static
    s = rng.uniform(0.0, 1.0, 800)
    X_arc = np.column_stack([3.0 * s, 0.8 * np.sin(np.pi * s)]) @ Q20.T + rng.normal(0.0, 0.04, (800, 20))
    m_arc = Rheon(device="cpu", random_state=0).fit(X_arc, root=int(np.argmin(s)))
    assert m_arc.abstained_ is False
    assert float(spearmanr(s, m_arc.pseudotime_)[0]) > 0.99


def test_leave_self_out_conformal_ood_calibration_and_power():
    """Exact leave-self-out kernel density (z_cell - 1 on landmarks) calibrates ID p_id ~ 5% and detects moderate OOD."""
    rng = np.random.default_rng(7711)
    # N = 200 <= 256 exercises the 100%-landmark path (M == N) where self-kernel removal is critical.
    s = rng.uniform(0.0, 1.0, 200)
    Q, _ = np.linalg.qr(rng.standard_normal((15, 2)))
    X_train = np.column_stack([3.0 * s, 0.8 * np.sin(np.pi * s)]) @ Q.T + rng.normal(0.0, 0.04, (200, 15))
    m = Rheon(device="cpu", random_state=0).fit(X_train)

    s_id = rng.uniform(0.0, 1.0, 200)
    X_id = np.column_stack([3.0 * s_id, 0.8 * np.sin(np.pi * s_id)]) @ Q.T + rng.normal(0.0, 0.04, (200, 15))
    # Moderate in-subspace off-curve OOD shift (0.45 along the 2nd signal-subspace axis)
    X_ood = X_id + 0.45 * Q[:, 1][None, :]

    p_id = m.transform(X_id)["p_id"]
    p_ood = m.transform(X_ood)["p_id"]
    id_rej = float(np.mean(p_id < 0.05))
    ood_det = float(np.mean(p_ood < 0.05))
    assert 0.01 <= id_rej <= 0.12, f"ID rejection at alpha=0.05 miscalibrated: {id_rej}"
    assert 0.35 <= float(np.median(p_id)) <= 0.65, f"ID median p_id shifted away from 0.5: {np.median(p_id)}"
    assert ood_det >= 0.70, f"Moderate OOD detection collapsed: {ood_det}"
