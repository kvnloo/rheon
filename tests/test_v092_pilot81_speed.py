"""Regression tests for certified pure-NumPy dyadic heat-moment pilot acceleration."""
from __future__ import annotations

import itertools
import math
import tracemalloc

import numpy as np
import pytest

import rheon.geometry as rg
from rheon import Rheon


def _bit_equal_pair(a: tuple[float, float], b: tuple[float, float]) -> bool:
    for x, y in zip(a, b):
        if math.isnan(x) and math.isnan(y):
            continue
        bx = int(np.float64(x).view(np.int64))
        by = int(np.float64(y).view(np.int64))
        if bx != by:
            return False
    return True


def test_interval_selector_property():
    """Whenever the interval selector accepts an index, native must match on every curve in the box."""
    rng = np.random.default_rng(20261221)
    accepted = 0
    checked_curves = 0

    for trial in range(1500):
        n = int(rng.choice([1, 2, 3, 4, 5, 6, 7, 12, 96]))
        kind = int(rng.integers(0, 7))
        if kind == 0:
            m = rng.uniform(-0.2, 3.0, n)
        elif kind == 1:
            m = np.cumsum(rng.normal(0.0, 0.3, n)) + 1.0
        elif kind == 2:
            # Ties and exact 0.5 / 0.25 ratios
            m = np.round(rng.uniform(0.0, 2.5, n) * 8.0) / 8.0
        elif kind == 3:
            x = np.linspace(0.0, 1.0, n)
            m = np.zeros(n, dtype=np.float64)
            for _ in range(int(rng.integers(1, 4))):
                m += rng.uniform(0.3, 2.5) * np.exp(
                    -((x - rng.uniform(0.0, 1.0)) / rng.uniform(0.03, 0.3)) ** 2
                )
        elif kind == 4:
            m = np.round(np.cumsum(rng.integers(-2, 3, n)) / 4.0 + 1.0, 2)
        elif kind == 5:
            # Near-exact 0.25 prominence ratio with few-ulp perturbations
            m = np.zeros(n, dtype=np.float64)
            if n >= 3:
                m[1] = 1.0
                eps = float(np.finfo(np.float64).eps)
                m[0] = 0.75 + rng.integers(-16, 17) * eps
                m[2] = 0.75 + rng.integers(-16, 17) * eps
                if n > 3:
                    m[3:] = rng.uniform(0.0, 1.5, n - 3)
        else:
            m = np.full(n, float(rng.choice([0.25, 0.5, 1.0]))) + float(
                rng.choice([0.0, 1e-15, 1e-9])
            ) * rng.normal(size=n)

        scale = float(rng.choice([0.0, 1e-15, 1e-9, 1e-4, 0.02, 0.3]))
        e = scale * rng.uniform(0.0, 1.0, n) if rng.random() < 0.7 else np.full(n, scale)
        rel = float(rng.choice([0.25, 0.15, 0.4]))
        d_min = float(rng.choice([0.5, 0.25, 1.0]))

        idx = rg._first_persistent_peak_1d_interval(m, e, rel_prom_min=rel, d_min=d_min)
        if idx is None:
            continue
        accepted += 1
        a = np.nextafter(m - e, -np.inf)
        b = np.nextafter(m + e, np.inf)

        if n <= 6:
            for combo in itertools.product((0, 1, 2), repeat=n):
                c = np.asarray(combo, dtype=np.int64)
                d = np.where(c == 0, a, np.where(c == 1, m, b))
                got = rg._first_persistent_peak_1d(d, rel_prom_min=rel, d_min=d_min)
                assert got == idx, f"Mismatch on trial={trial}, n={n}, idx={idx}, got={got}"
                checked_curves += 1
        else:
            candidates = [a.copy(), b.copy(), m.copy()]
            for base, other in ((a, b), (b, a)):
                for k in (idx - 1, idx, idx + 1):
                    if 0 <= k < n:
                        d = base.copy()
                        d[k] = other[k]
                        candidates.append(d)
                d1 = base.copy()
                d1[idx:] = other[idx:]
                candidates.append(d1)
                d2 = base.copy()
                d2[: idx + 1] = other[: idx + 1]
                candidates.append(d2)
                d3 = base.copy()
                d3[::2] = other[::2]
                candidates.append(d3)
            for _ in range(25):
                c = rng.integers(0, 4, n)
                candidates.append(
                    np.where(
                        c == 0,
                        a,
                        np.where(c == 1, b, np.where(c == 2, m, a + (b - a) * rng.random(n))),
                    )
                )
            for d in candidates:
                got = rg._first_persistent_peak_1d(d, rel_prom_min=rel, d_min=d_min)
                assert got == idx, f"Mismatch on trial={trial}, n={n}, idx={idx}, got={got}"
                checked_curves += 1

    assert accepted > 300
    assert checked_curves > 20000

    # Invalid boxes must return None cleanly
    assert rg._first_persistent_peak_1d_interval(np.array([]), np.array([])) is None
    assert rg._first_persistent_peak_1d_interval(np.ones(4), np.ones(3)) is None
    assert rg._first_persistent_peak_1d_interval(np.array([1.0, np.nan, 1.0]), np.ones(3)) is None
    assert rg._first_persistent_peak_1d_interval(np.ones(4), np.array([0.1, -0.1, 0.1, 0.1])) is None
    assert rg._first_persistent_peak_1d_interval(np.ones(4), np.array([0.1, np.inf, 0.1, 0.1])) is None


def test_pilot_bit_equality_diverse_and_adversarial():
    """Forced-native vs dyadic-moment pilot must be bit-for-bit identical across all regimes."""
    rng = np.random.default_rng(12345)
    cases: list[tuple[str, np.ndarray]] = []

    # Small to large smooth manifolds & Gaussians
    for n, d in [(2, 3), (3, 2), (5, 4), (10, 5), (64, 8), (257, 10), (600, 12), (1024, 15)]:
        cases.append((f"gauss_{n}x{d}", rng.normal(size=(n, d))))
    th = rng.uniform(0.0, np.pi, 1500)
    arc = np.column_stack([5.0 * np.cos(th), 5.0 * np.sin(th), rng.normal(0.0, 0.2, (1500, 8))])
    cases.append(("arc_1500x10", arc))
    cases.append(("arc_shuffled", arc[rng.permutation(len(arc))]))
    cases.append(("over_4096", rng.normal(size=(4500, 6))))

    # Degenerate, duplicates, lattice, simplex (single unique positive distance)
    cases.append(("all_zeros", np.zeros((100, 5))))
    cases.append(("duplicates", np.vstack([np.zeros((200, 4)), np.ones((200, 4))])))
    grid = np.stack(np.meshgrid(np.arange(12), np.arange(12)), axis=-1).reshape(-1, 2).astype(float)
    cases.append(("lattice_144", grid))
    cases.append(("simplex_64", np.eye(64, dtype=np.float64)))

    # Multiscale / nested scales / extreme ratios / outliers / float32
    nested = np.vstack(
        [
            rng.normal(0.0, 1e-4, (200, 4)),
            rng.normal(0.0, 1.0, (200, 4)) + 10.0,
            rng.normal(0.0, 1e3, (200, 4)) + 1e4,
        ]
    )
    cases.append(("nested_3scales", nested))
    cases.append(("scale_1e-5", rng.normal(size=(400, 5)) * 1e-5))
    cases.append(("scale_1e5", rng.normal(size=(400, 5)) * 1e5))
    cases.append(("scale_1e150", rng.normal(size=(200, 4)) * 1e150))
    cases.append(("scale_1e-150", rng.normal(size=(200, 4)) * 1e-150))
    sub_mix = rng.normal(size=(300, 4))
    sub_mix[:50] = sub_mix[0] + np.ldexp(1.0, -1040) * rng.uniform(0.0, 1.0, (50, 4))
    cases.append(("subnormal_mixed", sub_mix))
    out_case = rng.normal(size=(400, 5))
    out_case[0, 0] = 1e75
    cases.append(("extreme_outlier", out_case))
    cases.append(("float32_cast", rng.normal(size=(600, 10)).astype(np.float32).astype(np.float64)))

    # Bimodal tied clusters (prominence edge case)
    bimod = np.vstack([rng.normal(-6.0, 0.3, (300, 5)), rng.normal(6.0, 0.3, (300, 5))])
    cases.append(("bimodal_600", bimod))

    # Non-finite input must match native without crashing
    nan_x = rng.normal(size=(100, 4))
    nan_x[3, 1] = np.nan
    cases.append(("with_nan", nan_x))

    n_compressed = 0
    for name, X in cases:
        got_mom = rg._berry_harlim_pilot(X, _use_moments=True)
        got_nat = rg._berry_harlim_pilot(X, _use_moments=False)
        assert _bit_equal_pair(got_mom, got_nat), f"{name}: mom={got_mom} != nat={got_nat}"

        # Also verify error-box enclosure whenever moments succeeds
        D2, grid_g = rg._pilot_distance_grid(X)
        if grid_g is not None:
            res = rg._eval_dyadic_heat_moments(D2, grid_g)
            if res is not None:
                s_approx, d_approx, err_d = res
                ig = rg._first_persistent_peak_1d_interval(d_approx, err_d, rel_prom_min=0.25, d_min=0.5)
                if ig is not None:
                    n_compressed += 1
                    s_nat = rg._pilot_heat_means_native(D2, grid_g)
                    d_nat = rg._pilot_log_slope(s_nat, grid_g)
                    assert np.all(np.abs(d_nat - d_approx) <= err_d), f"{name}: slope outside certified box"

    assert n_compressed >= 10, f"Expected shortcut to fire on >=10 cases, got {n_compressed}"

    # Invariance across infrastructure parameters (bits, tile_bytes)
    X_ref = rng.normal(size=(600, 10))
    D2_ref, g_ref = rg._pilot_distance_grid(X_ref)
    assert g_ref is not None
    s_nat = rg._pilot_heat_means_native(D2_ref, g_ref)
    d_nat = rg._pilot_log_slope(s_nat, g_ref)
    ig_nat = rg._first_persistent_peak_1d(d_nat, rel_prom_min=0.25, d_min=0.5)
    for bits in (4, 6, 8, 10, 12):
        for tile_bytes in (4096, 65536, 1 << 20):
            res = rg._eval_dyadic_heat_moments(D2_ref, g_ref, bits=bits, tile_bytes=tile_bytes)
            if res is not None:
                _, d_a, e_a = res
                assert np.all(np.abs(d_nat - d_a) <= e_a)
                ig_b = rg._first_persistent_peak_1d_interval(d_a, e_a, rel_prom_min=0.25, d_min=0.5)
                if ig_b is not None:
                    assert ig_b == ig_nat


def test_dyadic_moments_nan_negative_overflow_fallback():
    """All invalid D2 / grid_g inputs must return None cleanly with zero exceptions."""
    rng = np.random.default_rng(7)
    D_ok = np.abs(rng.normal(2.0, 0.5, size=(64, 512))) + 1.0
    g_ok = np.geomspace(0.01, 10.0, 96)
    assert rg._eval_dyadic_heat_moments(D_ok, g_ok) is not None

    neg_nan = np.frombuffer(bytes([0, 0, 0, 0, 0, 0, 0xF8, 0xFF]), dtype=np.float64)[0]
    for bad_val in (
        np.float64(np.nan),
        neg_nan,
        np.float64(-1e-320),
        np.float64(-1.0),
        np.float64(np.inf),
        np.float64(-np.inf),
        np.ldexp(1.0, 1023),
    ):
        Db = D_ok.copy()
        Db[0, 0] = bad_val
        assert rg._pack_dyadic_heat_moments(Db) is None
        assert rg._eval_dyadic_heat_moments(Db, g_ok) is None

    assert rg._eval_dyadic_heat_moments(np.zeros((16, 16)), g_ok) is None
    assert rg._eval_dyadic_heat_moments(np.full((16, 16), np.ldexp(1.0, -1040)), g_ok) is None
    assert rg._eval_dyadic_heat_moments(np.empty((0, 0)), g_ok) is None
    assert rg._eval_dyadic_heat_moments(D_ok, np.array([1.0])) is None
    assert rg._eval_dyadic_heat_moments(D_ok, np.array([1.0, 1.0, 2.0])) is None
    assert rg._eval_dyadic_heat_moments(D_ok, np.array([-1.0, 1.0, 2.0])) is None
    assert rg._eval_dyadic_heat_moments(D_ok, np.array([1.0, np.nan, 2.0])) is None
    assert rg._eval_dyadic_heat_moments(D_ok, np.array([1.0, np.inf])) is None


def test_dyadic_moments_multiscale_memory_flat():
    """Wide-bin multiscale 512x4096 D2 must stay flat in peak memory (no 540 MB spike)."""
    rng = np.random.default_rng(42)
    D_multi = np.exp2(rng.uniform(-488.0, 488.0, size=(512, 4096)))
    grid_multi = np.geomspace(1e-12, 1e12, 96)

    tracemalloc.start()
    res = rg._eval_dyadic_heat_moments(D_multi, grid_multi)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak_bytes < 64 * 1024 * 1024, f"Peak traced RAM too high: {peak_bytes / 1e6:.2f} MB"
    assert res is not None
    _, d_approx, err_d = res
    s_nat = rg._pilot_heat_means_native(D_multi, grid_multi)
    d_nat = rg._pilot_log_slope(s_nat, grid_multi)
    assert np.all(np.abs(d_nat - d_approx) <= err_d)


def test_pilot_geometric_invariance():
    """Full Rheon fit retains <= 1e-12 scale/shift/rotation/permutation invariance."""
    rng = np.random.default_rng(99)
    n = 400
    th = np.linspace(0.0, np.pi, n)
    X = np.zeros((n, 10), dtype=np.float64)
    X[:, 0] = 5.0 * np.cos(th)
    X[:, 1] = 5.0 * np.sin(th)
    X += rng.normal(0.0, 0.2, (n, 10))
    root = 0

    m0 = Rheon(device="cpu", random_state=0).fit(X, root=root)
    assert not m0.abstained_

    # Shift + uniform scale + orthogonal rotation
    Q, _ = np.linalg.qr(rng.normal(size=(10, 10)))
    X_rot = (X * 7.5 + rng.normal(size=(1, 10)) * 20.0) @ Q
    m_rot = Rheon(device="cpu", random_state=0).fit(X_rot, root=root)
    assert m_rot.abstained_ == m0.abstained_
    assert np.max(np.abs(m_rot.pseudotime_ - m0.pseudotime_)) <= 1e-12
    assert np.max(np.abs(m_rot.root_distance_ - m0.root_distance_)) <= 1e-12

    # Row permutation
    perm = rng.permutation(n)
    inv_perm = np.argsort(perm)
    root_perm = int(inv_perm[root])
    m_perm = Rheon(device="cpu", random_state=0).fit(X[perm], root=root_perm)
    assert m_perm.abstained_ == m0.abstained_
    assert np.max(np.abs(m_perm.pseudotime_[inv_perm] - m0.pseudotime_)) <= 1e-12
    assert np.max(np.abs(m_perm.root_distance_[inv_perm] - m0.root_distance_)) <= 1e-12
