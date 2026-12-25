import os
"""Calibration of switch responses under independent unequal-variance errors."""
import numpy as np
from scipy import sparse
from scipy.stats import binom

from rheon.drivers import driver_table, interaction_space


def _as_matrix(y, t, p):
    import pytest
    pytest.importorskip("pandas")
    frame = driver_table(y, None, None, t, p).sort_values("gene")
    return frame[["score", "pvalue", "qvalue"]].to_numpy()


def _design():
    rng = np.random.default_rng(165816)
    t = np.linspace(0., 1., 360)
    z = np.exp(rng.normal(size=(len(t), 3)))
    z /= z.sum(axis=1, keepdims=True)
    p = (1 - t[:, None]) / 3 + t[:, None] * z
    q, v = interaction_space(t, p)
    direction = rng.standard_normal(size=v.shape[1])
    slope = v @ direction * np.sqrt(len(t)) / np.linalg.norm(direction)
    return rng, t, p, q, v, slope


def test_precision_varies_with_slope_information():
    rng, t, p, q, v, slope = _design()
    n, d = 360, 1024
    sd = np.linalg.norm(v, axis=1) * np.sqrt(n / v.shape[1])
    errors = rng.normal(size=(n, d)) * sd[:, None]
    main = q @ rng.normal(size=(q.shape[1], d))
    y = main + errors
    observed = _as_matrix(y, t, p)
    # The residual projection removes every column of the baseline design.
    np.testing.assert_allclose(observed, _as_matrix(errors, t, p), atol=1e-11)
    hits = np.count_nonzero(observed[:, 1] <= .05)
    assert hits <= binom.ppf(.999, d, .05)
    positive = _as_matrix(y + slope[:, None] / 2, t, p)
    assert np.mean(positive[:, 1] <= .05) > .9


def test_switch_response_order_and_units():
    rng, t, p, q, v, slope = _design()
    y = rng.normal(size=(len(t), 13))
    y[:, :3] = np.column_stack((slope, p[:, 0], np.ones(len(t))))
    expected = _as_matrix(y, t, p)
    assert expected[0, 0] == 1 and expected[0, 1] < .05
    np.testing.assert_array_equal(expected[1:3], [[0., 1., 1.], [0., 1., 1.]])
    rows = rng.permutation(len(t))
    columns = rng.permutation(y.shape[1])
    actual = _as_matrix(sparse.csc_matrix(np.ldexp(y[rows][:, columns], 400)),
                        1 - t[rows], p[rows, ::-1])
    np.testing.assert_allclose(actual, expected[columns], atol=1e-12)


def test_tied_design_rows_have_exactly_the_same_contrasts():
    rng = np.random.default_rng(137408)
    n = 120
    times = np.linspace(0., 1., n)
    fates = np.exp(rng.normal(size=(n, 2)))
    fates /= fates.sum(axis=1, keepdims=True)
    groups = rng.integers(0, n // 3, size=n)
    t, p = times[groups], fates[groups]
    q, v = interaction_space(t, p)
    assert v.shape[1]
    for value in np.unique(groups):
        features = np.column_stack((q, v))[groups == value]
        np.testing.assert_array_equal(features, np.broadcast_to(features[0], features.shape))
    y = v[:, 0, None] + q[:, :1]
    np.testing.assert_array_equal(_as_matrix(y, t, p), [[1., 0., 0.]])


def test_unobserved_terminal_variance_is_not_positive_evidence():
    t = np.linspace(0., 1., 120)
    p = np.zeros(len(t))
    p[-2:] = 1.
    y = np.eye(len(t))[:, -2:]
    observed = _as_matrix(y, t, np.c_[p, 1 - p])
    np.testing.assert_array_equal(observed[:, 1:], np.ones((2, 2)))


def test_noise_model_matches_dense_products_and_constrained_fit():
    from scipy.optimize import nnls
    from rheon.variance import Noise, _moments

    rng, _, _, q, v, _ = _design()
    noise = Noise(q, v)
    n, k = v.shape
    h = np.column_stack((q, v))
    m = np.eye(n) - h @ h.T
    d = noise.design
    b = (m * m) @ d
    np.testing.assert_allclose(noise.expected, b, atol=1e-13)
    for j in range(3):
        # Solve without the reduced instrument frame.
        basis = h / np.sqrt(d[:, j:j+1])
        target = np.linalg.pinv(basis)[-k:].T / np.sqrt(d[:, j:j+1])
        z = noise.z
        np.testing.assert_allclose(z @ (z.T @ target), target, atol=1e-12)
    # Independent nonnegative least squares on the entire vectorized
    # covariance, then on the diagonally reweighted moment equations.
    ambient = np.column_stack([((m * col) @ m).ravel() for col in d.T])
    y = rng.normal(size=(n, 3)) * np.sqrt(d)
    residual = m @ y
    beta, _ = noise._fit(residual * residual)
    for j, e in enumerate(residual.T):
        start = nnls(ambient, np.outer(e, e).ravel())[0]
        w = np.sqrt(np.diag(m)) / (b @ start)
        direct = nnls(b * w[:, None], w * e**2)[0]
        np.testing.assert_allclose(beta[j], direct, atol=1e-11)
    axes, _ = noise._whiten(beta)
    variance = d @ beta.T
    z = noise.z
    empirical = ((y - q @ (q.T @ y)) / (1 - np.sum(q*q, axis=1))[:, None])**2
    observed, square = _moments(z, empirical, variance, axes)
    for j, a in enumerate(axes):
        weights = z @ a
        expect = weights.T @ (weights * variance[:, j:j+1])
        np.testing.assert_allclose(expect, np.eye(k), atol=1e-12)
        sandwich = weights.T @ (weights * empirical[:, j:j+1])
        np.testing.assert_allclose(observed[j], sandwich, atol=1e-12)
        share = variance[:, j] * np.sum(weights**2, axis=1)
        np.testing.assert_allclose(square[j], share @ share, atol=1e-14)


def test_zero_variance_rows_are_exact_equations():
    from rheon.variance import _contrast

    # The slope does not touch the first block of rows. Compare the
    # estimator to a full null-space solve that allows zero variances.
    rng = np.random.default_rng(37942)
    n = 75
    a = rng.normal(size=(n, 5))
    a[:20, 3:] = 0.
    shift = np.linalg.qr(a[:, 3:])[0]
    base = np.linalg.qr(a[:, :3] - shift @ (shift.T @ a[:, :3]))[0]
    full = np.column_stack((base, shift))
    estimator = _contrast(full, shift, 2)
    complement = np.linalg.qr(full, mode="complete")[0][:, 5:]
    sd = np.linalg.norm(shift, axis=1, keepdims=True)
    sd[:20] = 0.
    step = np.linalg.lstsq(complement * sd, shift * sd, rcond=None)[0]
    np.testing.assert_allclose(estimator, shift - complement @ step, atol=1e-12)
    np.testing.assert_allclose(full.T @ estimator, np.eye(5)[:, -2:], atol=1e-13)


def test_fitting_cost_matches_both_variance_differences():
    from scipy.optimize import nnls
    from rheon.variance import Noise

    rng, _, _, q, v, _ = _design()
    noise = Noise(q, v)
    n, k = v.shape
    z, d = noise.z, noise.design
    h = np.column_stack((q, v))
    m = np.eye(n) - h @ h.T
    b = (m*m) @ d
    row = np.diag(m)
    e = m @ (rng.normal(size=d.shape) * np.sqrt(d))
    beta, shifted = noise._fit(e*e)
    axes, rr = noise._whiten(beta)
    cost = noise._cost(axes, rr, shifted)
    for j, y in enumerate(e.T):
        # Independent diagonal regression, plus all symmetric gradient
        # points, using an explicit factorization rather than cone faces.
        gram = d.T @ b
        start = np.linalg.solve(gram, d.T @ (y*y))
        if np.any(start < 0):
            system = np.column_stack([((m * col) @ m).ravel() for col in d.T])
            start = nnls(system, np.outer(y, y).ravel())[0]
        w = row / (b @ start)**2
        design = np.sqrt(w[:, None]) * b
        target = y*y * np.sqrt(w)
        fit = nnls(design, target)[0]
        np.testing.assert_allclose(beta[j], fit, atol=1e-11)
        grad = b * (w * (b @ fit) / np.sqrt(row))[:, None]
        gram = grad.T @ grad
        p = gram.shape[0]
        eig, vec = np.linalg.eigh(gram)
        steps = (vec * np.sqrt(2*p*eig)) @ vec.T
        expected = np.zeros((k, k))
        u = z @ axes[j]
        base = d @ fit
        tied = z[:, k:]
        for a, delta in enumerate(np.vstack((steps, -steps))):
            move = np.linalg.lstsq(design.T, delta, rcond=None)[0]
            trial = nnls(design, target + move)[0]
            np.testing.assert_allclose(shifted[a, j], trial, atol=1e-11)
            alt = d @ trial
            sd = np.sqrt(alt[:, None])
            step = np.linalg.lstsq(tied * sd, u * sd, rcond=None)[0]
            other = u - tied @ step
            # Each estimator is cheaper under its own row variances.
            extra = (base - alt)[:, None]
            expected += other.T @ (extra * other) - u.T @ (extra * u)
        np.testing.assert_allclose(cost[j], expected / (2*p), atol=1e-11)
        assert np.linalg.eigvalsh(cost[j]).min() >= -1.e-13


def test_score_switch_genes_unequal_variance_and_driver_genes_memory_bound():
    """Per-fate score_switch_genes controls unequal-variance FPR at nominal 5% and keeps n=6000 extra RSS < 100 MB."""
    from rheon.drivers import score_switch_genes

    rng = np.random.default_rng(202612)
    n, d = 400, 1000
    phi = np.linspace(0.0, 1.0, n)
    branch = rng.choice([-1.0, 1.0], size=n)
    q0 = 1.0 / (1.0 + np.exp(-3.0 * branch * phi))
    F = np.column_stack([q0, 1.0 - q0])
    # Adversarial heteroscedastic noise: variance concentrated sharply inside the decision zone q0*(1-q0)!
    sd = 0.1 + 10.0 * (q0 * (1.0 - q0)) ** 2
    expr_null = rng.normal(0.0, 1.0, (n, d)) * sd[:, None]
    _, pv_null, _ = score_switch_genes(expr_null, np.arange(n, dtype=np.int64), phi, F, return_stats=True)
    fpr = float(np.mean(pv_null[:, 0] <= 0.05))
    assert fpr <= 0.075, f"Heteroscedastic FPR inflated: {fpr:.4f}"

    # Verify real branch-switch power stays high under unequal noise
    expr_sig = expr_null[:, :100].copy()
    expr_sig += (3.5 * branch * phi * (q0 * (1.0 - q0)))[:, None]
    _, pv_sig, _ = score_switch_genes(expr_sig, np.arange(n, dtype=np.int64), phi, F, return_stats=True)
    power = float(np.mean(pv_sig[:, 0] <= 0.05))
    assert power >= 0.85, f"Heteroscedastic power too low: {power:.4f}"

    # Automated memory-bound regression test: n=6,000 x 200 genes extra RSS must stay < 100 MB
    if os.path.exists("/proc/self/status"):
        import gc
        def _rss():
            for ln in open("/proc/self/status"):
                if ln.startswith("VmRSS:"):
                    return float(ln.split()[1]) / 1024.0
            return 0.0
        n6 = 6000
        phi6 = np.linspace(0.0, 1.0, n6)
        br6 = rng.choice([-1.0, 1.0], size=n6)
        q6 = 1.0 / (1.0 + np.exp(-3.0 * br6 * phi6))
        F6 = np.column_stack([q6, 1.0 - q6])
        E6 = rng.normal(0.0, 1.0, (n6, 200))
        gc.collect()
        r0 = _rss()
        score_switch_genes(E6, np.arange(n6, dtype=np.int64), phi6, F6, return_stats=True)
        r1 = _rss()
        assert (r1 - r0) < 100.0, f"driver_genes() n=6000 extra RSS {r1 - r0:.1f} MB exceeded 100 MB bound!"
