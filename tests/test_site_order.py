"""The site and visit measures use the same order, but not the same ties."""

import numpy as np

from rheon import support
from rheon.geometry import EPS, midrank, project


def test_one_sort_per_coordinate(monkeypatch):
    rng = np.random.default_rng(47193)
    x = rng.normal(size=(379, 9)) * np.arange(1, 10)
    p = project(x)
    assert np.count_nonzero(p.reliability) >= 2 and p.concentration > 0
    monkeypatch.setattr(support, "_chart", lambda *a, **kw: p)
    original = np.argsort
    seen = []

    def recording(values, *args, **kw):
        if np.shares_memory(values, p.scores):
            seen.append(np.asarray(values).ctypes.data)
        return original(values, *args, **kw)

    monkeypatch.setattr(np, "argsort", recording)
    assert support._evidence_observations(p) is not None
    assert len(seen) == len(set(seen)) and seen, "a coordinate was ordered more than once"


def test_two_measures_on_tied_sites():
    rng = np.random.default_rng(6028)
    n = 248
    x = rng.normal(size=(n, 8))
    x[1:9, 2] = x[0, 2]
    x[:5, 4] = np.arange(5) * 3.0 * n * EPS
    x[:n // 2, 6] = 1.0
    x[n // 2:, 6] = -1.0
    x[:, -1] = 0.0
    v = np.arange(1.0, 9.0)
    energy = x[:, 0] + x[:, 4]
    counts = rng.integers(1, 13, n)
    eps = EPS * n

    def direction(y, error=None):
        z = midrank(y, error)
        z -= z.mean()
        return z / np.linalg.norm(z) if z.any() else z

    target = direction(energy, eps)
    expected = np.array([target @ direction(col) for col in x.T])
    longest = np.linalg.norm(x, axis=1).max()
    radii = np.sqrt(n) * EPS * longest * (1 + longest / np.sqrt(v))
    prev = None
    for visits in (None, np.full(n, 3), counts, counts.astype(float)):
        widths, correlations = support._site_profiles(x, v, 12, visits, energy, eps)
        np.testing.assert_allclose(correlations, expected, rtol=eps, atol=eps)
        assert widths[-1] == widths[-2] == 0.0
        mass = np.ones(n) if visits is None else visits
        direct = [_spacing_reference(c, mass, 12, r) for c, r in zip(x.T, radii)]
        np.testing.assert_allclose(widths, direct, rtol=eps, atol=eps)
        if prev is not None and visits is not counts:
            np.testing.assert_array_equal(widths, prev)
        prev = widths


def _spacing_reference(column, visits, k, r):
    """Use direct probability comparisons, not ordered searches."""
    from scipy.special import ndtri

    n = len(column)
    order = np.argsort(column, kind="stable")
    x = column[order].copy()
    mass = visits[order].astype(np.longdouble)
    total = mass.sum()
    for group in np.split(np.arange(n), np.flatnonzero(np.diff(x) > 2 * r) + 1):
        mass[group] = mass[group].mean()
    end = np.cumsum(mass) / total
    p = end - mass / (2 * total)
    probability = np.asarray(mass / total, float)
    step = np.longdouble(k) / n
    lo, hi = np.maximum(p[0], p - step), np.minimum(p[-1], p + step)

    def q(z):
        eps = n * np.finfo(np.longdouble).eps
        left = np.count_nonzero(end < z - eps)
        right = min(n - 1, np.count_nonzero(end <= z + eps))
        return (x[left] + x[right]) / 2

    def sd(y):
        return np.sqrt(probability @ (y - probability @ y)**2)

    span = np.array([q(b) - q(a) for a, b in zip(lo, hi)])
    if np.any(span <= 2 * r):
        return 0.0
    normal = ndtri(hi.astype(float)) - ndtri(lo.astype(float))
    return np.exp(min(0.0, probability @ np.log(span * sd(ndtri(p.astype(float))) / (normal * sd(x)))))


def test_close_values_do_not_chain():
    """Ranks and widths compare values themselves, so that none of them collapses when many cells lie close together."""
    x = np.arange(12.0)
    np.testing.assert_array_equal(midrank(x, 0.6), x + 1 + np.r_[0.5, np.zeros(10), -0.5])
    np.testing.assert_array_equal(midrank(np.array([3.0, 1.0, 3.0, 2.0, 3.0]), 0.0), [4, 1, 4, 2, 4])
    rng = np.random.default_rng(91)
    n = 20_000
    v = np.array([1.0, 1e-8, 1e-8])
    widths, _ = support._site_profiles(rng.normal(size=(n, 3)) * np.sqrt(v), v, 142, None, rng.normal(size=n), 0.0)
    assert np.all(widths > 0.95), widths
