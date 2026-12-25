"""Checks on the evidence-only omission of zero-weight mixtures."""

import numpy as np
import pytest

from rheon import conditional, support
from rheon.geometry import project


def test_zero_weight_does_not_need_memberships(monkeypatch):
    rng = np.random.default_rng(3271)
    x = rng.normal(size=(2048, 4))
    x[:, 2:] /= 100
    projection = project(x)
    full = conditional.condition(projection)
    assert full is not None and full.weight == 0
    assert full.membership.shape[0] == len(x)

    def unnecessary(*args, **kwargs):
        raise AssertionError("iterated the zero-weight mixture")

    monkeypatch.setattr(conditional, "_fit", unnecessary)
    comparison = support._Comparison(projection, "cpu")
    assert not comparison.done and comparison.centers is None


def test_positive_weight_is_unchanged():
    from rheon._order_bounds import for_order

    rng = np.random.default_rng(202604)
    modes = rng.normal(size=(5, 20))
    modes /= np.linalg.norm(modes, axis=1, keepdims=True)
    x = np.vstack([rng.normal(size=(n, 20)) * .8 + 2.8 * c
                   for n, c in zip([100, 80, 60, 50, 40], modes)])
    projection = project(x)
    full = conditional.condition(projection)
    used = for_order(projection, device="cpu")
    assert 0 < full.weight < 1 and used.weight == full.weight
    np.testing.assert_array_equal(used.membership, full.membership)


def test_all_assignments_of_a_small_block():
    from itertools import product
    from rheon._order_bounds import _block_cost

    rng = np.random.default_rng(51)
    x = rng.standard_normal((7, 4))
    x[1] = x[0]
    for k in (2, 3, 6):
        lower = _block_cost(x, k)
        assert lower >= 0
        memberships = [rng.dirichlet(np.arange(1, k + 1), size=len(x))]
        if k <= 3:
            memberships.extend(np.eye(k)[list(z)] for z in product(range(k), repeat=len(x)))
        for p in memberships:
            p = p[:, p.sum(0) > 0]
            means = (p.T @ x) / p.sum(0)[:, None]
            cost = np.sum(p * np.sum((x[:, None, :] - means)**2, axis=2))
            assert lower <= cost + 1e-12


@pytest.mark.parametrize("width", [2, 3, 17, 50])
def test_density_envelope(width):
    from rheon._order_bounds import _density_ceiling

    lo, hi = 5000, 5100
    for gap in np.geomspace(.01, 10, 8):
        upper = _density_ceiling(gap, width, lo, hi)
        assert np.isfinite(upper)
        for length in np.linspace(lo, hi, 7):
            for actual in (gap, 2 * gap, 100 * gap):
                assert conditional._log_density(actual, width, length) <= upper


def test_shape_bound_with_fractional_and_empty_centers():
    from rheon._order_bounds import _ceiling

    rng = np.random.default_rng(263)
    for n, d, k in [(1024, 2, 2), (517, 8, 3), (1135, 11, 7)]:
        x = rng.standard_normal((n, d))
        x[:, -1] *= 1e-4
        x -= x.mean(axis=0)
        for features in (d, 3 * n):
            upper = _ceiling(x, k, features)
            assert np.isfinite(upper)
            for labels in (np.arange(n) % k, np.arange(n) % (k - 1)):
                hard = np.eye(k)[labels]
                hard = hard[:, hard.sum(0) > 0]
                soft = rng.dirichlet(np.arange(1, k + 1), size=n)
                for p in (hard, soft):
                    weight = conditional._weight(x, p, features)
                    assert not weight or np.log(weight) <= upper
