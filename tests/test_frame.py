"""The subspace, not a solver's internal gauge, determines basin pivots."""
from dataclasses import replace

import numpy as np
import pytest

from rheon.fate import basins
from rheon.kinetic import Harmonics


def _orbit(n, pairs):
    # Exact eigenfunctions of the nearest-neighbor walk on a circle.
    theta = 2 * np.pi * np.arange(n) / n
    k = np.arange(1, pairs + 1)
    phase = np.outer(theta, k)
    fields = np.stack((np.cos(phase), np.sin(phase)), axis=2)
    u = np.c_[np.ones(n), np.sqrt(2.) * fields.reshape(n, -1)] / np.sqrt(n)
    v = np.r_[1., np.repeat(np.cos(k * theta[1]), 2)]
    gap = v[-1] - np.cos((pairs + 1) * theta[1])
    t = n / len(v)
    h = Harmonics(v, u, np.ones(n), t, 0., n, len(v), gap, np.zeros(len(v)))
    clock = np.minimum(np.arange(n), n - np.arange(n)).astype(float) / n
    return h, clock


@pytest.mark.parametrize('n, pairs', [(79, 2), (257, 7), (411, 5)])
def test_pivots_do_not_use_internal_frequency_uncertainty(n, pairs):
    modes, u = _orbit(n, pairs)
    # Reflection-equivalent rows are the same observable in either case.
    low = replace(modes, relative_error=np.full(modes.rank, n * np.finfo(float).eps))
    # Bracket two adjacent, but distinct, quotient leverage scores.
    reps = (modes.vectors[1:n//2+1] + modes.vectors[:n//2:-1]) / np.sqrt(2.)
    leverage = np.sort(np.linalg.norm(reps, axis=1))
    error = leverage[-1] - leverage[-3]
    high = replace(modes, relative_error=np.full(modes.rank, error))
    np.testing.assert_array_equal(low.observable(u)[1], high.observable(u)[1])
    a, p = basins(low, u)
    b, q = basins(high, u)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(p, q)
