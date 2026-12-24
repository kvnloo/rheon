"""Frozen local interpolation and symmetric conformal density ranking."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist

from .geometry import EPS, Projection, blocks, dense, observations, squared_norm
from .graph import nearest, tract_size


def _fractional_shell(dist, k, tolerance):
    """Indices, unit-mass weights and boundary of a k-point empirical ball."""
    high = np.partition(dist, k - 1)[k - 1]
    core = dist < high - tolerance
    shell = np.abs(dist - high) <= tolerance
    idx = np.flatnonzero(core | shell)
    fraction = (k - int(core.sum())) / int(shell.sum())
    weights = np.where(core[idx], 1.0, fraction) / k
    return idx, weights, high


def _relative_spread(variance, radius2):
    # Radius zero means a whole tract of coincident observations. Such a
    # query is no less supported than any positive-radius query.
    variance = np.asarray(variance)
    spread = np.divide(variance, radius2, out=np.ones_like(variance), where=radius2 > 0)
    return np.clip(spread, 0.0, 1.0)


@dataclass
class Calibration:
    x: np.ndarray
    k: int
    previous: np.ndarray
    radius: np.ndarray
    shift: np.ndarray
    variance: np.ndarray
    shell_mean: np.ndarray
    equal: np.ndarray
    score: np.ndarray
    sorted_score: np.ndarray
    error: float

    @classmethod
    def fit(cls, x, *, device="cpu"):
        """Precompute the leave-one-out tracts *before* query insertion."""
        n, d = x.shape
        k = tract_size(n + 1)
        if k >= n or k < 2:
            raise ValueError("Full conformal calibration needs four reference rows")
        error = 8 * EPS * (d + 2) * np.max(squared_norm(x))
        count = min(k + 1, n - 1)
        indices, distance = nearest(x, count, device=device)
        high = distance[:, k - 1].copy()
        previous = distance[:, k - 2].copy()
        shift = np.empty_like(x)
        means = np.empty_like(x)
        equal = np.empty(n)
        variance = np.empty(n)
        for sl in blocks(n, k * d):
            ix = indices[sl, :k]
            rows = x[ix]
            centers = rows.mean(axis=1)
            shift[sl] = x[sl] - centers
            differences = rows - centers[:, None, :]
            variance[sl] = np.einsum("ijk,ijk->i", differences, differences) / k
            # Exactly one boundary point is the usual case.
            means[sl] = rows[:, -1]
            equal[sl] = 0.5
        ties = high - previous <= error
        if count > k:
            ties |= distance[:, k] - high <= error
        for row in np.flatnonzero(ties):
            dist = squared_norm(x - x[row])
            dist[row] = np.inf
            ix, prob, cut = _fractional_shell(dist, k, error)
            border = np.abs(dist[ix] - cut) <= error
            means[row] = x[ix[border]].mean(axis=0)
            equal[row] = k * prob[border].sum() / (border.sum() + 1)
            center = prob @ x[ix]
            shift[row] = x[row] - center
            variance[row] = prob @ squared_norm(x[ix] - center)
        score = _relative_spread(variance, high)
        return cls(x, k, previous, high, shift, variance, means, equal,
                   score, np.sort(score), error)

    def insert(self, q, residual2, dist):
        """Return the affected scores after insertion (one independent query).

        A strict insertion displaces one unit of the outer shell, averaged
        uniformly. Equality transfers the fraction m/(b+1) to the query,
        where m units of the original b-member shell belonged to the tract.
        The variance update is the change in the radius second moment minus
        the change in the squared distance of the centroid from its site.
        """
        near, prob, high = _fractional_shell(dist, self.k, self.error)
        # Subtract a common representative first. Exactly coincident
        # neighbors then have exactly zero variance even for a tied shell.
        offset = self.x[near] - self.x[near[0]]
        center = prob @ offset
        spread = prob @ squared_norm(offset - center)
        # Comparisons of ordinary distances lose O(gamma) in *squared*
        # radius. An exactly coincident point can only move O(gamma) in
        # *length* under the round trip through orthogonal coordinates.
        if high <= self.error * EPS * (self.x.shape[1] + 2):
            high = 0.0
        value = float(_relative_spread(spread, high))
        ix = np.flatnonzero(dist <= self.radius + self.error)
        border = self.radius[ix]
        z = dist[ix]
        amount = np.where(z < border - self.error, 1.0, self.equal[ix]) / self.k
        delta = (self.shell_mean[ix] - q) * amount[:, None]
        displacement = np.einsum("ij,ij->i", self.shift[ix], delta)
        change = (amount * (z - border) - 2 * displacement
                  - squared_norm(delta) - amount**2 * residual2)
        variance = self.variance[ix] + change
        updated = _relative_spread(variance, np.clip(z, self.previous[ix], border))
        return value, ix, updated

    def pvalues(self, queries, residual2):
        """Full conformal upper-tail p-values with conservative ties."""
        n = len(self.x)
        p = np.empty(len(queries))
        # Only comparison of dimensionless, bounded scores uses this error.
        tol = 8 * EPS * (self.x.shape[1] + self.k + 2)
        for sl in blocks(len(queries), n):
            cost = cdist(queries[sl], self.x, "sqeuclidean")
            cost += residual2[sl, None]
            for offset, dist in enumerate(cost):
                i = sl.start + offset
                value, ix, changed = self.insert(queries[i], residual2[i], dist)
                bound = value + tol
                count = self.sorted_score.searchsorted(bound, side="right")
                count += np.count_nonzero(changed <= bound)
                count -= np.count_nonzero(self.score[ix] <= bound)
                p[i] = (count + 1.0) / (n + 1.0)
        return p


def projected_queries(projection: Projection, x):
    """Separate new coordinates from distance outside the fitted span."""
    x = observations(x)
    n, d = x.shape
    if d != len(projection.center):
        raise ValueError("Expected the fitted number of features")
    if d == 0:
        return np.empty((n, 0), dtype=np.float64), np.zeros(n, dtype=np.float64)
    scores = np.empty((n, len(projection.values)))
    residual = np.empty(n)
    for sl in blocks(n, d):
        if not len(projection.values):
            residual[sl] = np.any(dense(x[sl]) != projection.center, axis=1)
            continue
        raw = projection.standardize(x[sl])
        scores[sl] = raw @ projection.axes
        if len(projection.values) == d:
            residual[sl] = 0.0
        else:
            fitted = scores[sl] @ projection.axes.T
            length = (d + len(projection.values)) * EPS
            gamma = length / (1 - length)
            distance = squared_norm(raw - fitted)
            residual[sl] = np.where(distance <= gamma**2 * squared_norm(raw),
                                    0.0, distance)
    return scores, residual


def interpolation(metric, queries):
    """Yield local Shepard weights, singular at a fitted observation."""
    n, d = metric.shape
    radius2 = np.max(squared_norm(metric))
    k = tract_size(n)
    gamma = EPS * max(n, d)
    for sl in blocks(len(queries), n):
        cost = cdist(queries[sl], metric, "sqeuclidean")
        for offset, dist in enumerate(cost):
            # Inversion of the training feature map has O(gamma) relative
            # error in lengths, hence O(gamma^2) in coincident distances.
            exact = np.flatnonzero(dist <= 4 * gamma**2 * radius2)
            if len(exact):
                # Reports at a duplicate location have already been pooled.
                # Preserve that value exactly, without a second averaging or
                # angular round trip. Distinct close hits still share mass.
                if np.all(metric[exact] == metric[exact[0]]):
                    exact = exact[:1]
                yield sl.start + offset, exact, np.full(len(exact), 1 / len(exact))
                continue
            error = 8 * EPS * (d + 2) * radius2
            ix, w, _ = _fractional_shell(dist, k, error)
            w /= dist[ix]
            yield sl.start + offset, ix, w / w.sum()
