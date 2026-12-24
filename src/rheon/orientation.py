"""Optional directional evidence and a local continuity equation."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import expit, xlogy
from scipy.stats import kendalltau

from .geometry import EPS, Projection, blocks, dense
from .graph import Transfer


@dataclass(frozen=True)
class Evidence:
    sign: float
    pvalue: float

    def weight(self, opportunities):
        """Fraction of one false discovery budget left after multiplicity."""
        return max(0.0, 1.0 - opportunities * self.pvalue)


NEUTRAL = Evidence(0.0, 1.0)


def _untied_pairs(x):
    n = len(x)
    _, counts = np.unique(x, return_counts=True)
    return (n*n - counts @ counts) // 2


def ordinal_evidence(u, label):
    """Two-sided permutation bound for Kendall's tau-a, including ties.

    Pair disjoint observations uniformly. The mean concordance over all
    such matchings is tau-a. Given unordered labels in each pair, their
    orderings are independent fair coins under the permutation null;
    ties have contribution zero. Jensen bounds the mgf of m*tau-a by
    cosh(t)^m for m=floor(n/2). Optimizing the Chernoff parameter gives
    m times a Bernoulli KL divergence. No permutation draws are needed.
    """
    valid = np.isfinite(label)
    u, y = u[valid], label[valid]
    n = len(y)
    if n < 2 or np.ptp(u) == 0 or np.ptp(y) == 0:
        return NEUTRAL
    tau_b = kendalltau(u, y).statistic
    count = np.sqrt(float(_untied_pairs(u)) * _untied_pairs(y))
    tau_a = min(1.0, abs(tau_b) * count / (n * (n - 1) / 2))
    divergence = (xlogy(1 + tau_a, 1 + tau_a)
                  + xlogy(1 - tau_a, 1 - tau_a)) / 2
    return Evidence(float(np.sign(tau_b)), min(1.0, 2 * np.exp(-(n//2) * divergence)))


def tangent(graph: Transfer, u, scores):
    """Local sum of clock displacement times coordinate displacement."""
    p = graph.p
    drift = p @ u - u
    out = np.empty_like(scores)
    for sl in blocks(scores.shape[1], len(u)):
        x = scores[:, sl]
        out[:, sl] = (p @ (u[:, None] * x) - u[:, None] * (p @ x)
                      - drift[:, None] * x)
    return out, drift


def _haar_bound(singular, alignment, dimension):
    """Two-sided trace bound under one right-Haar rotation, given the SVD.

    Reveal the columns of a Haar orthogonal matrix in sequence. Conditional
    on earlier columns the next diagonal entry is a coordinate of a sphere
    in dimension nu = d - j, attenuated by a factor in [0, 1]. For its
    moment generating function M, q = (log M)' satisfies

        0 <= q' = 1 - q*q - (nu - 1) q / x.

    Thus q <= x / (a + hypot(a, x)) for a = (nu - 1) / 2 > 0. Integrating
    from 0 bounds log M; on the two-point sphere M = cosh exactly. Iterated
    conditional expectations give a product bound. Any positive Chernoff
    tilt is valid; bisection below minimizes it up to arithmetic error.
    """
    total = singular.sum()
    if not total or not alignment or dimension < 2:
        return 1.0
    s = singular / total
    z = abs(alignment) / total
    if z >= 1.0:
        return 0.0
    a = 0.5 * (dimension - 1 - np.arange(len(s)))
    continuous = a > 0
    u, v = s[continuous], a[continuous]
    atom = s[~continuous]
    gap = max(0.0, 1.0 - z)

    def slope(t):
        x = t * u
        b = np.hypot(v, x)
        tail = v * (1 + v / (b + x)) / (v + b)
        return gap - u @ tail - atom @ (2 * expit(-2 * t * atom))

    left = 0.0
    right = z / np.sum(s * s / (2 * a + 1))
    while slope(right) < 0:
        right *= 2
    while right - left > np.sqrt(EPS) * right:
        middle = (left + right) / 2
        if slope(middle) < 0:
            left = middle
        else:
            right = middle
    x = right * u
    b = np.hypot(v, x)
    cost = v * (2 * x / (v + b + x) + np.log1p((x / (v + b)) * (x / (2 * v))))
    discrete = np.logaddexp(0.0, -2 * right * atom) - np.log(2.0)
    logp = np.log(2.0) + gap * right - cost.sum() + discrete.sum()
    return float(np.exp(min(0.0, logp)))


def velocity_evidence(velocity, field, projection: Projection):
    """Test the joint signed Frobenius alignment of tangent and velocity.

    The null allows arbitrary correlations between cells, including any
    fixed smoothing operator. It assumes right-orthogonal invariance of
    the measured velocity noise conditional on the fitted expression.
    No individual tangent vector or singular basis is selected.
    """
    n, d = velocity.shape
    if d < 2 or not field.shape[1]:
        return NEUTRAL
    cross = np.empty((field.shape[1], d))
    for sl in blocks(d, n):
        cross[:, sl] = field.T @ dense(velocity[:, sl])[projection.order]
    alignment = float(np.einsum("ij,ji->", cross, projection.axes))
    triangular = np.linalg.qr(projection.axes, mode="r")
    singular = np.linalg.svd(triangular @ cross, compute_uv=False)
    bound = _haar_bound(singular, alignment, d)
    return Evidence(float(np.sign(alignment)), bound)


def orientation(graph, clock, projection, labels, potency, velocity):
    """Combine signed evidence without giving any prior a hidden scale."""
    tests = {}
    if labels is not None:
        tests["time"] = ordinal_evidence(clock, labels)
    if potency is not None:
        tests["potency"] = ordinal_evidence(clock, -potency)
    if velocity is not None:
        field, _ = tangent(graph, clock, projection.scores)
        tests["velocity"] = velocity_evidence(velocity, field, projection)
    # Allow one opportunity per possible anchor, split among evidence types.
    opportunities = len(clock) * len(tests)
    weight = {name: test.weight(opportunities) for name, test in tests.items()}
    signed = sum(weight[key] * test.sign for key, test in tests.items())
    return float(np.sign(signed)), tests, weight


def flow(graph: Transfer, u, beta, projection: Projection):
    """Displacement per jump and source required to sustain the current.

    J_ij = pi_i P_ij beta (u_j-u_i) is antisymmetric. The source per unit
    stationary mass is its divergence. Each endpoint receives half the
    displacement on the corresponding undirected edge. These are geometric
    drift and source fields, not measured RNA velocity or proliferation.
    """
    transport, drift = tangent(graph, u, projection.scores)
    transport *= beta * float(projection.scale) / 2
    velocity = np.empty((len(u), len(projection.center)))
    for sl in blocks(len(u), velocity.shape[1]):
        velocity[projection.order[sl]] = transport[sl] @ projection.axes.T
    growth = projection.inverse_rows(beta * drift)
    return velocity, growth
