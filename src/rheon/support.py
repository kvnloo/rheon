"""Certification that a trajectory is common to orthogonal views.

Each view defines a heat operator on the shared observation index. Their
inner product measures the square of the motion shared across both
coordinate blocks, after subtracting any single common exposure signal.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from functools import cached_property

import numpy as np
from scipy.special import betainc, ndtri

from .device import cores
from .gaps import averaged, groups, together
from .geometry import EPS, Projection, blocks, midrank, project, squared_norm
from .graph import lifetime, neighborhood, normalized, reversible, tract_size
from .spectral import spectrum


@dataclass(frozen=True)
class Support:
    """Evidence for an order in bits: the largest of any cell, and in `evidence` that of every cell. A cell with less than one bit is static.

    `modes`, `reliability` and the shares below it describe the comparison of the largest group looked at; `groups` counts the groups that are more likely
    apart than not.
    """

    bits: float
    lower: float
    upper: float
    modes: int
    reliability: float
    exposure_reliability: float
    nuisance_share: float = 0.0
    effective_rank: float = 0.0
    groups: int = 1
    evidence: np.ndarray | None = field(default=None, repr=False, compare=False)

    @property
    def active(self) -> bool:
        return bool(self.lower >= 1.0)


@dataclass
class Instruments:
    left: np.ndarray
    right: np.ndarray
    inverse: np.ndarray
    baseline: float
    unmatched_power: float
    reliability: float
    ambiguity: float
    energy_error: float = 0.0

    def contraction(self, a, b):
        """Symmetric overlap with the instrumented exposure projection."""
        def apply(h, x):
            y = h.weights[:, None] * (h.columns.T @ x)
            return h.columns @ y - h.iso * x / (len(x) - 1)

        def inner(x, y):
            return np.einsum("ij,ij->j", x, y)

        shares = np.empty_like(self.inverse)
        for sl in blocks(len(shares), len(self.left)):
            u, v = self.left[:, sl], self.right[:, sl]
            shares[sl] = (inner(apply(a, u), apply(b, v))
                          + inner(apply(b, u), apply(a, v))) / 2
        return float(self.inverse @ shares)

    def mixture(self, fraction, leading):
        """Upper exposure share under radial ambiguity and unmatched power."""
        identifiable = (1.0 - fraction) * (1.0 - self.ambiguity * leading)
        return 1.0 - identifiable / (1.0 + self.unmatched_power)


def _shell_center(scores, values):
    energy = squared_norm(scores)
    energy -= energy.mean()
    return (energy @ scores) / (2 * len(scores) * values)


def _shell_uncertainty(scores, values, noise, *, center=None):
    """Variance deficit of the observed radial innovation after recentering.

    A translated sphere satisfies ||x||^2 = a + b^T x. Project out the signed
    linear shift without changing the coordinate basis. Compare the residual
    squared-radius variance to the Gaussian floor 2 sum(v_j^2) of noise-limited
    directions. The squared deficit is a continuous diagnostic of a near-shell
    ambiguity, not a p-value.
    """
    n, d = scores.shape
    variance = np.minimum(values, noise)
    floor = 2.0 * float(variance @ variance)
    if n <= d or not floor:
        return 0.0
    energy = squared_norm(scores)
    energy -= energy.mean()
    if center is None:
        center = _shell_center(scores, values)
    energy -= scores @ (2 * center)
    observed = (energy @ energy) / (n - d)
    return float(max(0.0, 1.0 - observed / floor)**2)


def _contrasts(energy, dimension, uncertainty):
    """Cosine modes of the empirical quantile, quotienting tied ranks."""
    n = len(energy)
    if not np.ptp(energy):
        return np.empty((n, 0))
    phase = (midrank(energy, uncertainty) - 0.5) * (np.pi / n)
    x = np.cos(np.outer(phase, np.arange(1, dimension + 1)))
    x -= x.mean(axis=0)
    u, s, _ = np.linalg.svd(x, full_matrices=False)
    return u[:, s > n * EPS * s[0]]


def _instruments(scores, values, noise, signal, k):
    """Paired energy instruments from the two coordinate parities.

    Under isotropic Gaussian noise, coordinates beyond the leading pair have
    expected weighted squared-energy variance 2 sum a_j^2 where a_j = min(1,
    noise/v_j)^2. Subtract this expectation from the observed variance.
    The remaining share of variance estimates exposure reliability.
    """
    n = len(scores)
    base = np.maximum(values, noise)
    weights = np.minimum(1.0, noise / values)**2 / base
    weights[:2] = 0.0
    a = weights * values
    power = scores**2 * weights
    energy = [power[:, j::2].sum(axis=1) for j in (0, 1)]
    total = sum(energy)
    spread = float(total.var())
    r = max(0.0, 1.0 - 2.0 * (a @ a) / spread) if spread else 0.0
    # One independent contrast per diffusive width sqrt(t) in tract units.
    dimension = int(np.ceil(k / np.sqrt(lifetime(n))))
    # Propagate a one-reduction error through the standardized quadratic
    # energy before assigning ranks.
    unit = max(scores.shape) * EPS
    gamma = unit / (1 - unit)
    radius = gamma * np.sqrt(squared_norm(scores).max())
    relative = 1.0 / base
    if noise:
        relative += 2 * (values >= noise) * (relative + 1.0 / noise)
    relative *= gamma * values.max()
    error = (gamma * total.max() + (power @ relative).max()
             + 2 * radius * np.sqrt((power @ weights).max())
             + radius**2 * weights.max())
    u, v = (_contrasts(z, dimension, error) for z in energy)
    left, s, right = np.linalg.svd(v.T @ u, full_matrices=False)
    # Permuting orthonormal centered contrasts gives variance 1/(n-1)
    # per entry, hence dimension/(n-1) per column of the cross product.
    floor = np.sqrt(dimension / (n - 1))
    inverse = np.where(s > floor, s / (s * s + floor * floor), 0.0)
    baseline = float((s * inverse).sum() / (n - 1))
    # Matched variance across parities is the geometric mean; the surplus
    # beyond it cannot be shared. That imbalance is linear in standard
    # covariance; in a squared operator overlap it enters quadratically.
    a_p, b_p = (np.sqrt(signal[j::2].sum()) for j in (0, 1))
    unmatched = float((r * (a_p - b_p)**2 / (2 * a_p * b_p))**2)
    center = _shell_center(scores, values)
    ambiguity = _shell_uncertainty(scores, values, noise, center=center)
    variance = np.minimum(values, noise)
    reference = values.sum() * variance.sum()
    if reference:
        ambiguity /= 1.0 + (variance @ (center * center)) / reference
    instruments = Instruments(u @ right.T, v @ left, inverse, baseline,
                              unmatched, r, ambiguity, error)
    return instruments, total


@dataclass
class _View:
    operator: object
    stationary: np.ndarray
    second_moment: float
    device: str = "cpu"

    @cached_property
    def spectrum(self):
        return spectrum(self.operator, self.stationary, device=self.device)


def _view(x, k, device, mapped_error=0.0):
    local = neighborhood(x, k, device=device, mapped_error=mapped_error)
    local.index = local.squared = None
    h, degree = normalized(reversible(local), inplace=True)
    del local
    v = np.sqrt(degree / degree.sum())
    return _View(h, v, float(np.dot(h.data, h.data)) - 1, device)


def _eigen(view, count):
    return view.spectrum(count)


@dataclass
class _Heat:
    columns: np.ndarray
    weights: np.ndarray
    trace: float
    norm: float
    iso: float
    centered: float
    error: float
    trace_error: float


def _errors(view, eig, time, base):
    """Bound omitted exp(t L) - I in Frobenius norm and trace."""
    n = len(view.stationary)
    if len(eig) == n:
        return 0.0, 0.0
    c = max(0.0, float(eig[-1]))
    moment = max(0.0, view.second_moment - eig @ eig)
    if c:
        ratio = np.exp(time * (c - eig[0]))
        first = ratio * (-np.expm1(-time * c)) / c
        second = ((first - base * time) / c if time * c > np.sqrt(EPS)
                  else 0.5 * time**2 * ratio)
    else:
        first = base * time
        second = 0.5 * first * time
    error = first * np.sqrt(moment)
    trace_error = base * time * np.sqrt((n - len(eig)) * moment) + second * moment
    return error, min(trace_error, np.sqrt(n) * error)


def _heat(view, time, count):
    """Mean-centered heat, stored as a scalar identity plus a low rank term."""
    e, u = _eigen(view, count)
    base = np.exp(-time * e[0])
    weights = np.r_[np.exp(time * (e - e[0])) - base, -base]
    z = np.column_stack((u, view.stationary))
    dim = len(z) - 1
    z -= z.mean(axis=0)
    gram = z.T @ z
    iso = float(weights @ gram.diagonal())
    trace = iso + base * dim
    square = float(weights @ (gram**2) @ weights)
    norm2 = square + 2 * base * iso + base**2 * dim
    centered2 = square - iso**2 / dim
    error, trace_error = _errors(view, e, time, base)
    return _Heat(z, weights, trace, np.sqrt(max(0.0, norm2)), iso,
                 np.sqrt(max(0.0, centered2)), error, trace_error)


def _bits(cosine, rank, reliability):
    fraction = reliability * max(0.0, cosine)
    if fraction >= 1.0:
        return np.inf
    return float(-0.5 * rank * np.log1p(-fraction) / np.log(2))


def _dominance(share, size):
    """Jeffreys effective-count probability that exposure is a minority."""
    return float(betainc(0.5 + size * share, 0.5 + size * (1 - share), 0.5))


def _leading_fraction(a, b, overlap):
    """Relative power removable by any single shared radial constraint."""
    u = np.sqrt(np.maximum(0.0, a.weights))
    v = np.sqrt(np.maximum(0.0, b.weights))
    product = u[:, None] * overlap * v[None, :]
    total = squared_norm(product).sum()
    top = np.linalg.svd(product, compute_uv=False)[0]**2
    top = min(top, total)
    change = a.error * b.norm + b.error * a.norm + a.error * b.error
    value = top / total if total else 0.0
    if change == 0.0:
        return value, value, value
    return value, top / (total + change), (top + change) / (total + change)


def _compare(a, b, instrument, width, modes):
    dim = len(a.columns) - 1
    overlap = a.columns.T @ b.columns
    leading, lower_mode, upper_mode = _leading_fraction(a, b, overlap)
    dot = a.weights @ (overlap**2) @ b.weights - a.iso * b.iso / dim
    scale = a.centered * b.centered
    cosine = float(np.clip(dot / scale, -1, 1)) if scale else 0.0
    rank = (a.trace * b.trace / (a.norm * b.norm)) if a.norm * b.norm else 0.0
    share = 0.0
    radius = 0.0
    if len(instrument.inverse):
        explained = instrument.contraction(a, b)
        bias = instrument.baseline
        if dot > 0:
            share = float(np.clip((explained / dot - bias) / (1 - bias), 0, 1))
        change = a.error * b.centered + b.error * a.centered + a.error * b.error
        if dot > change:
            radius = ((instrument.inverse.max() + abs(explained / dot))
                      * change / ((1 - bias) * (dot - change)))
        else:
            radius = 1.0
    fraction = instrument.mixture(share, leading)
    confidence = _dominance(fraction, rank)
    estimate = _bits(cosine, rank, width * confidence)
    if a.error == 0 and b.error == 0:
        lo = hi = estimate
    else:
        angle, delta = np.arccos(cosine), 0.0
        lower = upper = 1.0
        for heat in (a, b):
            if heat.error >= heat.centered:
                delta = np.pi
            else:
                delta += np.arcsin(heat.error / heat.centered)
            lower *= max(0.0, heat.trace - heat.trace_error) / (heat.norm + heat.error)
            upper *= ((heat.trace + heat.trace_error) / (heat.norm - heat.error)
                      if heat.norm > heat.error else np.inf)
        upper = min(dim, upper)
        small = instrument.mixture(max(0.0, share - radius), lower_mode)
        large = instrument.mixture(min(1.0, share + radius), upper_mode)
        p_min = min(_dominance(large, size) for size in (lower, upper))
        p_max = max(_dominance(small, size) for size in (lower, upper))
        lo = _bits(np.cos(min(np.pi, angle + delta)), lower, width * p_min)
        hi = _bits(np.cos(max(0.0, angle - delta)), upper, width * p_max)
    return Support(estimate, lo, hi, modes, width * confidence,
                   instrument.reliability, fraction, rank)


def _weighted_spacing(x, visits, k, uncertainty=None):
    """Spacing at each site's mid-probability in the observation measure."""
    n = len(x)
    order = np.argsort(x, kind="stable")
    x = x[order]
    mass = np.asarray(visits[order], dtype=np.longdouble)
    total = mass.sum()
    gamma = EPS * n / (1 - EPS * n)
    if uncertainty is None:
        uncertainty = gamma * np.max(abs(x))
    change = np.diff(x) > 2 * uncertainty
    if not np.all(change):
        groups = np.r_[0, np.flatnonzero(change) + 1]
        size = np.diff(np.r_[groups, n])
        mass = np.repeat(np.add.reduceat(mass, groups) / size, size)
        x = np.repeat(np.add.reduceat(x, groups) / size, size)
    end = np.cumsum(mass) / total
    p = end - mass / (2 * total)
    probability = np.asarray(mass / total, dtype=float)
    lo = np.maximum(p[0], p - np.longdouble(k) / n)
    hi = np.minimum(p[-1], p + np.longdouble(k) / n)

    def quantile(w):
        eps = n * np.finfo(end.dtype).eps
        left = np.searchsorted(end, w - eps)
        right = np.minimum(n - 1, np.searchsorted(end, w + eps, side="right"))
        return (x[left] + x[right]) / 2

    def spread(y):
        mean_y = float(np.sum(probability * y))
        return np.sqrt(float(np.sum(probability * (y - mean_y) ** 2)))

    sigma = spread(x)
    if not sigma:
        return 0.0
    sigma0 = spread(ndtri(np.asarray(p, float)))
    reference = ndtri(np.asarray(hi, float)) - ndtri(np.asarray(lo, float))
    width = (quantile(hi) - quantile(lo)) * sigma0 / (reference * sigma)
    with np.errstate(divide="ignore"):
        entropy = float(np.sum(probability * np.log(width)))
    return np.exp(min(0.0, entropy))


def _width(scores, values, k, visits=None):
    """Rms supported marginal width relative to a Gaussian at matched variance."""
    if visits is None:
        visits = np.ones(len(scores), dtype=np.int64)
    gamma = max(scores.shape) * EPS
    error = gamma / (1 - gamma) * np.sqrt(squared_norm(scores).max())
    radius = error * (1 + np.sqrt(len(scores))) * np.sqrt(values.max() / values)
    with ThreadPoolExecutor(cores()) as pool:
        return np.array(list(pool.map(lambda x, r: _weighted_spacing(x, visits, k, r), scores.T, radius)))


def _response(scores, power, energy, r, uncertainty=None):
    """Rank-one response to exposure measured through noisy energy."""
    def direction(x, error=None):
        z = midrank(x, error)
        z -= z.mean()
        length = np.linalg.norm(z)
        return z / length if length else z

    z = direction(energy, uncertainty)
    response = np.array([z @ direction(x) for x in scores.T])
    bias = 1.0 / (len(z) - 1)
    fraction = (power @ (response**2 - bias)) / power.max()
    return float(np.clip(fraction * r / (r * r + 2 * bias), 0, 1))


def _posterior_view(projection, cols, exposure, coverage):
    """Shrink row energy toward its expectation with uncertainty in scale."""
    w = projection.reliability[cols]
    z = projection.scores[:, cols] * w
    variances = projection.values[cols] * (w * w)
    power = variances.sum()
    energy = squared_norm(z)
    normal = power**2 + 2 * (variances @ variances)
    occupied = min(1.0, normal / np.mean(energy**2))
    uncertainty = projection.noise * w.sum()
    conditional = (1 - exposure) * power + exposure * energy
    gain = np.sqrt((power + uncertainty) / (conditional + uncertainty))
    z *= gain[:, None]
    z -= z.mean(axis=0)
    variance = np.mean(z * z, axis=0)
    after = variance.sum()
    support = (variance @ coverage[cols]) / np.sqrt(after * power)
    return z, support * np.sqrt(occupied), float(gain.max())


def _chart(projection, visits, *, residual=False):
    """Resolve frequency packets by one-observation angular uncertainty."""
    from .frame import registered_order

    x, v = projection.scores, projection.values
    n, d = x.shape
    s = np.sqrt(v)
    scores = x / s
    ray = np.empty((d, d))
    order = None
    unit = max(n, d, len(projection.center)) * EPS
    gamma = unit / (1 - unit)
    w = projection.reliability
    if residual:
        w = 1.0 - w
    power = v * (w + (1 - w) / n)
    tau = n**2 / ((n + 1) * (n - 1)**3)
    for j in range(d):
        q = v[j]
        weight = np.exp(-(1 / tau) * (v - q)**2 / (8 * power[j] * power))
        basis = ray[:j]
        active = np.flatnonzero(weight)
        test = scores[:, active] * weight[active]
        if j:
            part = basis[:, active]
            proj = test @ part.T
            squared = squared_norm(test) - squared_norm(proj)
        else:
            squared = squared_norm(test)
        length = np.sqrt(np.maximum(0.0, squared))
        peak = length.max()
        radius = gamma * np.sqrt(n) * (1 + np.sqrt(n)) * s[0] / s[j]
        hit = length * (1 + 2 * radius / peak) >= peak
        if np.count_nonzero(hit) == 1:
            i = hit.argmax()
        else:
            if order is None:
                order, _ = registered_order(x, visits, np.zeros(d, dtype=int))
            i = order[hit[order].argmax()]
        a = scores[i] * weight
        a -= basis.T @ (basis @ a)
        a -= basis.T @ (basis @ a)
        ray[j] = a / np.linalg.norm(a)
    return replace(projection, scores=(scores @ ray.T) * s)


def _evidence_observations(projection: Projection, visits=None):
    x = projection.scores
    n, dim = x.shape
    if n < 3 or dim < 2 or not projection.concentration:
        return None
    k = tract_size(n)
    v = projection.values
    signal = projection.concentration * (v * projection.reliability**2)
    index = np.arange(dim)
    parts = [np.flatnonzero((index % 2 == j) & (signal > 0)) for j in (0, 1)]
    if any(not len(cols) for cols in parts):
        return None
    residual = _chart(projection, visits, residual=True)
    projection = _chart(projection, visits)
    x = projection.scores
    width = _width(x, v, k, visits)
    instruments, energy = _instruments(residual.scores, v, projection.noise, signal, k)
    exposure = _response(x, signal, energy, instruments.reliability, instruments.energy_error)
    observations, support, gain = zip(*[
        _posterior_view(projection, cols, exposure, width) for cols in parts
    ])
    unit = max(n, len(projection.center)) * EPS
    radius = unit / (1 - unit) * np.sqrt(np.max(squared_norm(x)))
    mapped_errors = tuple(radius * g for g in gain)
    return observations, instruments, float(projection.concentration * np.sqrt(np.prod(support))), mapped_errors


def _evidence_inputs(projection: Projection, device, visits=None):
    prepared = _evidence_observations(projection, visits=visits)
    if prepared is None:
        return None
    observations, instruments, weight, mapped_errors = prepared
    k = tract_size(len(observations[0]))
    views = [_view(y, k, device, mapped_error=me) for y, me in zip(observations, mapped_errors)]
    return views, instruments, weight


def certify(projection: Projection, *, device="cpu", exact=False, visits=None, tree=None):
    """Evidence for an order at every cell of one data set. `tree` holds its groups, if they are known."""
    return certify_together([(projection, visits, groups(projection, device=device) if tree is None else tree)], device=device, exact=exact)[0]


def certify_together(parts, *, device="cpu", exact=False):
    """Evidence for an order at every cell of several components: the agreement of the two views of its group, averaged over all doubt about the groups and
    weighed against all other groups.

    Every group is compared in its own coordinates. An order in one makes no order of the others, nor do they hide it. A part is a projection, the number of
    cells at each of its places (None if there is one at each), and the tree of its groups.
    """
    trees = [tree for _, _, tree in parts]
    forest = together(trees)
    counts = [np.ones(len(tree.label)) if visits is None else visits for _, visits, tree in parts]
    share = np.bincount(forest.label, np.concatenate(counts), minlength=forest.leaves)
    share /= share.sum()
    # The part and the node there of every node of the forest: first the pieces of all parts, then the groups joined from them.
    where = [(i, v) for i, t in enumerate(trees) for v in range(t.leaves)] + [(i, v) for i, t in enumerate(trees) for v in range(t.leaves, len(t.size))]
    seen, held, allowed = {}, {}, sum(len(tree.label) for tree in trees)**1.5

    def refine(v):
        i, node = where[v]
        if (i, node) not in seen:
            projection, visits, tree = parts[i]
            if tree.size[node] < len(tree.label):
                cells = tree.cells(node)
                visits = None if visits is None else visits[cells]
                projection = project(projection.scores[cells], visits=visits)
            seen[i, node] = _Comparison(projection, device, exact, visits=visits)
        # The groups looked at last keep their graphs, as long as these take no more memory than those of all cells together.
        held.pop((i, node), None)
        held[i, node] = seen[i, node].n**1.5
        while sum(held.values()) > allowed and len(held) > 1:
            oldest = next(iter(held))
            seen[oldest].views = None
            del held[oldest]
        s = seen[i, node].refine()
        # The bits of n cells vary by more than 1 / sqrt(n) from sample to sample: closer than that they need not be known.
        known = seen[i, node].done or s.upper - s.lower <= 1.0 / np.sqrt(forest.size[v])
        if known:
            seen[i, node].views = None
            held.pop((i, node), None)
        return (s.bits, s.bits, s.bits) if known else (s.lower, s.upper, s.bits)

    lower, upper, bits = averaged(forest, share, refine)
    # Bounds that leave a piece undecided count against it.
    bits = np.where((lower >= 1) | (upper < 1), bits, lower)
    found, first = [], 0
    for i, tree in enumerate(trees):
        own = slice(first, first + tree.leaves)
        first += tree.leaves
        best = own.start + int(np.argmax(bits[own]))
        nodes = [v for j, v in seen if j == i]
        largest = seen[i, max(nodes, key=lambda v: tree.size[v])].support if nodes else Support(0.0, 0.0, 0.0, 0, 0.0, 0.0)
        found.append(replace(largest, bits=float(bits[best]), lower=float(lower[best]), upper=float(upper[best]), groups=int(tree.likely().max(initial=0)) + 1,
                             evidence=bits[own][tree.label]))
    return found


class _Comparison:
    """Alignment of the heat operators of two views, resolved with twice as many modes at every call."""

    def __init__(self, projection, device, exact=False, visits=None):
        self.device, self.n = device, len(projection.order)
        self.prepared, self.views = _evidence_observations(projection, visits=visits), None
        self.count = self.n if exact else int(np.ceil(tract_size(self.n) / np.sqrt(lifetime(self.n))))
        self.support = Support(0.0, 0.0, 0.0, 0, 0.0, 0.0)
        self.done = self.prepared is None

    def refine(self) -> Support:
        if not self.done:
            observations, instruments, weight, mapped_errors = self.prepared
            if self.views is None:
                self.views = [_view(y, tract_size(self.n), self.device, mapped_error=me) for y, me in zip(observations, mapped_errors)]
            # The full solution takes less time than an iterative one for more than an eighth of the modes.
            count = self.n if 8 * self.count > self.n else self.count
            a, b = (_heat(view, lifetime(self.n), count) for view in self.views)
            resolved = min(len(a.weights), len(b.weights)) - 1
            self.support = _compare(a, b, instruments, weight, resolved)
            self.done, self.count = count == self.n, 2 * count
        return self.support
