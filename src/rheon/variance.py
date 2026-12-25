"""Leverage-aware calibration of slope contrasts at a fixed design.

The working model has three independent contributions to row variance:
measurement error, random variation in main effects, and random variation
in the interaction. Within each block an isotropic random coefficient has
variance proportional to the squared norm of the design row. There is no
assumption of a common noise amplitude across genes.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import fdtrc

from .geometry import EPS, blocks, squared_norm


def _ratio(x, y):
    shape = np.broadcast_shapes(np.shape(x), np.shape(y))
    return np.divide(x, y, out=np.zeros(shape), where=y > 0)


def _inverse(a, *, root=False):
    """Pseudoinverse on the numerically resolved range of a PSD matrix."""
    values, basis = np.linalg.eigh((a + a.swapaxes(-1, -2)) / 2)
    keep = values > EPS * a.shape[-1] * values[..., -1:]
    s = _ratio(1., np.where(keep, values, 0.))
    if root:
        s = np.sqrt(s)
    return (basis * s[..., None, :]) @ basis.swapaxes(-1, -2)


def observable(base, shift, inverse):
    """Move slopes with no residual variance measurement into nuisance.

    If e_i belongs to the full model then no residual contains information
    about row i's noise. A nonzero projection of e_i onto the slope space
    cannot be distinguished from a random error in just that row. Test the
    orthogonal complement of all such effects, without deleting any rows.
    """
    n = len(base)
    gamma = n * EPS / (1 - n * EPS)
    saturated = 1. - squared_norm(base) - squared_norm(shift) <= gamma
    if not np.any(saturated) or not shift.shape[1]:
        return base, shift, inverse
    _, s, vt = np.linalg.svd(shift[saturated], full_matrices=False)
    rank = int(np.sum(s > gamma))
    if not rank:
        return base, shift, inverse
    axes = np.linalg.qr(vt[:rank].T, mode="complete")[0]
    full = np.column_stack((base, shift @ axes[:, :rank]))
    condition = np.eye(full.shape[1])
    condition[:-rank, :-rank] = inverse
    return full, shift @ axes[:, rank:], condition


def _contrast(full, frame, k):
    """Minimum variance unbiased slope estimator under one noise component.

    For H = full, seek L minimizing tr(L.T D L) subject to H.T L = E,
    where E selects the last k coefficients and D is the diagonal of row
    powers in frame. Solve noiseless rows as exact equations. On positive
    rows the constraints remaining are precisely those in null(H_zero).
    """
    n, p = full.shape
    gamma = n * EPS / (1 - n * EPS)
    amplitude = np.sqrt(squared_norm(frame))
    active = amplitude > gamma
    goal = np.eye(p)[:, -k:]
    if not active.all():
        u, s, vt = np.linalg.svd(full[~active], full_matrices=False)
        keep = s > gamma
        v = vt[keep]
        dual = (u[:, keep] / s[keep]) @ v
        remaining = np.linalg.qr(v.T, mode="complete")[0][:, len(v):]
    else:
        remaining = np.eye(p)
    d = amplitude[active, None]
    q, r = np.linalg.qr((full[active] @ remaining) / d, mode="reduced")
    coef = solve_triangular(r.T, remaining.T @ goal, lower=True)
    result = np.empty((n, k))
    result[active] = (q @ coef) / d
    if not active.all():
        result[~active] = dual @ (goal - full[active].T @ result[active])
    return result + full @ (goal - full.T @ result)


def _powers(full, residual, design):
    """Diagonal of M diag(d) M for each variance component, M=I-HH.T."""
    out = np.empty_like(design)
    for j, d in enumerate(design.T):
        measured = full.T @ (d[:, None] * full)
        fourth = np.einsum("ij,ij->i", full @ measured, full)
        out[:, j] = (2 * residual - 1) * d + fourth
    # Sum squares directly where the first summand would be negative.
    # This avoids subtractive cancellation near an interpolated row.
    direct = np.flatnonzero(2 * residual < 1)
    for sl in blocks(len(direct), len(full)):
        rows = direct[sl]
        m = -(full[rows] @ full.T)
        m[np.arange(len(rows)), rows] += 1
        out[rows] = (m * m) @ design
    return out


def _positive_fit(normal, rhs):
    """Minimize x.T normal x - 2 rhs.T x on the nonnegative orthant.

    At the minimum on some face, the gradient in that face is zero.
    Enumerate all faces of the three-component cone, including x = 0.
    The normal matrix is either common or one per response. An extra
    leading index on rhs reuses each factorization across trial scores.
    """
    result = np.zeros_like(rhs)
    best = np.zeros(rhs.shape[:-1])
    p = rhs.shape[-1]
    for bits in range(1, 1 << p):
        cols = np.flatnonzero(bits & (1 << np.arange(p)))
        gram = normal[..., cols[:, None], cols]
        data = rhs[..., cols]
        fit = (_inverse(gram) @ data[..., None])[..., 0]
        gain = np.einsum("...i,...i->...", data, fit)
        improve = np.all(fit >= 0, axis=-1) & (gain > best)
        result[improve] = 0.
        result[..., cols] = np.where(improve[..., None], fit, result[..., cols])
        best[improve] = gain[improve]
    return result


def _moments(z, empirical, variance, axes):
    """Deleted-row covariance and squared row shares in whitened units.

    A = z @ axes are the final slope weights. The two quantities are
    A.T diag(empirical) A and sum_i [variance_i ||A_i||^2]^2. Compute
    both with a single tiled matrix of products of columns of z.
    """
    rows, cols = np.triu_indices(z.shape[1])
    tile = axes @ axes.swapaxes(1, 2)
    scale = tile[:, rows, cols] * (1 + (rows != cols))
    products = np.zeros_like(scale)
    squared = np.zeros(len(axes))
    for sl in blocks(len(z), len(rows) + len(axes), item_bytes=32):
        basis = z[sl][:, rows] * z[sl][:, cols]
        products += empirical[sl].T @ basis
        share = (basis @ scale.T) * variance[sl]
        squared += squared_norm(share.T)
    tile[:, rows, cols] = tile[:, cols, rows] = products
    return axes.swapaxes(1, 2) @ tile @ axes, squared


class Noise:
    """Common geometry for moment-matched, unequal-variance score tests."""

    def __init__(self, base, shift):
        full = np.column_stack((base, shift))
        n, k = shift.shape
        self.k = k
        self.df = n - full.shape[1]
        baseline, slope = squared_norm(base), squared_norm(shift)
        self.leave = _ratio(1., 1. - baseline)
        error = n * EPS / (1. - n * EPS)
        self.leave[1. - baseline <= error] = 0.
        m = 1. - (baseline + slope)
        self.m = np.where(m > error, m, 0.)
        d = np.column_stack((np.ones(n), n * baseline / base.shape[1], n * slope / k))
        self.design = d
        self.expected = _powers(full, self.m, d)
        self.normal = d.T @ self.expected
        self.total = self.m @ d
        # Work in the span of the optimum unbiased estimators for the
        # three pure components. The constant component gives shift.
        z = np.column_stack([_contrast(full, frame, k) for frame in (base, shift)])
        scale = np.linalg.norm(z)
        z -= full @ (full.T @ z)
        u, s, _ = np.linalg.svd(z, full_matrices=False)
        rest = u[:, s > EPS * max(z.shape) * scale]
        if rest.shape[1]:
            rest -= full @ (full.T @ rest)
            rest = np.linalg.qr(rest, mode="reduced")[0]
        self.z = np.column_stack((shift, rest))
        self.grams = np.stack([self.z.T @ (col[:, None] * self.z) for col in d.T])
        # Each independent block has the same total prior mass. A row
        # with no observable residual has no angular measurement either.
        w = d.sum(axis=1) * (self.m > 0)
        self.coverage = w / w.sum()

    def _fit(self, energy):
        """Quadratic projection followed by one Fisher scoring step.

        Compute the uncertainty in this step too. The marginal working
        model for residual powers e_i², with mean g_i = (B beta)_i and
        residual rank m_i, assigns variance 2 g_i² / m_i. Thus the
        variance of the gradient B.T W e² is 2 B.T W diag(g²/m) W B.
        Symmetric perturbations along columns of its positive square root
        match the first two moments, and account for the cone faces.
        """
        start = _positive_fit(self.normal, energy.T @ self.design)
        b, p = self.expected, self.design.shape[1]
        initial = b @ start.T
        weight = _ratio(self.m[:, None], initial * initial)
        i, j = np.triu_indices(p)
        pairs = b[:, i] * b[:, j]

        def gram(w):
            out = np.empty((len(start), p, p))
            out[:, i, j] = out[:, j, i] = w.T @ pairs
            return out

        normal = gram(weight)
        rhs = (energy * weight).T @ b
        beta = _positive_fit(normal, rhs)
        spread = gram(weight * _ratio(b @ beta.T, initial)**2)
        values, frame = np.linalg.eigh(spread)
        # There are p equally weighted pairs of opposite perturbations.
        size = np.sqrt(2 * p * np.maximum(values, 0.))
        delta = ((frame * size[:, None]) @ frame.swapaxes(1, 2)).swapaxes(0, 1)
        trials = np.concatenate((rhs + delta, rhs - delta), axis=0)
        return beta, _positive_fit(normal, trials)

    def _whiten(self, variance):
        """Minimum covariance affine contrast, in its own predicted units."""
        k = self.k
        gram = np.einsum("ij,jab->iab", variance, self.grams)
        step = _inverse(gram[:, k:, k:]) @ gram[:, k:, :k]
        eye = np.broadcast_to(np.eye(k), (len(gram), k, k))
        weights = np.concatenate((eye, -step), axis=1)
        forecast = weights.swapaxes(1, 2) @ gram @ weights
        return weights @ _inverse(forecast, root=True), gram[:, k:, k:]

    def _cost(self, axes, rr, shifted):
        """Estimate the optimism from choosing the least noisy weights.

        For two instrument covariances K and L let A, B minimize variance
        under K and L, with the same response to the slopes. The penalty
        for using B under K, plus that for A under L, is exactly
        (B-A).T (K+L) (B-A). Each linear term vanishes by optimality.
        Only the free rows of the estimator change; rr is K on these rows.
        Average this cost over the moment-matched gradient perturbations.
        """
        k = self.k
        extra = np.zeros((len(axes), k, k))
        for trial in shifted:
            lower = np.einsum("ij,jab->iab", trial, self.grams[:, k:, :])
            ll = lower[:, :, k:]
            change = _inverse(ll) @ (lower @ axes)
            extra += change.swapaxes(1, 2) @ ((ll + rr) @ change)
        return extra / len(shifted)

    def probability(self, restricted, residual):
        """Estimate a score tail, conditional on the supplied design.

        Independent errors are required. The reference matches moments;
        it is not an exact finite-sample pivot for arbitrary error laws.
        """
        df, k = self.df, self.k
        b = residual * residual
        beta, shifted = self._fit(b)
        axes, rr = self._whiten(beta)
        forecast = np.eye(k) + self._cost(axes, rr, shifted)
        theta = np.einsum("sik,si->sk", axes, restricted.T @ self.z)
        empirical = (restricted * self.leave[:, None])**2
        covariance, squares = _moments(self.z, empirical, self.design @ beta.T, axes)
        # Conditional on length in a spherical df-dimensional residual
        # space, squared standardized coordinates have mean one and
        # variance 2(df-1)/(df+2). Measure fractional disagreement with
        # this predicted spread. At perfect agreement use the forecast;
        # as disagreement grows, use more of the deleted-row covariance.
        z = _ratio(b, self.expected @ beta.T)
        z = _ratio(df * z, self.m @ z)
        observed = self.coverage @ (z - 1.)**2
        reference = 2. * (df - 1.) / (df + 2.)
        fraction = abs(observed - reference) / (observed + reference)
        relative = (forecast * (1. - fraction)[:, None, None]
                    + covariance * fraction[:, None, None])
        trace = np.trace(relative, axis1=1, axis2=2)
        square = np.einsum("sij,sji->s", relative, relative)
        rank = _ratio(trace**2, square)
        # Inverse effective sample size of the scale estimate and of
        # the actual slope observations. Information cannot exceed the
        # weaker of the two. Excess fourth moment inflates uncertainty
        # relative to E[Z^4] and Var(Z^2) on the same unit sphere.
        fourth = (self.m @ (z*z)) / df
        predicted = 3. * df / (df + 2.)
        excess = np.maximum(0., fourth - predicted)
        spread = np.einsum("si,ij,sj->s", beta, self.normal, beta)
        pooled = _ratio(spread, (beta @ self.total)**2) * (1. + excess / predicted)
        contrast = squares / (k*k) * (1. + excess / reference)
        denominator = _ratio(1., np.maximum(pooled, contrast))
        valid = (rank > 0.) & (denominator > 0.)
        p = np.ones(len(beta))
        p[valid] = fdtrc(rank[valid], denominator[valid],
                         squared_norm(theta[valid]) / trace[valid])
        return p
