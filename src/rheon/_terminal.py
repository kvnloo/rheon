"""Certify the same isolated top boundary class with device products."""
from __future__ import annotations

import numpy as np
from scipy.special import softmax

from ._cosine import _workspace
from .device import upload
from .geometry import EPS


def scores(cp, charts, profile, k, eccentricity):
    """Intervals enclosing the original host scores, or no certificate.

    Let w be the original nonnegative softmax weights, s their sum and
    U the profiles minus the row at their largest weight a. Write
    Y = U - 1 (w' U) and measure lengths in the weighted Frobenius norm.
    Removing a constant can only decrease the norm as far as removing
    the exact weighted mean. Since U vanishes at that pivot,
    ||w' U||² <= (s-a) ||U||² and ||Y||² >= (a/s) ||U||².

    A dot, centering and Gram product thus admit relative bounds even
    for a very small terminal spread. Sums, divisions and squares in
    the participation ratio use at most q² + q + 8 further roundings
    (including the scale and reciprocal). Use a full epsilon per term.
    The normalized rows and probabilities are bounded by one to this
    accuracy. With signed 32-bit array sizes, underflow in any of the
    products contributes less than epsilon times sqrt(tiny); do not
    use this bound at a trace that small.
    """
    n, p = charts.shape
    q = profile.shape[1]
    if (not n or not p or not q or charts.dtype != np.float64 or
            profile.dtype != np.float64 or max(profile.size, q*q) >= 1 << 31):
        return None
    u = (n + q*q + q + 8) * EPS
    g = u / (1-u)
    if not np.max(np.abs(profile)) <= 1+g:
        return None
    value = np.empty(p)
    bound = np.empty(p)
    source = upload(cp, profile)
    for j, chart in enumerate(charts.T):
        if not chart.min() > 0:
            return None
        w = softmax((k-1) * np.log(chart))
        pivot = int(w.argmax())
        if not (w[pivot] > 0 and w.sum() <= 1+g):
            return None
        s = (1+g) / (1-g)
        # Dot error is at most g sqrt(s) ||U||. Subtracting that
        # approximate center at all rows costs another factor sqrt(s).
        e = g * (1 + (1+g) * s * np.sqrt(s/w[pivot]))
        r = e * (2+e) + g * (1+e)**2
        # The covariance error in Frobenius norm is <= r tr(C).
        # tr(C) <= sqrt(q) ||C||, and |tr(E)| <= sqrt(q) ||E||.
        h = g + (1+g) * np.sqrt(q) * r
        if not h < 1:
            return None
        mass = upload(cp, w)
        x = source - source[pivot]
        x -= mass @ x
        cov = ((x.T * mass) @ x).get()
        del mass, x
        trace = cov.trace()
        if not trace > np.sqrt(np.finfo(float).tiny):
            return None
        f = cov / trace
        value[j] = 1. / np.sum(f*f)
        # The score uses twice the log trace minus twice the log
        # Frobenius norm. Either norm in either evaluation is within
        # 1 +/- h, and log((1+h)/(1-h)) <= 2h/(1-h).
        bound[j] = 8*h / (1-h)
    logm = np.log(value)
    center = eccentricity + logm
    bound += g * (1 + np.abs(eccentricity) + np.abs(logm) + bound)
    return np.nextafter(center - bound, -np.inf), np.nextafter(center + bound, np.inf)


def isolated(cp, charts, profile, k, eccentricity, uncertainty):
    """Only a unique winner separated by more than the full tie radius."""
    try:
        with _workspace(cp):
            interval = scores(cp, charts, profile, k, eccentricity)
    except cp.cuda.memory.OutOfMemoryError:
        return None
    if interval is None:
        return None
    lower, upper = interval
    i = int(lower.argmax())
    radius = uncertainty(max(abs(lower).max(), abs(upper).max()))
    if np.all(lower[i] - np.delete(upper, i) > 2 * radius):
        return np.array([i])
    return None
