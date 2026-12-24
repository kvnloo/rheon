import numpy as np
import pytest
from scipy.linalg import expm
from scipy.special import betainc

from rheon.geometry import project
from rheon.kinetic import lifetime
from rheon.support import _evidence_inputs, certify
from rheon.gaps import Groups


def _literal_bits(projection):
    views, instrument, width = _evidence_inputs(projection, "cpu")
    n = len(projection.order)
    time = lifetime(n)
    eye = np.eye(n)
    centering = eye - np.ones((n, n)) / n
    kernels = []
    amplitudes = []
    rank = 1.0
    for view in views:
        h = view.operator.toarray()
        v = view.stationary
        exponential = expm(time * (h - eye)) - np.outer(v, v)
        # Independent positive-part construction *before* mean centering.
        contrast = exponential - np.exp(-time) * (eye - np.outer(v, v))
        e, u = np.linalg.eigh(contrast)
        amplitudes.append(centering @ (u * np.sqrt(e.clip(0))))
        mat = centering @ exponential @ centering
        rank *= np.trace(mat) / np.linalg.norm(mat)
        centered = mat - centering * np.trace(mat) / (n - 1)
        kernels.append(centered / np.linalg.norm(centered))
    a, b = kernels
    c = np.vdot(a, b)
    q = (instrument.left * instrument.inverse) @ instrument.right.T
    bias = np.trace(q) / (n - 1)
    shared = np.vdot(q, a @ b + b @ a) / 2
    f = np.clip((shared/c - bias) / (1 - bias), 0., 1.) if c > 0 else 0.
    unmatched = instrument.unmatched_power
    lhs, rhs = amplitudes
    s = np.linalg.svd(lhs.T @ rhs, compute_uv=False)
    leading = s[0]**2 / (s @ s)
    fraction = 1 - (1 - f) * (1 - instrument.ambiguity * leading) / (1 + unmatched)
    weight = betainc(.5 + rank * fraction, .5 + rank * (1 - fraction), .5)
    return -0.5 * rank * np.log2(1.0 - weight * width * max(0.0, c))


@pytest.mark.parametrize("n", [60, 117, 275])
@pytest.mark.parametrize("scale", [0.0, 0.2, 2.0])
def test_support_reference(n, scale):
    rng = np.random.default_rng(72)
    t = rng.uniform(-np.pi, np.pi, n)
    x = (scale * np.column_stack([np.cos(t), np.sin(t)])
         @ rng.normal(size=(2, 10)) + rng.normal(size=(n, 10)))
    p = project(x)
    one = Groups(np.zeros(n, dtype=int), *np.zeros((2, 0), dtype=int), np.zeros(0), np.array([float(n)]))
    ans = certify(p, tree=one)
    full = certify(p, exact=True, tree=one)
    direct = _literal_bits(p)
    assert abs(full.bits - direct) < 1e-10
    assert ans.lower - 1e-10 <= direct <= ans.upper + 1e-10
    assert ans.active == full.active


def test_support_equivariance():
    rng = np.random.default_rng(27)
    t = rng.uniform(-np.pi, np.pi, 311)
    x = np.column_stack([np.cos(t), np.sin(t)])
    x = x @ rng.normal(size=(2, 9)) + 0.05 * rng.normal(size=(len(t), 9))
    a = certify(project(x), exact=True)
    order = rng.permutation(len(t))
    q = np.linalg.qr(rng.normal(size=(9, 9)))[0]
    b = certify(project(x[order] @ q * 2.6 + 8), exact=True)
    assert a.active and b.active
    assert abs(a.bits - b.bits) < 1e-10
    assert not certify(project(np.ones_like(x))).active


@pytest.mark.parametrize("n, d", [(120, 50), (60, 200)])
def test_shared_radius(n, d):
    from rheon.support import _shell_uncertainty

    rng = np.random.default_rng(59209)
    rate = rng.lognormal(0, 2, size=(1, d))
    depth = rng.beta(.5, .5, n) * 2
    x = (rng.poisson(depth[:, None] * rate) > 0).astype(float)
    q = np.linalg.qr(rng.normal(size=(d, d)))[0]
    p = project(3 * x @ q + 7)
    assert np.isclose(_shell_uncertainty(p.scores, p.values, p.noise), 1.0)
    ans = certify(p)
    assert not ans.active
    assert abs(_literal_bits(p) - certify(p, exact=True).bits) < 1e-10


def test_shared_radius_does_not_preclude_order():
    rng = np.random.default_rng(12728)
    t = rng.uniform(0, 2 * np.pi, 370)
    x = np.column_stack((2 * np.cos(t), 2 * np.sin(t), np.sin(3 * t)))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    p = project(x)
    result = certify(p)
    assert result.active
    exact = _literal_bits(p)
    assert result.lower - 1e-10 <= exact <= result.upper + 1e-10


def test_spectrum_with_a_repeated_atom():
    rng = np.random.default_rng(789183)
    n, d = 100, 12
    rate = rng.lognormal(0, 1.75, size=(1, d))
    t = rng.uniform(size=n)
    depth = 2 * rng.beta(.5, .5, n)
    rng.permutation(n)
    rng.poisson(depth[:, None] * rate)
    rng.normal(size=(n, d))
    a = np.pi * t * 1.5
    y = np.column_stack((np.cos(a), np.sin(a), np.sin(3*a))) @ rng.normal(size=(3, d))
    p = project(rng.poisson(depth[:, None] * np.logaddexp(y, 0)))
    report = certify(p)
    dense = _literal_bits(p)
    assert report.lower - 1e-11 <= dense <= report.upper + 1e-11
    assert report.active == (dense >= 1.0)
