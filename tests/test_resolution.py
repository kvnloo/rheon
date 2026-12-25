"""Unresolved rotations, motion concentration, and marked geometry."""
import numpy as np
import pytest

from rheon import Rheon, geometry


@pytest.mark.parametrize("gap", [0., 1.e-10, 1.e-5])
@pytest.mark.parametrize("d", [3, 8])
def test_no_resolved_motion_is_not_a_single_observation(gap, d):
    rng = np.random.default_rng(52313)
    x = rng.normal(size=(83, d))
    y = np.linalg.qr(x - x.mean(axis=0))[0]
    z = y * np.sqrt(1 + gap * np.linspace(1., -.5, d))
    model = Rheon(device="cpu").fit(z, root=0)
    assert model.abstained_
    assert model.support_["bits"] == 0
    assert model.support_["upper"] == 0
    # Without a resolved direction the measured distances themselves make the graph, not an empty map in which all cells are one.
    distance = np.linalg.norm(z - z[0], axis=1)
    assert len(np.unique(model.root_distance_)) > len(z) / 2
    assert np.corrcoef(model.root_distance_, distance)[0, 1] > .5
    np.testing.assert_array_equal(model.transform(z)["root_distance"], model.root_distance_)


@pytest.mark.parametrize("gap", [0., 1.e-11, 1.e-8, 1.e-5, .01])
@pytest.mark.parametrize("pattern", ["head", "tail", "double"])
def test_chart_resolution(gap, pattern):
    rng = np.random.default_rng(6439493)
    n, d = 107, 8
    t = rng.uniform(0, 2*np.pi, n)
    h = np.column_stack([f(k*t) for k in range(1, 5) for f in (np.cos, np.sin)])
    v = np.geomspace(1., .1, d)
    if pattern == "head":
        v[:2] = 1 + gap, 1
    if pattern == "tail":
        v[2:] = .15 * (1 + gap*np.linspace(1, 0, d-2))
    if pattern == "double":
        v[:4] = 1 + gap, 1, .8*(1 + gap), .8
    x = np.linalg.qr(h - h.mean(axis=0))[0] * v * np.sqrt(n)
    q = np.linalg.qr(rng.normal(size=(d,d)))[0]
    ix = rng.permutation(n)
    a = Rheon(device="cpu").fit(x, root=0)
    b = Rheon(device="cpu").fit(x[ix] @ q * np.sqrt(13) + 3, root=np.argmin(ix))
    assert a.n_cycles_ == b.n_cycles_
    for name in ("root_distance_", "pseudotime_", "growth_rate_", "fate_entropy_"):
        np.testing.assert_allclose(getattr(a, name)[ix], getattr(b, name),
                                   atol=1.e-12, rtol=0.)
    for key in a.support_:
        np.testing.assert_allclose(a.support_[key], b.support_[key],
                                   atol=1.e-12, rtol=0.)


@pytest.mark.parametrize("n,d,seed", [(127, 16, 4), (224, 16, 5), (241, 16, 5), (200, 12, 7)])
def test_exposure_of_a_nearly_repeated_harmonic_pair(n, d, seed):
    rng = np.random.default_rng(seed)
    t = np.arange(n) * (2 * np.pi / n)
    h = np.column_stack([f(k*t) for k in range(1, 1+d//2) for f in (np.cos, np.sin)])
    y = np.linalg.qr(h - h.mean(axis=0))[0]
    v = np.geomspace(1., .1, d)
    v[:4] = 1.00001, 1., .200002, .2
    q = np.linalg.qr(rng.normal(size=(d, d)))[0]
    rows, columns = rng.permutation(n), rng.permutation(d)
    x = y * v @ q * np.sqrt(n)
    a = Rheon(device="cpu").fit(x, root=0)
    b = Rheon(device="cpu").fit(x[rows][:, columns], root=rows.argmin())
    for key in a.support_:
        np.testing.assert_allclose(a.support_[key], b.support_[key], atol=1.e-12, rtol=0.)
    np.testing.assert_allclose(a.pseudotime_[rows], b.pseudotime_, atol=1.e-12, rtol=0.)
    np.testing.assert_allclose(a.root_distance_[rows], b.root_distance_, atol=1.e-12, rtol=0.)
    assert a.n_cycles_ == b.n_cycles_
