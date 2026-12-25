import numpy as np
import pytest
from scipy.stats import spearmanr

from rheon import Rheon


@pytest.mark.parametrize("n", [60, 101])
@pytest.mark.parametrize("root", [None, 0])
def test_transitive_action(n, root):
    rng = np.random.default_rng(419)
    theta = np.arange(n) * (2 * np.pi / n)
    x = np.column_stack((np.cos(theta), np.sin(theta)))
    p = rng.permutation(n)
    inverse = np.argsort(p)
    rotation = np.linalg.qr(rng.normal(size=(2, 2)))[0]
    a = Rheon().fit(x, root=root)
    b = Rheon().fit(x[p] @ rotation * 3.7 + 8,
                    root=None if root is None else inverse[root])
    assert a.n_cycles_ == b.n_cycles_ == 1
    sgn_vel = 1.0
    if root is None:
        # Every scalar invariant under this transitive action is constant, while
        # the circulating Hodge velocity has constant non-zero tangential speed
        # (unique modulo overall +/- orientation matching cyclic_phase_).
        assert np.ptp(a.pseudotime_) == 0
        sp = np.linalg.norm(a.velocity_, axis=1)
        assert float(np.median(sp)) > 0.05
        assert float(np.ptp(sp)) < 1e-12
        assert float(np.max(np.abs(np.sum(a.velocity_ * x, axis=1)))) < 1e-12
        c, d_ph = a.cyclic_phase_, b.cyclic_phase_[inverse]
        wave = np.exp(1j * (c[:, None] + d_ph[:, None] * np.array([-1, 1])))
        if np.max(abs(wave - wave[0]), axis=0)[1] < np.max(abs(wave - wave[0]), axis=0)[0]:
            sgn_vel = -1.0
    else:
        assert spearmanr(a.pseudotime_, 1 - x[:, 0]).statistic > .98
        np.testing.assert_allclose(a.root_distance_, b.root_distance_[inverse], atol=1e-12)
    for key in ["pseudotime_", "fate_probs_", "growth_rate_"]:
        np.testing.assert_allclose(getattr(a, key), getattr(b, key)[inverse],
                                   atol=1e-12, rtol=0)
    np.testing.assert_allclose(a.velocity_ @ rotation, sgn_vel * b.velocity_[inverse] / 3.7,
                               rtol=0, atol=1e-12)
    # Angle itself is observable only modulo phase and reflection.
    for cyclic in [a.cyclic_phase_, b.cyclic_phase_[inverse]]:
        residual = np.exp(1j * (cyclic[:, None] + theta[:, None] * [1, -1]))
        assert np.min(np.max(abs(residual - residual[0]), axis=0)) < 1e-12


@pytest.mark.parametrize("copies", [2, 3])
def test_replicate_invariance(copies):
    rng = np.random.default_rng(134)
    t = rng.uniform(0, 2 * np.pi, 200)
    base = np.column_stack((np.cos(t), np.sin(t)))
    x = base @ rng.normal(size=(2, 8)) + rng.normal(size=(len(t), 8)) / 16
    x = np.repeat(x, copies, axis=0)
    order = rng.permutation(len(x))
    q = np.linalg.qr(rng.normal(size=(8, 8)))[0]
    inv = np.argsort(order)
    a = Rheon().fit(x, root=2)
    b = Rheon().fit(x[order] @ q * 2, root=inv[2])
    assert not a.abstained_ and a.n_cycles_ == 1
    np.testing.assert_allclose(a.pseudotime_, b.pseudotime_[inv], rtol=0, atol=1e-12)
    np.testing.assert_allclose(a.root_distance_, b.root_distance_[inv], rtol=0, atol=1e-12)
    query = a.transform(x)
    for key in ("pseudotime", "fate_probs", "root_distance", "cyclic_phase"):
        np.testing.assert_array_equal(query[key], getattr(a, key + "_"))


def test_dual_replicates():
    from rheon.geometry import project

    rng = np.random.default_rng(3451)
    t = rng.uniform(0, 1.7 * np.pi, 120)
    z = np.column_stack((np.cos(t), np.sin(t)))
    x0 = z @ rng.normal(size=(2, 253)) + .03 * rng.normal(size=(len(z), 253))
    assert not Rheon().fit(x0).abstained_
    x = np.repeat(x0, 3, axis=0)
    p = project(x)
    scores = p.inverse_rows(p.scores)
    np.testing.assert_array_equal(scores[::3], scores[1::3])
    np.testing.assert_array_equal(scores[::3], scores[2::3])
    model = Rheon().fit(x, root=4)
    query = model.transform(x)
    assert not model.abstained_
    for key in ("root_distance", "pseudotime", "fate_probs", "cyclic_phase"):
        value = getattr(model, key + "_")
        np.testing.assert_array_equal(value[::3], value[1::3])
        np.testing.assert_array_equal(value[::3], value[2::3])
        np.testing.assert_array_equal(query[key], value)
