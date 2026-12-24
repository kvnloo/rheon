"""Equal radii and equal covariance do not imply transitive isometries."""
import numpy as np
import pytest

from rheon import Rheon


def mixed(n, offsets, amplitudes):
    t = np.concatenate([(np.arange(n)+q) * 2*np.pi/n for q in offsets])
    return np.column_stack([a*f(j*t) for j,a in enumerate(amplitudes,1)
                            for f in (np.cos, np.sin)])


@pytest.mark.parametrize("n,offset,amplitudes", [
    (8, [0.,.07,.29,.34,.49,.71,.74,.89], [1.,1.,1.,.15,.06,.01]),
    (16, [0.,.07,.29,.34,.49,.71,.74,.89], [1.,.1]),
    (19, [0.,.17,.58], [1.,1.,1.,.15,.06,.01]),
    (19, [0.,.03,.31,.91], [1.]),
    (13, [0.,.13,.19,.49,.86], [1.,1.,.19,.1]),
])
@pytest.mark.parametrize("repeat", [False, True])
def test_mixed_orbits(n, offset, amplitudes, repeat):
    x = mixed(n, offset, amplitudes)
    if repeat:
        x = np.repeat(x, 1 + np.arange(len(x)) % 3, axis=0)
    rng = np.random.default_rng(5428807)
    n,d = x.shape
    rows = rng.permutation(n)
    cols = rng.permutation(d)
    q = np.linalg.qr(rng.normal(size=(d,d)))[0]
    y = x[rows]
    ref = Rheon(device="cpu").fit(x, root=0)
    for z in (y, y[:,cols], y @ q * np.sqrt(13.) + 3.):
        fit = Rheon(device="cpu").fit(z, root=int(np.argsort(rows)[0]))
        assert fit.abstained_ == ref.abstained_
        assert fit.n_cycles_ == ref.n_cycles_
        assert fit.kinetic_rank_ == ref.kinetic_rank_
        np.testing.assert_allclose(fit.support_["bits"], ref.support_["bits"],
                                   rtol=0, atol=1.e-12)
        np.testing.assert_allclose(fit.pseudotime_, ref.pseudotime_[rows],
                                   rtol=0, atol=1.e-12)
