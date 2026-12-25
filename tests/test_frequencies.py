"""Single-coordinate frequency packets and cross-view reuse."""
import numpy as np
import pytest

from rheon import frame, geometry, support


def projection(n, d, seed=888):
    x = np.random.default_rng(seed).normal(size=(n, d))
    v = .5 ** np.arange(d)
    return geometry.Projection(np.zeros(d), 1., np.eye(d), v, x*np.sqrt(v), np.arange(n), v[-1]/2)


def test_identical_frequency_maps_share_chart(monkeypatch):
    p = projection(871, 8)
    calls = []
    calculate = support._chart

    def log(*a, **kw):
        calls.append(kw.get('residual', False))
        return calculate(*a, **kw)

    monkeypatch.setattr(support, '_chart', log)
    result = support._evidence_observations(p)
    assert calls == [True]
    assert support._same_packets(p)
    calls.clear()
    monkeypatch.setattr(support, '_same_packets', lambda q: False)
    twin = support._evidence_observations(p)
    assert calls == [True, False]
    for a, b in zip(result[0], twin[0]):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(result[1].inverse, twin[1].inverse)
    assert result[2:] == twin[2:]


def test_distinct_frequency_maps_are_never_reused(monkeypatch):
    p = projection(811, 5)
    p.values[2] = p.values[1] * (1. - 1./len(p.order))
    visits = (np.arange(len(p.order)) % 7) + 1
    calls = []
    calculate = support._chart

    def log(*a, **kw):
        calls.append(kw.get('residual', False))
        return calculate(*a, **kw)

    monkeypatch.setattr(support, '_chart', log)
    support._evidence_observations(p, visits)
    assert calls == [True, False]
    assert not support._same_packets(p)


@pytest.mark.parametrize('layout', ['C', 'F', 'reverse', 'repeated'])
def test_frequency_radius_and_visit_order(layout, monkeypatch):
    x = projection(749, 11).scores
    if layout == 'F':
        x = x.copy(order='F')
    elif layout == 'reverse':
        x = x[::-1, ::-1]
    elif layout == 'repeated':
        x[1] = x[0]
    visits = 1 + np.arange(len(x)) % 4
    if layout == 'repeated':
        expected = np.zeros(len(x), dtype=int)
    else:
        order = np.argsort(x[:, 0])
        distance = np.empty(len(x))
        distance[order] = np.linalg.norm(x[order], axis=1)
        expected = frame._refine(visits, distance, frame._radius(x))[0]
    monkeypatch.setattr(geometry, 'BLOCK_BYTES', 991)
    if x.flags.c_contiguous:
        def repeated(*args):
            raise AssertionError('radius allocated another matrix')
        monkeypatch.setattr(frame, '_radius', repeated)
    np.testing.assert_array_equal(support._packet_keys(x, visits), expected)


def test_reuse_requires_exact_coefficient_equality():
    p = projection(503, 7)
    p.values[2] = np.nextafter(p.values[1], 0.)
    _, tau = support._frequencies(p, False)
    v = p.values
    for drift in (0., np.spacing(v[1]), np.sqrt(tau) / 4, 1./16):
        v[2] = v[1] - drift
        left, tau = support._frequencies(p, False)
        right, _ = support._frequencies(p, True)
        expected = all(np.array_equal(
            np.exp(-(1 / tau) * (v - v[j])**2 / (8 * left[j] * left)),
            np.exp(-(1 / tau) * (v - v[j])**2 / (8 * right[j] * right)),
        ) for j in range(len(v)))
        assert support._same_packets(p) == expected
