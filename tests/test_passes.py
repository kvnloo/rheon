"""Parallel pass queries must recover the same balls and the same cuts."""
import numpy as np
import pytest

from rheon import gaps, graph
from rheon.geometry import project


@pytest.fixture
def gpu():
    cp = pytest.importorskip('cupy')
    if not cp.is_available() or cp.cuda.runtime.is_hip or int(cp.cuda.Device().compute_capability) < 80:
        pytest.skip('integer matrix instructions required')
    return cp


@pytest.mark.parametrize('shape', [(413, 7), (519, 26), (1030, 47)])
@pytest.mark.parametrize('scale', [1., 2.**90, 2.**-90, 2.**399, 2.**-399])
def test_pass_radius_and_peak(gpu, shape, scale):
    from rheon._passes import Passes

    x = np.random.default_rng(121).normal(size=shape) * scale
    n = len(x)
    # Smaller group is at the higher peak. Check both sites and the
    # midpoint of the link between two disjoint neighborhoods.
    basin = np.where(np.arange(n) < 27, 0, 27)
    counts = {0: 27, 27: n-27}
    step = [(125, 216, 27, 0)]
    w = Passes(gpu, x, np.arange(n), basin, step, counts, gaps._can_dip, gaps.SAME)
    sides, peaks = (27, 0), {0: 0, 27: 27}
    with gpu.cuda.Stream(non_blocking=True):
        radius, ball, low = w.balls(0, basin, sides, peaks, counts)
    cells = gaps._Cells(x, np.ones(x.shape[1]), basin)
    q = (x[125]+x[216])/2
    assert cells.reach(q, 54, sides) == radius
    np.testing.assert_array_equal(ball, cells.within(q, radius))
    expected = cells.within(x[27], radius)
    np.testing.assert_array_equal(low, expected[basin[expected] == 27])
    assert w.balls(0, basin, sides, peaks, {0: 25, 27: n-27}) is None
    assert w.balls(0, basin, sides, {0: 1, 27: 27}, counts) is None
    assert w.balls(0, basin, sides[::-1], peaks, counts) is None


def test_replay_ambiguous_radius(gpu):
    from rheon._passes import Passes

    x = np.zeros((347, 3))
    x[0, 0], x[1, 0] = -1., 1.
    x[2:, 1] = 2.
    counts = {0: 37, 1: len(x)-37}
    basin = (np.arange(len(x)) >= 37).astype(int)
    w = Passes(gpu, x, np.arange(len(x)), basin, [(0, 1, 0, 1)], counts, gaps._can_dip, gaps.SAME)
    assert w.balls(0, basin, (1, 0), {1: 1, 0: 0}, counts) is None
    assert w.end is None and w.data is not None


def test_invalidated_sides_and_memory_fallback(gpu, monkeypatch):
    from rheon._passes import Passes

    rng = np.random.default_rng(0)
    x = rng.normal(size=(2193, 10))
    x[:, :2] += 12*rng.normal(size=(7, 2))[np.arange(len(x))%7]
    p = project(x)
    ref = graph.Contacts.of(p.metric(), device='cuda')
    table = graph.Contacts.shared(p.metric(), device='cuda')
    old = gaps.groups(p, near=ref, device='cuda')
    assert old.leaves > 1 and table.packed is not None
    visits, query = [], Passes.balls

    def record(self, *args):
        result = query(self, *args)
        visits.append(result is not None)
        return result

    def check():
        visits.clear()
        new = gaps.groups(p, near=table, device='cuda')
        for k, array in vars(old).items():
            np.testing.assert_array_equal(array, getattr(new, k))

    monkeypatch.setattr(Passes, 'balls', record)
    check()
    assert any(visits) and not all(visits)

    def reject(self, start):
        raise gpu.cuda.memory.OutOfMemoryError(1, 1)

    monkeypatch.setattr(Passes, '_batch', reject)
    check()
    assert visits and not any(visits)
