"""The planned geometry may supply counts, never decide a dip or a merge."""
from unittest.mock import patch

import numpy as np
import pytest

from rheon import _passes, gaps, graph
from rheon.geometry import project


@pytest.fixture
def gpu():
    cp = pytest.importorskip('cupy')
    if not cp.is_available() or cp.cuda.runtime.is_hip or int(cp.cuda.Device().compute_capability) < 80:
        pytest.skip('integer matrix instructions required')
    return cp


def measured(p, table):
    calls, passes = [], []
    original, posterior = gaps._Cells.look, gaps._dip

    def observe(self, *args, balls=None):
        before = len(calls)
        v = original(self, *args, balls=balls)
        passes.append((isinstance(balls, _passes.Measurements), len(calls)-before, v))
        return v

    def compare(a, b, n, s):
        x = posterior(a, b, n, s)
        calls.append((a.copy(), b.copy(), x.copy()))
        return x

    with patch.object(gaps._Cells, 'look', observe), patch.object(gaps, '_dip', compare):
        tree = gaps.groups(p, near=table, device='cuda')
    return tree, calls, passes


@pytest.mark.parametrize('kind', ['separate', 'mixed', 'tied'])
def test_full_slice_inputs(gpu, kind):
    rng = np.random.default_rng(0)
    n = 2193
    x = rng.normal(size=(n, 10))
    if kind == 'separate':
        x[:, :2] += 12*rng.normal(size=(7, 2))[np.arange(n) % 7]
    if kind == 'tied':
        x = np.round(x, 1)
    p = project(x)
    table = graph.Contacts.shared(p.metric(), device='cuda')
    assert table.packed is not None
    with patch.object(_passes, 'BLOCK_BYTES', 1 << 30):
        expected, calls, passes = measured(p, table)
    # Enough room for all ballots of one pass. Force several batches.
    with gpu.cuda.Stream(non_blocking=True), patch.object(_passes, 'BLOCK_BYTES', 2*n*8):
        actual, checks, attempts = measured(p, table)
    assert not any(row[0] for row in passes)
    assert any(row[0] for row in attempts)
    if kind == 'separate':
        assert actual.leaves > 1
        assert any(ok and total == 2 for ok, total, _ in attempts)
        assert not all(row[0] for row in attempts)
    assert [row[1:] for row in attempts] == [row[1:] for row in passes]
    for a, b in zip(checks, calls, strict=True):
        for u, v in zip(a, b, strict=True):
            np.testing.assert_array_equal(u, v)
    for k, v in vars(expected).items():
        np.testing.assert_array_equal(getattr(actual, k), v)


def _one(cp, x):
    n = len(x)
    group = np.where(np.arange(n) < n//3, 0, n//3)
    sides = (n//3, 0)
    counts = {0: n//3, n//3: n-n//3}
    peaks = {v: v for v in counts}
    k = (n-1).bit_length()
    with patch.object(_passes, 'BLOCK_BYTES', 2*n*8):
        passes = _passes.Passes(cp, x, np.arange(n), group, [(2, n-1, *sides)], counts,
                                gaps._can_dip, gaps.SAME, slices=(k, gaps._axis))
        assert passes.slices is not None
        before = passes.balls(0, group, sides, peaks, counts)
        assert passes.balls(0, group, sides[::-1], peaks, counts) is None
        return before


@pytest.mark.parametrize('d', [5, 37, 128])
@pytest.mark.parametrize('exp', [0, 98, -98])
def test_current_stream_counts(gpu, d, exp):
    x = np.random.default_rng(853).normal(size=(911, d))*2.**exp
    n = len(x)
    with gpu.cuda.Stream(non_blocking=True):
        result = _one(gpu, np.asfortranarray(x))
    assert isinstance(result, _passes.Measurements)
    group = np.where(np.arange(n) < n//3, 0, n//3)
    cells = gaps._Cells(x, np.ones(d), group)
    args = 2, n-1, (n-1).bit_length(), (n//3, 0), n//3, {0: 0, n//3: n//3}
    values = []
    original = gaps._dip

    def record(a, b, total, small):
        values.append((a.copy(), b.copy()))
        return original(a, b, total, small)

    with patch.object(gaps, '_dip', record):
        expected = cells.look(*args, balls=result.balls())
    np.testing.assert_array_equal(result.few, values[0][0])
    np.testing.assert_array_equal(np.maximum(result.most, 0), values[0][1])
    assert cells.look(*args, balls=result) == expected
    assert cells.look(*args, balls=result) == expected


@pytest.mark.parametrize('failure', ['allocation', 'eigen', 'boundary', 'range'])
def test_recompute_from_ballots(gpu, monkeypatch, failure):
    from rheon import _slices

    x = np.random.default_rng(853).normal(size=(911, 9))
    if failure == 'boundary':
        x[:] = 0.
    elif failure == 'range':
        x *= 2.**-399
    else:
        def unavailable(*args):
            if failure == 'allocation':
                raise gpu.cuda.memory.OutOfMemoryError(1, 1)
            raise np.linalg.LinAlgError
        monkeypatch.setattr(_slices, 'measure', unavailable)
    result = _one(gpu, x)
    if failure == 'boundary':
        assert result is None
    else:
        assert type(result) is tuple
        radius, ball, lower = result
        group = np.where(np.arange(len(x)) < len(x)//3, 0, len(x)//3)
        cells = gaps._Cells(x, np.ones(x.shape[1]), group)
        point = (x[2]+x[-1])/2
        assert radius == cells.reach(point, 2*(len(x)//3), (0, len(x)//3))
        np.testing.assert_array_equal(ball, cells.within(point, radius))
        expected = cells.within(x[len(x)//3], radius)
        np.testing.assert_array_equal(lower, expected[group[expected] == len(x)//3])
