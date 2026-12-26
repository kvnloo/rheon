"""Exact candidate balls for a batch of density passes.

If every pass joins its sides, each side is a subtree of one binary
merge tree. A depth-first numbering makes those subtrees consecutive
intervals. If a dip actually keeps two sides apart, later sides can
only *lose* cells relative to this plan. Use a ball only after checking
its two component identities, sizes and peaks. Containment and equality
of sizes prove equality of memberships. An invalidated plan simply
leaves the query to the spatial index.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache, partial
from typing import Callable
from importlib.resources import files

import numpy as np

from ._cosine import _workspace
from .device import upload
from .geometry import BLOCK_BYTES, blocks, squared_norm


@lru_cache(None)
def _module():
    import cupy as cp

    code = files(__package__).joinpath('_passes.cu').read_text(encoding='utf-8')
    return cp.RawModule(code=code, options=('--std=c++17', '--fmad=false'))


def _layout(rank, basin, found, counts):
    """Return the leaf containing each cell and the subtrees at each pass."""
    roots = list(counts)
    size = counts.copy()
    parent = {u: u for u in roots}
    peak = parent.copy()
    node = {u: i for i, u in enumerate(roots)}
    m = len(roots)
    tree = np.empty((m-1, 2), np.int32)
    plan = np.empty((m-1, 8), np.int32)

    def find(u):
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    for r, (i, j, a, b) in enumerate(found):
        low, high = find(a), find(b)
        if rank[peak[low]] < rank[peak[high]]:
            low, high = high, low
        tree[r] = node[low], node[high]
        plan[r] = (i, j, low, high, peak[low], peak[high], size[low], size[high])
        less, more = sorted((low, high), key=size.get)
        parent[less] = more
        size[more] += size[less]
        peak[more] = peak[high]
        node[more] = m+r

    # Postorder computes the interval of each node. Use a stack since
    # the tree can be a chain, with one new basin at each pass.
    first = np.empty(2*m-1, np.int32)
    last = np.empty_like(first)
    stack, leaf = [2*m-2], 0
    while stack:
        p = stack.pop()
        if p < m:
            first[p], last[p] = leaf, leaf+1
            leaf += 1
        else:
            a, b = tree[p-m]
            stack.extend((b, a))
    for p, (a, b) in enumerate(tree, m):
        first[p], last[p] = first[a], last[b]
    lower, upper = tree.T
    wanted = 2*np.min(plan[:, 6:8], axis=1)
    limits = np.column_stack((first[lower], first[upper], last[upper], wanted))
    key = np.empty(len(basin), np.int32)
    key[roots] = first[:m]
    return key[basin], plan, limits


def _distance(x, index, point):
    # Keep exactly the feature reduction used by the spatial index.
    result = np.empty(len(index))
    for sl in blocks(len(index), x.shape[1]):
        result[sl] = squared_norm(x[index[sl]] - point)
    return result


def _within(index, dist, cut):
    # Ballots are in increasing site order, so this is the same order
    # as sorting by (distance, site).
    keep = dist <= cut
    return index[keep][np.argsort(dist[keep], kind='stable')].astype(np.int64, copy=False)


def _balls(x, piece, point, peak, sides, count, same, candidates):
    at, low = candidates
    distance = _distance(x, at, point)
    group = piece[at]
    own = distance[(group == sides[0]) | (group == sides[1])]
    if len(own) < count:
        raise ArithmeticError('Incomplete pass candidates')
    if len(own) > count:
        own.partition((count-1, count))
        if own[count]*same <= own[count-1]:
            # At an unresolved rank let the spatial index choose the
            # very same sequence as in a single query.
            return None
    else:
        own.partition(count-1)
    if own[count-1] < np.finfo(float).tiny:
        return None
    squared = own[count-1]/same
    return squared, _within(at, distance, squared), _within(low, _distance(x, low, peak), squared)


@dataclass
class Measurements:
    """First-peak counts plus the full query if the second peak is needed."""

    few: np.ndarray
    most: np.ndarray
    balls: Callable[[], tuple | None]


class Passes:
    """Keep only the current batch of ballot words or compact site lists."""

    def __init__(self, cp, x, rank, basin, found, counts, check, same, *, slices=None):
        self.cp, self.x, self.same = cp, x, same
        self.label, plan, limits = _layout(rank, basin, found, counts)
        wanted = check(limits[:, 3]//2, len(basin))
        self.index = np.where(wanted, np.cumsum(wanted)-1, -1)
        self.plan, self.limits = plan[wanted], limits[wanted]
        # Two 32-bit ballots per 32 cells, or 32768 32-bit bin counts.
        # Both the total number of sites and the scan fit signed offsets.
        self.words = (len(x)+31)//32
        self.width = max(1, BLOCK_BYTES//(4*max(32768, 2*self.words)))
        self.start, self.data, self.end = -self.width, None, None
        # Amortize the window kernels only if the planned side coordinates
        # themselves span more than one host block. The compact contact
        # format bounds the feature count and the signed device offsets.
        work = int(self.limits[:, 3].sum()) * x.shape[1] * x.itemsize
        self.slices = slices if work > BLOCK_BYTES else None
        self.image, self.measurements = None, None

    def _batch(self, start):
        cp = self.cp
        n, d = self.x.shape
        rows = self.plan[start:start+self.width]
        m, w = len(rows), self.words
        if self.image is None:
            source = upload(cp, self.x.T)
            labels = upload(cp, self.label, np.int32)
            if self.slices is not None:
                self.image = source, labels
        else:
            source, labels = self.image
        points = upload(cp, (self.x[rows[:, 0]] + self.x[rows[:, 1]])/2)
        peaks = upload(cp, self.x[rows[:, 4]])
        limits = upload(cp, self.limits[start:start+m], np.int32)
        hist = cp.zeros((m, 32768), cp.int32)
        cut = cp.full(m, cp.inf, cp.float64)
        shape = tuple(map(np.int32, (n, d, m)))
        grid = ((n+127)//128, (m+3)//4)
        run = _module().get_function
        run('bins')(grid, (128,), (source, labels, points, limits, hist, *shape))
        # The spatial query expands the squared radius by 1/same.
        # Expand once more: with <=128 coordinates the two FP64 sums
        # differ by much less than sqrt(eps) in relative error, and
        # any ambiguous next rank must be included in the replay.
        run('cut')((m,), (1024,), (hist, cut, limits, np.float64(1./self.same**2)))
        del hist
        take = cp.empty((2*m, w), cp.uint32)
        length = cp.empty((2*m, w), cp.int32)
        run('select_sites')(grid, (128,), (
            source, labels, points, peaks, limits, cut, take, length, *shape, np.int32(w)))
        end = cp.cumsum(length.ravel(), dtype=cp.int32)
        offsets = end[w-1::w].get()
        del length
        counts = None
        measure = self.slices is not None and 0 < offsets[-1] <= BLOCK_BYTES//8
        if not measure and offsets[-1] >= take.size:
            return take.get(), None, None
        out = cp.empty(int(offsets[-1]), cp.int32)
        run('gather')(((take.size+127)//128,), (128,), (
            take, end, out, np.int32(w), np.int32(take.size)))
        del take, end
        if measure:
            from . import _slices

            try:
                counts = _slices.measure(cp, self.x, source, labels, out, offsets, points,
                                         peaks, limits, self.same, rows, *self.slices)
            except (cp.cuda.memory.OutOfMemoryError, np.linalg.LinAlgError):
                # Discard only the speculative calculation. The original
                # ballots are complete and can still be used as is.
                pass
        return out.get(), np.r_[0, offsets], counts

    def _sites(self, row):
        if self.end is None:
            bits = self.data[row].astype('<u4', copy=False).view(np.uint8)
            return np.flatnonzero(np.unpackbits(bits, bitorder='little'))
        return self.data[self.end[row]:self.end[row+1]]

    def balls(self, step, piece, sides, peaks, counts):
        r = int(self.index[step])
        if r < 0:
            return None
        i, j, a, b, low, high, size_a, size_b = self.plan[r]
        if ((a, b) != sides or low != peaks[a] or high != peaks[b] or
                size_a != counts[a] or size_b != counts[b]):
            return None
        if not self.start <= r < self.start + self.width:
            try:
                with _workspace(self.cp):
                    self.data, self.end, self.measurements = self._batch(r)
            except self.cp.cuda.memory.OutOfMemoryError:
                return None
            self.start = r
        row = 2*(r-self.start)
        candidates = self._sites(row), self._sites(row+1)
        point = (self.x[i]+self.x[j])/2
        args = self.x, piece, point, self.x[low], sides, 2*min(size_a, size_b), self.same, candidates
        if self.measurements is not None:
            data = self.measurements[r-self.start]
            measured = data[data[:, 0] >= 0]
            if len(measured):
                return Measurements(measured[:, 0].astype(np.int64), measured[:, 1].astype(float), partial(_balls, *args))
        return _balls(*args)
