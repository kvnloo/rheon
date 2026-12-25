"""Box pruning and certified radius shortlists for CUDA self-search.

Boxes are only for exclusion: each query is compared to every other visit
unless a lower distance bound puts it beyond k known candidates.  The
returned distances are direct double-precision sums of squared differences
in the original coordinates.  Equal-distance choices are arbitrary here;
the contact law expands a tied final shell independently of this search.
"""

import math

import numpy as np
import torch
import triton
import triton.language as tl

from .geometry import BLOCK_BYTES


# Kernel layout only. A warp issues coalesced loads at each coordinate.
_TILE = 128


@triton.jit
def _boxes(X, Low, High, Cut, Leaves, Count, n, m, d, WIDTH: tl.constexpr):
    i = tl.program_id(0)
    j = tl.arange(0, WIDTH)
    valid = j < m
    limit = tl.load(Cut + i)
    sq = tl.full((WIDTH,), 0., tl.float64)
    for axis in range(d):
        x = tl.load(X + axis * n + i)
        lo = tl.load(Low + axis * m + j, valid, 0.)
        hi = tl.load(High + axis * m + j, valid, 0.)
        delta = tl.maximum(tl.maximum(lo - x, x - hi), 0.)
        sq += delta * delta
    keep = (sq <= limit) & valid
    where = tl.cumsum(keep.to(tl.int32), 0) - 1
    tl.store(Leaves + i * m + where, j, keep)
    tl.store(Count + i, tl.sum(keep.to(tl.int32), axis=0))


@triton.jit
def _survey(X, Rows, Leaves, Count, Offset, Cost, n, m, d, width, tiles,
            TILE: tl.constexpr):
    block = tl.program_id(0)
    i, segment = block // tiles, block % tiles
    row = tl.load(Rows + i)
    t = segment // (width // TILE)
    slot = segment % (width // TILE) * TILE + tl.arange(0, TILE)
    valid = t < tl.load(Count + row)
    leaf = tl.load(Leaves + row * m + t, valid, 0)
    j = tl.load(Offset + leaf) + slot
    use = valid & (j < tl.load(Offset + leaf + 1)) & (j != row)
    sq = tl.full((TILE,), 0., tl.float32)
    for axis in range(d):
        x = tl.load(X + axis * n + row)
        delta = x - tl.load(X + axis * n + j, use, 0.)
        sq += delta * delta
    tl.store(Cost + block * TILE + tl.arange(0, TILE), tl.where(use, sq, float('inf')))


@triton.jit
def _exact(X, Rows, Leaves, Count, Offset, Slots, D2, Index, n, m, d,
           width, tiles, stride, size, TILE: tl.constexpr):
    block = tl.program_id(0)
    i = block // tiles
    row = tl.load(Rows + i)
    p = block % tiles * TILE + tl.arange(0, TILE)
    active = p < size
    slot = tl.load(Slots + i * stride + p, active, 0).to(tl.int32)
    t, within = slot // width, slot % width
    valid = active & (t < tl.load(Count + row))
    leaf = tl.load(Leaves + row * m + t, valid, 0)
    j = tl.load(Offset + leaf) + within
    use = valid & (j < tl.load(Offset + leaf + 1)) & (j != row)
    sq = tl.full((TILE,), 0., tl.float64)
    for axis in range(d):
        x = tl.load(X + axis * n + row)
        delta = x - tl.load(X + axis * n + j, use, 0.)
        sq += delta * delta
    tl.store(D2 + i * size + p, tl.where(use, sq, float('inf')), active)
    tl.store(Index + i * size + p, tl.where(use, j, 0), active)


def _partition(x, k):
    """Each leaf supplies at least k candidates for each of its rows."""
    n = len(x)
    minimum = max(k + 1, math.isqrt(n - 1) + 1)
    leaves = []

    def visit(rows):
        size = len(rows)
        if size < 2 * minimum:
            leaves.append(rows)
            return
        span = np.ptp(x[rows], axis=0)
        cut = size // 2
        order = np.argpartition(x[rows, span.argmax()], cut)
        visit(rows[order[:cut]])
        visit(rows[order[cut:]])

    visit(np.arange(n, dtype=np.int32))
    sizes = np.array(list(map(len, leaves)), dtype=np.int32)
    offsets = np.zeros(len(leaves) + 1, dtype=np.int32)
    np.cumsum(sizes, out=offsets[1:])
    return np.concatenate(leaves), sizes, offsets


def _device(x):
    return torch.as_tensor(np.ascontiguousarray(x), device='cuda')


def _empty(shape, dtype=torch.int32):
    return torch.empty(shape, device='cuda', dtype=dtype)


def _bounds(d, exponent):
    """Convert a computed single-precision radius into an interval.

    Scaling by 2**(-exponent) bounds each coordinate by 1. Casting both
    endpoints costs at most twice a unit times sqrt(d) in distance. Each
    squared difference accumulates at most d+3 rounded operations on its
    path through the direct sum. Use a full epsilon, not half, in gamma
    to cover both conversion back to length and comparison with the
    original double-precision sum. Charge underflow as absolute error in
    squared units, including devices flushing subnormals. Outside this
    exponent range even a single significant bit of the largest value
    could square to a subnormal, or a sum of d squares could overflow.
    """
    f = np.finfo(np.float32)
    g = (d + 4) * float(f.eps)
    wide = np.finfo(np.float64)
    if (2 * g >= 1 or 2 * exponent + d.bit_length() + 2 >= wide.maxexp
            or 2 * (exponent - wide.nmant - 1) <= wide.minexp):
        return None
    error = 2 * float(f.eps) * math.sqrt(d) + math.sqrt(4 * d * float(f.tiny))
    return g / (1 - g), error


def _workspace(n, d, k, m, width):
    """Storage in candidate slots, or zero for the original dense search."""
    # Use signed 32-bit offsets inside each launch. Resident arrays:
    # coordinates, box endpoints, leaf numbers, final pairs and row vectors.
    max_index = np.iinfo(np.int32).max
    if max(n * d, n * m, n * k, 2 * m * width) >= max_index:
        return 0
    resident = n * (20*d + 4*m + 12*k + 128) + 16 * m * d
    free = torch.cuda.mem_get_info()[0] - resident
    # Two copies of the probe on compaction, provisional keys and positions,
    # exact pairs and sorted pairs, gathers, and sort scratch. Keep half
    # of the rest for allocator overhead and external users of this device.
    capacity = min(BLOCK_BYTES, free // (2 * 96))
    return capacity if capacity >= 2 * m * width else 0


@torch.no_grad()
def _search(x, k, exponent, bounds):
    n, d = x.shape
    order, sizes, offsets = _partition(x, k)
    m = len(sizes)
    width = triton.cdiv(int(sizes.max()), _TILE) * _TILE
    workspace = _workspace(n, d, k, m, width)
    if not workspace:
        return None
    original = _device(x[order].T)
    points = np.ldexp(x[order], -exponent)
    low = _device(np.minimum.reduceat(points, offsets[:-1], axis=0).T)
    high = _device(np.maximum.reduceat(points, offsets[:-1], axis=0).T)
    scaled = _device(points.T)
    survey = scaled.float()
    names = _device(order)
    offset = _device(offsets)
    rows = _device(np.arange(n, dtype=np.int32))
    ids = _device(np.repeat(np.arange(m, dtype=np.int32), sizes))
    ones = torch.ones(n, device='cuda', dtype=torch.int32)
    upper = _empty(n, torch.float64)
    gamma, error = bounds

    def probe(index, leaves, count, stride, slots):
        shape = (len(index), slots * width)
        tiles = shape[1] // _TILE
        cost = _empty(shape, torch.float32)
        _survey[(len(index)*tiles,)](survey, index, leaves, count, offset, cost,
                                     n, stride, d, width, tiles, _TILE,
                                     enable_fp_fusion=False)
        return cost

    # Only an upper bound is needed from the source's own leaf.
    step = workspace // width
    for start in range(0, n, step):
        sl = slice(start, start + step)
        local = probe(rows[sl], ids, ones, 1, 1)
        cutoff = torch.topk(local, k, dim=1, largest=False).values[:, -1].double()
        del local
        upper[sl] = (torch.sqrt(cutoff) * (1 + gamma) + error)**2
    leaves, count = _empty((n, m)), _empty(n)
    _boxes[(n,)](scaled, low, high, upper, leaves, count, n, m, d,
                 triton.next_power_of_2(m), enable_fp_fusion=False)
    numbers = count.cpu().numpy()
    if np.any(numbers <= 0):
        raise ArithmeticError("The source box cannot be excluded")
    # In high dimensions where axis-aligned boxes do not prune, cuBLAS GEMM screening is much faster.
    if m > 4 and float(numbers.mean()) > 0.25 * m:
        return None
    del scaled, ids, ones, points
    indices = _empty((n, k))
    distances = _empty((n, k), torch.float64)

    # Group rows only for storage; a row's result never uses its group.
    slots = 1
    while slots < 2 * m:
        chosen = np.flatnonzero((numbers > slots // 2) & (numbers <= slots))
        width_all = slots * width
        step = workspace // width_all
        for start in range(0, len(chosen), step):
            batch = _device(chosen[start:start + step].astype(np.int32))
            cost = probe(batch, leaves, count, m, slots)
            # A square-root overshoot is scratch space, not a neighbor cap.
            keep = min(k + math.isqrt(k) + 1, width_all)
            while True:
                span = min(keep + 1, width_all)
                values, pos = torch.topk(cost, span, dim=1, largest=False)
                if keep == width_all:
                    uncertain = _empty(0, torch.int64)
                else:
                    # The first omitted radius bounds *all* omitted values.
                    hi = torch.sqrt(values[:, k-1].double()) * (1 + gamma) + error
                    lo = torch.sqrt(values[:, keep].double()) * (1 - gamma) - error
                    uncertain = torch.nonzero(lo <= hi).view(-1)
                shape = (len(batch), keep)
                sq, loc = _empty(shape, torch.float64), _empty(shape)
                tiles = triton.cdiv(keep, _TILE)
                _exact[(len(batch)*tiles,)](original, batch, leaves, count,
                                            offset, pos, sq, loc, n, m, d,
                                            width, tiles, pos.stride(0), keep,
                                            _TILE, enable_fp_fusion=False)
                best, rank = torch.topk(sq, k, dim=1, largest=False)
                rows_out = names[batch]
                indices[rows_out] = names[torch.gather(loc, 1, rank)]
                distances[rows_out] = best
                del values, pos, sq, loc, best, rank
                if not len(uncertain):
                    break
                # Overwrite *every* provisional answer without a certificate.
                batch, cost = batch[uncertain], cost[uncertain]
                keep = min(width_all, 2 * keep)
            del cost
        slots *= 2
    return indices.cpu().numpy(), distances.cpu().numpy()


def search(x, k, leave_out):
    """Exact self-search, or None to use the original double search."""
    n, d = x.shape
    if (not d or n * d >= np.iinfo(np.int32).max
            or n * k >= np.iinfo(np.int32).max):
        return None
    x = np.asarray(x, dtype=np.float64)
    exponent = int(np.frexp(np.max(abs(x)))[1])
    bounds = _bounds(d, exponent)
    if bounds is None:
        return None
    count = k if leave_out else k - 1
    if count:
        result = _search(x, count, exponent, bounds)
        if result is None or leave_out:
            return result
        index, sq = result
        return np.c_[np.arange(n, dtype=np.int32), index], np.c_[np.zeros(n), sq]
    return np.arange(n, dtype=np.int32)[:, None], np.zeros((n, 1))
