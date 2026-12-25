"""Batched positive solves without squaring the scale of the right side.

Write the residual as a positive scalar times a unit vector. If the
new relative length is c, replace the old search direction p by
r_new / c + c p. Store a log column only once the residual bound is
below its rounding error. Every caller still checks the physical walk.
"""
from __future__ import annotations

from functools import lru_cache
from importlib.resources import files

import numpy as np

from .device import upload
from .geometry import EPS, rows_per_block


@lru_cache(None)
def _kernels():
    import cupy as cp

    source = files(__package__).joinpath("_positive.cu").read_text(encoding="utf-8")
    module = cp.RawModule(code=source, options=("--std=c++17", "--fmad=false"))
    return tuple(module.get_function(name) for name in ("move", "reduce_columns", "rescale", "advance"))


def _iterate(matrix, initial, tolerance, steps, logarithmic):
    from ._cosine import _workspace

    with _workspace(matrix.cp):
        return _recurrence(matrix, initial, tolerance, steps, logarithmic)


def _recurrence(matrix, initial, tolerance, steps, logarithmic):
    cp = matrix.cp
    n, m = initial.shape
    move, reduce, rescale, advance = _kernels()
    direction = upload(cp, initial)
    residual = direction.copy()
    image = cp.empty_like(direction)
    value = cp.zeros_like(direction)
    result = cp.full_like(direction, -np.inf)
    gain = cp.empty(m, cp.float64)
    length = cp.empty_like(gain)
    amplitude = cp.full_like(gain, float(not logarithmic))
    correction = cp.zeros_like(gain)
    active = cp.empty(m, cp.uint32)
    # One warp has 32 lanes; a block owns 256 rows across its eight warps.
    blocks = (n + 255) // 256
    partial = cp.empty((blocks, m), cp.float64)
    tile = 1 << (m - 1).bit_length()
    dims = np.int64(n), np.int32(m), np.int32(tile)
    mode = np.int32(logarithmic)
    product = (direction, image, residual, value, partial, gain, amplitude, *dims)
    update = (direction, residual, value, result, gain, length, amplitude, active, *dims)
    sums = [(partial, out, np.int64(blocks), np.int32(m), np.int32(norm))
            for norm, out in enumerate((gain, length))]
    amplitude_step = (amplitude, correction, length, np.int32(m), mode)
    for step in range(1, steps + 1):
        matrix.multiply(direction, image)
        for second in (0, 1):
            move((blocks,), (256,), (*product, np.int32(second), mode))
            reduce((m,), (256,), sums[second])
        active.fill(0)
        rescale((blocks,), (256,), (*update, np.float64(tolerance), np.int32(step == steps), mode))
        advance((1,), (32,), amplitude_step)
        live = active.get()
        if not live.any():
            break
    return result.get(), live == 0


def _panels(size, n):
    # The recurrence uses at most a warp of columns; each floating array
    # stays within one dense block, except where one column itself is larger.
    width = min(32, rows_per_block(n))
    for start in range(0, size, width):
        yield slice(start, min(start + width, size))


def solve(matrix, rhs, tolerance, steps):
    """Return the approximate solutions and which reached the requested precision."""
    n, m = rhs.shape
    out = np.zeros((n, m))
    ok = np.zeros(m, dtype=bool)
    for sl in _panels(m, n):
        scale = np.max(np.abs(rhs[:, sl]), axis=0)
        ok[sl] = scale == 0.
        keep = (scale > 0.) & np.isfinite(scale)
        if not keep.any() or steps < 1:
            continue
        idx = np.flatnonzero(keep) + sl.start
        u = rhs[:, idx] / scale[keep]
        length = np.sqrt(np.einsum("ij,ij->j", u, u))
        solution, converged = _iterate(matrix, np.ascontiguousarray(u / length, dtype=float),
                                       tolerance, steps, False)
        out[:, idx] = (solution * length) * scale[keep]
        ok[idx] = converged & np.isfinite(out[:, idx]).all(axis=0)
    return out, ok


def log_columns(matrix, index, gap):
    """Log of columns of the positive inverse, including unrepresentably small values."""
    poles = np.atleast_1d(np.asarray(index, dtype=np.int64))
    n = matrix.shape[0]
    out = np.empty((n, len(poles)))
    for sl in _panels(len(poles), n):
        count = sl.stop - sl.start
        rhs = np.zeros((n, count))
        rhs[poles[sl], np.arange(count)] = 1.
        solution, _ = _iterate(matrix, rhs, EPS * gap, n, True)
        solution[:, ~np.isfinite(solution).all(axis=0)] = np.nan
        out[:, sl] = solution
    return out if np.ndim(index) else out[:, 0]


def shifted(weight, degree, diagonal, scale, device):
    """Prepare the ordered shifted system without two host matrix copies.

    An obstruction to both direct layouts must be proved on the exact
    sparsity pattern first. The generated matrix has the same sorted
    columns as sparse subtraction, including the new diagonal.
    """
    from ._cosine import _workspace
    from .device import DeviceCSR, cuda_array
    from .solve import iterative_shift

    cp = cuda_array(device)
    if cp is None or not iterative_shift(weight):
        return None
    try:
        with _workspace(cp):
            inv = 1.0 / np.sqrt(degree)
            h = DeviceCSR(cp, weight)._normalize(inv, inv)
            return h._shift(diagonal, scale)
    except cp.cuda.memory.OutOfMemoryError:
        return None
