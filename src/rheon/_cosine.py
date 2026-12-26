"""Canonical coordinates for two tall rank-cosine matrices.

For C = cos(phase * order) in either chart, centering and whitening
with its Gram matrix gives another orthonormal basis of the same
columns. The SVD of the cross product fixes the paired bases, just
as for the original two tall SVDs. Keep the two phases and the small
maps only, not the two tall matrices. Use the original factorization
when rank, the inverse boundary or the paired directions are in doubt.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import math

import numpy as np
from scipy.linalg import solve_triangular

from .device import upload
from .geometry import EPS, blocks, midrank


_LIVE_POOLS: list = []


def _release_unused():
    """Free cached blocks without losing pools that still own live arrays."""
    if _LIVE_POOLS:
        alive = []
        for prev in _LIVE_POOLS:
            prev.free_all_blocks()
            if prev.used_bytes() > 0:
                alive.append(prev)
        _LIVE_POOLS[:] = alive


@contextmanager
def _workspace(cp):
    _release_unused()
    pool = cp.cuda.MemoryPool()
    try:
        with cp.cuda.using_allocator(pool.malloc):
            yield pool
    finally:
        pool.free_all_blocks()
        if pool.used_bytes() > 0:
            _LIVE_POOLS.append(pool)


def _cosines(cp, phase, order):
    x = phase[:, :, None] * order
    cp.cos(x, out=x)
    return x.reshape(len(phase), -1)


def _moments(cp, phase, d):
    n, p = len(phase), 2*d + 1
    # A dot product of length b, then a sum over ceil(n/b) blocks.
    # The sum of these lengths is smallest at sqrt(n).
    height = min(math.isqrt(n), next(blocks(n, p)).stop)
    rows = (n + height - 1) // height
    with _workspace(cp):
        source, order = upload(cp, phase), upload(cp, np.arange(1, d+1))
        panel = cp.ones((height, p), dtype=cp.float64)
        result = cp.zeros((p, p), dtype=cp.float64)
        for j in range(0, n, height):
            z = source[j:j+height]
            part = panel[:len(z)]
            part[:, :-1] = _cosines(cp, z, order)
            result += part.T @ part
        gram = result.get()
    # Every entry of the raw matrix is bounded by one. Include a
    # correctly rounded product and the error of both device cosines.
    unit = (height + rows + 1 + 2*2) * EPS
    error = p * n * unit / (1 - unit)
    return (gram + gram.T) / 2, error


@dataclass
class Coordinates:
    phase: np.ndarray
    maps: tuple
    paired: np.ndarray
    cp: object

    def panels(self):
        """Materialize the paired columns in their original order."""
        cp, n = self.cp, len(self.phase)
        for j, transform in enumerate(self.maps):
            d = len(transform) - 1
            for columns in blocks(transform.shape[1], n):
                width = columns.stop - columns.start
                output = np.empty((n, width))
                with _workspace(cp):
                    order = upload(cp, np.arange(1, d+1))
                    affine = upload(cp, transform[:, columns])
                    for sl in blocks(n, d + width):
                        x = _cosines(cp, upload(cp, self.phase[sl, j:j+1]), order)
                        output[sl] = (x @ affine[:-1] + affine[-1]).get()
                        del x
                    del order, affine
                yield output


def _maps(gram, n, d, floor, error):
    # Symmetric spectral error in the centered Gram matrix. A raw
    # rank-one mean correction has norm at most 2*d*n; allow both
    # errors in the column sums and the two rounding operations.
    mean = gram[:-1, -1] / n
    scatter = gram[:-1, :-1] - n * np.outer(mean, mean)
    unit = (4 * error / (n * (2*d+1)) + (2*d+2) * EPS)
    if unit >= 1:
        return None
    delta = n * (2*d + 1) * unit / (1 - unit)
    a, b = scatter[:d, :d], scatter[d:, d:]
    for matrix in (a, b):
        eig = np.linalg.eigvalsh(matrix)
        if eig[0] - delta <= (n * EPS)**2 * (eig[-1] + delta):
            return None
    # Full rank in both original charts. Only small matrices remain.
    x, y = (solve_triangular(np.linalg.cholesky(w).T, np.eye(d)) for w in (a, b))
    l, s, r = np.linalg.svd(y.T @ scatter[d:, :d] @ x, full_matrices=False)
    left, right = x @ r.T, y @ l
    maps = np.zeros((2*d + 1, 2*d))
    maps[:d, :d] = left
    maps[d:2*d, d:] = right
    maps[-1] = -mean @ maps[:-1]
    # Check the actual whitening and the diagonal cross product. If
    # this Gram defect is eta, either chart has singular values between
    # sqrt(1-eta) and sqrt(1+eta). Polar normalization perturbs the
    # paired singular values by at most 2*eta/(1-eta) in total.
    target = np.eye(2*d)
    target[:d, d:] = target[d:, :d] = np.diag(s)
    z = maps.T @ gram @ maps
    size = 2 * (2*d + 1) * EPS
    eta = (np.linalg.norm(z - target) + np.linalg.norm(maps)**2 *
           (error + np.linalg.norm(gram) * size / (1 - size)))
    if not eta < 1:
        return None
    margin = 2 * eta / (1 - eta)
    if (np.any(abs(s - floor) <= margin) or
            np.any(-np.diff(s[s > floor]) <= 2 * margin)):
        return None
    return (np.vstack((left, maps[-1, :d])), np.vstack((right, maps[-1, d:]))), s


def factor(cp, energy, d, uncertainty, floor):
    """The paired coordinates, or None to request the original SVD."""
    n = len(energy[0])
    if not all(np.ptp(z) for z in energy):
        return None
    phase = np.column_stack([(midrank(z, uncertainty, device="cuda") - .5) * (np.pi / n) for z in energy])
    try:
        gram, error = _moments(cp, phase, d)
        fitted = _maps(gram, n, d, floor, error)
    except (np.linalg.LinAlgError, cp.cuda.memory.OutOfMemoryError):
        return None
    if fitted is None:
        return None
    maps, values = fitted
    return Coordinates(phase, maps, values, cp)
