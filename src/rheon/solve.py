"""Memory-accounted sparse factorizations for positive elliptic systems."""
from __future__ import annotations

import numpy as np
from scipy.linalg import cholesky_banded, cho_solve_banded
from scipy.sparse.csgraph import reverse_cuthill_mckee
from scipy.sparse.linalg import splu

from .geometry import BLOCK_BYTES, blocks


def symbolic_size(ordered, limit):
    """Count one Cholesky triangle, including diagonal entries.

    Each lower neighbor of row i contributes itself and its ancestors in
    the partial elimination tree. The first row reaching a column becomes
    its parent. Mark each path so an ancestor is counted at most once per
    row. Stop as soon as even the partial factor exceeds the budget.
    """
    n = ordered.shape[0]
    parent, seen = [-1] * n, [-1] * n
    total = n
    for i, (start, end) in enumerate(zip(ordered.indptr, ordered.indptr[1:])):
        for j in ordered.indices[start:end].tolist():
            while j < i and seen[j] != i:
                seen[j] = i
                total += 1
                if parent[j] == -1:
                    parent[j] = i
                j = parent[j]
        if total > limit:
            return total
    return total


class BandSolve:
    """One triangle, contiguous along the band below the diagonal."""

    def __init__(self, ordered, width):
        n = ordered.shape[0]
        ab = np.zeros((width, n), order="F")
        for sl in blocks(n, width, item_bytes=24):
            rows = ordered[sl]
            i = sl.start + np.repeat(np.arange(rows.shape[0]), np.diff(rows.indptr))
            j = rows.indices
            keep = i >= j
            ab[(i - j)[keep], j[keep]] = rows.data[keep]
        self.factor = cholesky_banded(ab, lower=True, overwrite_ab=True, check_finite=False)

    def solve(self, b):
        return cho_solve_banded((self.factor, True), b, overwrite_b=True, check_finite=False)


class ProfileSolve:
    def __init__(self, lu, order):
        self.lu = lu
        self.order = order

    def solve(self, target):
        solved = self.lu.solve(target[self.order])
        out = np.empty_like(solved)
        out[self.order] = solved
        return out


def _exceeds_band(matrix, width):
    """Prove that no symmetric ordering can have this narrow a band.

    With b diagonals per triangle, each reciprocal edge spans at most
    b-1 positions. In two steps a site can reach at most 4*(b-1)+1
    positions, including itself. Try a site with the most stored edges.
    Count only verified reciprocal entries, including explicit zeros as
    in the profile calculation. An inconclusive proof leaves the full
    ordering and both original storage tests to decide.
    """
    n = matrix.shape[0]
    reach = width - 1
    if reach < 0:
        return True
    if n <= 2*reach + 1 or matrix.shape[1] != n or not matrix.has_canonical_format:
        return False
    ptr, col = matrix.indptr, matrix.indices
    seed = int(np.argmax(np.diff(ptr)))
    seen = {seed}

    def add(i, limit):
        for k in range(ptr[i], ptr[i+1]):
            j = int(col[k])
            if j in seen:
                continue
            row = col[ptr[j]:ptr[j+1]]
            at = row.searchsorted(i)
            if at < len(row) and row[at] == i:
                seen.add(j)
                if len(seen) > limit:
                    return True
        return False

    if add(seed, 2*reach + 1):
        return True
    if n > 4*reach + 1:
        for i in tuple(seen):
            if i != seed and add(i, 4*reach + 1):
                return True
    return False


def positive_factor(matrix, budget=None):
    """Factor a symmetric positive definite system within its layout budget.

    After a symmetric ordering, elimination without pivots cannot fill a
    row to the left of its first entry. Count both triangular envelopes,
    and reserve one index and one scalar per entry. The estimate concerns
    stored factor entries, not the peak memory of the entire process.
    Permit at least one work block, or the uncompressed input storage
    when no other bound is given. A band can store a single triangle
    without explicit column indices, including all internal zeros.
    """
    matrix = matrix.tocsr()
    m = matrix.shape[0]
    bytes_per = matrix.indices.dtype.itemsize + matrix.data.dtype.itemsize
    stored = matrix.nnz * bytes_per + matrix.indptr.nbytes
    if budget is None:
        budget = max(BLOCK_BYTES, stored)
    capacity = budget
    budget -= 2 * (m + 1) * matrix.indptr.dtype.itemsize
    if not m:
        return None
    # Do not permute two full copies only to reject both layouts.
    if matrix.nnz * bytes_per > budget:
        widest = capacity // (m * np.dtype(float).itemsize)
        if widest <= 1 or _exceeds_band(matrix, widest):
            return None
    order = reverse_cuthill_mckee(matrix, symmetric_mode=True)
    ordered = matrix[order][:, order].tocsr()
    left = np.minimum.reduceat(ordered.indices, ordered.indptr[:-1])
    profile = np.arange(m) + 1 - left
    skyline = profile.sum()
    # Compare a single band to both sparse triangular envelopes. The
    # decision is about storage; no entries of the operator are dropped.
    width = int(profile.max())
    # With no off-diagonal, division is exact for dyadic factors;
    # two square-root solves would lose that property.
    band = m * width * np.dtype(float).itemsize
    if width > 1 and band <= min(capacity, 2 * skyline * bytes_per):
        try:
            return ProfileSolve(BandSolve(ordered, width), order)
        except np.linalg.LinAlgError:
            # Use the sparse factorization for a poorly scaled pivot.
            pass
    if matrix.nnz * bytes_per > budget:
        return None
    limit = budget // (2 * bytes_per)
    if skyline > limit and symbolic_size(ordered, limit) > limit:
        return None
    lu = splu(ordered.tocsc(), permc_spec="NATURAL", diag_pivot_thresh=0,
              options={"SymmetricMode": True})
    return ProfileSolve(lu, order)


def iterative_shift(weight):
    """Prove neither layout fits after adding a nonzero diagonal.

    The graph must be canonical. The caller also checks that no existing
    entry vanishes and that the diagonal is new, so its insertion adds
    exactly n values and n indices, never changing the neighbor spans.
    """
    n = weight.shape[0]
    length = weight.nnz + n
    if (not n or weight.shape[1] != n or length >= 1 << 31 or
            weight.indices.dtype != np.int32 or weight.indptr.dtype != np.int32 or
            weight.dtype != np.float64 or not weight.has_canonical_format):
        return False
    entries = length * (weight.indices.itemsize + weight.dtype.itemsize)
    capacity = max(BLOCK_BYTES, entries + weight.indptr.nbytes)
    if entries <= capacity - 2 * weight.indptr.nbytes:
        return False
    widest = capacity // (n * np.dtype(float).itemsize)
    return _exceeds_band(weight, widest)
