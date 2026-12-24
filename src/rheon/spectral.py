"""Leading modes of a symmetric transfer, retaining boundary multiplicities."""
from __future__ import annotations

from functools import cache, partial

import numpy as np
from scipy import sparse
from scipy.linalg import eigh
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import ArpackError, LinearOperator, eigsh

from .device import action as sparse_action
from .geometry import BLOCK_BYTES, EPS, blocks, squared_norm
from .graph import lifetime
from .solve import positive_factor


def _dense(h, stationary):
    a = h.toarray(order="F")
    if stationary is not None:
        a -= np.outer(stationary, stationary)
    e, u = eigh(a, driver="evd", overwrite_a=True, check_finite=False)
    return e[::-1], u[:, ::-1]


def _blocks(h, count, stationary, labels, device):
    """Eigenvectors of a direct sum, followed by one global deflation."""
    n = h.shape[0]
    precision = n * EPS
    perm = np.argsort(labels, kind="stable")
    groups = np.split(perm, np.cumsum(np.bincount(labels))[:-1])
    # Lowering a single eigenvalue can remove at most one leading mode.
    requested = count + int(stationary is not None)
    parts, spectrum = [], []
    for ix in groups:
        block = h[ix][:, ix].tocsr()
        values, vectors = leading(block, requested, device=device)
        parts.append((ix, vectors))
        spectrum.append(values)
    values = np.concatenate(spectrum)
    order = np.argsort(-values)
    e = values[order]
    needed = e >= e[requested - 1] - precision
    e = e[needed]
    dest = np.full(len(values), -1, dtype=int)
    dest[order[needed]] = np.arange(len(e))
    basis = np.zeros((n, len(e)))
    offset = 0
    for ix, block in parts:
        columns = dest[offset:offset + block.shape[1]]
        used = columns >= 0
        basis[np.ix_(ix, columns[used])] = block[:, used]
        offset += block.shape[1]
    if stationary is not None:
        # Reflect the stationary combination of component Perron vectors
        # onto a single basis vector. Its eigenvalue alone decreases by 1.
        value = stationary @ (h @ stationary)
        idx = np.flatnonzero(abs(e - value) <= precision)
        if len(idx):
            u = basis[:, idx].T @ stationary
            u[0] += np.copysign(np.linalg.norm(u), u[0])
            u /= np.linalg.norm(u)
            basis[:, idx] -= np.outer(2 * (basis[:, idx] @ u), u)
            # Near a second slow mode the computed stationary subspace
            # may be tilted by residual / gap. Substitution alone leaves
            # that tilt in the other modes. Reflect the entire basis so
            # its first Perron column lies on the exact stationary line.
            axis = basis[:, idx[0]]
            normal = axis + np.copysign(1., axis @ stationary) * stationary
            normal /= np.linalg.norm(normal)
            coeff = 2 * (normal @ basis)
            for sl in blocks(len(coeff), n):
                basis[:, sl] -= np.outer(normal, coeff[sl])
            basis[:, idx[0]] = stationary
            e[idx[0]] = value - 1.
            order = np.argsort(-e)
            e, basis = e[order], basis[:, order]
    return e, basis


def _lanczos(operator, count, offset):
    """Widen the restart basis on stagnation without changing the operator."""
    n = operator.shape[0]
    i = np.arange(1, n + 1, dtype=float)
    # A stationary or constant probe can annihilate the entire Krylov space.
    # Irrational turns on consecutive rows give a reproducible mixed probe.
    probe = np.sin(i * (i + offset))
    width = min(n, 1 + 2 * max(count, int(np.ceil(np.log(n)))))
    while True:
        try:
            # Widen once a restart sequence has traversed the ambient size.
            restarts = int(np.ceil(n / (width - count)))
            return eigsh(operator, k=count, which="LA", ncv=width,
                         v0=probe, maxiter=restarts)
        except ArpackError:
            if width == n:
                raise
            width = min(n, 2 * width)


def _resolvent(h):
    n = h.shape[0]
    time = lifetime(n)
    # A shift above [-1, 1] limits gain to the order of a length-n
    # reduction. Check the actual residual in the original coordinates.
    # Budget at most the contact working set or one dense work block,
    # and require the triangular pass to cost at most a conditioning
    # length of plain matrix-vector products.
    shift = 1.0 + 1.0 / n
    storage = h.data.nbytes + h.indices.nbytes
    budget = min(max(BLOCK_BYTES, 5 * storage), int(np.sqrt(time) * storage))
    factor = positive_factor(shift * sparse.eye(n, format="csr") - h, budget)
    return shift, factor


def spectrum(h, stationary=None, *, device="cpu"):
    """Successively wider requests on one fixed symmetric operator.

    Keep at most one factorization for the duration of this calculation.
    Each requested slice still gets an independent complement check.
    """
    cached = cache(partial(_resolvent, h))
    solve = partial(_slice, resolvent=cached, device=device)
    return partial(leading, h, stationary=stationary, solver=solve)


def _slice_with(h, count, stationary, *, factor=None, shift=1.0, device="cpu"):
    n = h.shape[0]
    z = normalizer = None
    if factor is not None and stationary is not None:
        z = factor.solve(stationary)
        normalizer = 1.0 + stationary @ z
    apply = sparse_action(h, device) if factor is None else None
    e = np.empty(0)
    basis = np.empty((n, 0))

    def action(x):
        if factor is None:
            y = apply @ x
            if stationary is not None:
                y -= stationary * (stationary @ x)
            if len(e):
                y -= basis @ ((2.0 + e) * (basis.T @ x))
        else:
            y = factor.solve(x)
            if stationary is not None:
                # Sherman-Morrison update of shift*I - H + vv^T.
                y -= z * ((z @ x) / normalizer)
            if len(e):
                y -= basis @ ((1.0 + 1.0 / (shift - e)) * (basis.T @ x))
        return y

    op = LinearOperator((n, n), matvec=action, dtype=float)

    def extract(size, offset):
        w, q = _lanczos(op, size, offset)
        if factor is not None:
            w = shift - 1.0 / w
        return w, q

    e, basis = extract(count, 0)
    e = e[::-1].copy()
    basis = np.ascontiguousarray(basis[:, ::-1])
    # Small residuals alone do not detect missed copies. Search for the
    # largest remaining mode after moving the current subspace below the
    # admissible spectrum. Augment until the next independent solve lies
    # below the requested boundary. This is a numerical check, not a proof.
    extra = 1
    while True:
        if 2 * (extra + len(e)) >= n:
            return _dense(h, stationary)
        w, q = extract(extra, len(e))
        selected = w >= e[count - 1] - n * EPS
        if not np.any(selected):
            return e, basis
        basis = np.column_stack((basis, q[:, selected]))
        basis, _ = np.linalg.qr(basis)
        gram = basis.T @ (h @ basis)
        if stationary is not None:
            p = stationary @ basis
            gram -= np.outer(p, p)
        w, u = np.linalg.eigh(gram)
        e = w[::-1].copy()
        basis = basis @ u[:, ::-1]
        extra *= 2


def _slice(h, count, stationary, *, resolvent=None, device="cpu"):
    n = h.shape[0]
    # Neither a full Krylov basis nor compressed storage exceeding the
    # original array can save memory over a dense symmetric decomposition.
    if 2 * count >= n or h.data.nbytes + h.indices.nbytes >= n*n*h.dtype.itemsize:
        return _dense(h, stationary)
    groups, labels = connected_components(h, directed=False)
    if groups > 1:
        return _blocks(h, count, stationary, labels, device)
    # Try direct sparse Lanczos first; construct the shift-invert resolvent
    # only if plain Lanczos stagnates or leaves a residual above n * EPS.
    try:
        e, basis = _slice_with(h, count, stationary, device=device)
        if len(e) == n:
            return e, basis
        keep = e >= e[count - 1] - n * EPS
        x = basis[:, keep]
        residual = h @ x - x * e[keep]
        if stationary is not None:
            residual -= np.outer(stationary, stationary @ x)
        if np.max(squared_norm(residual.T)) <= (n * EPS)**2:
            return e, basis
    except ArpackError:
        pass
    shift, factor = _resolvent(h) if resolvent is None else resolvent()
    if factor is None:
        return _slice_with(h, count, stationary, device=device)
    return _slice_with(h, count, stationary, factor=factor, shift=shift, device=device)


def leading(h, count, stationary=None, *, solver=None, device="cpu"):
    """Descending symmetric spectrum, optionally subtracting the stationary mode.

    Inspect accuracy on the original, unshifted eigenproblem. On a cut
    through a multiple eigenvalue, return an entire numerical eigenspace.
    Only a request spanning half the ambient space returns all modes
    unconditionally. A dense numerical fallback keeps the same boundary.
    """
    n = h.shape[0]
    size = count
    if solver is None:
        solver = partial(_slice, device=device)
    while True:
        e, x = solver(h, size, stationary)
        if len(e) == n:
            if 2 * count >= n:
                return e, x
            keep = e >= e[count - 1] - n * EPS
            return e[keep], x[:, keep]
        keep = e >= e[count - 1] - n * EPS
        e, x = e[keep], x[:, keep]
        residual = h @ x - x * e
        if stationary is not None:
            residual -= np.outer(stationary, stationary @ x)
        if np.max(squared_norm(residual.T)) <= (n * EPS)**2:
            return e, x
        size *= 2
