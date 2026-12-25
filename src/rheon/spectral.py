"""Leading modes of a symmetric transfer, retaining boundary multiplicities."""
from __future__ import annotations

import numpy as np
from scipy.linalg import eigh
from scipy.sparse.csgraph import connected_components

from .device import action
from .geometry import EPS, blocks, squared_norm


def _dense(h, stationary):
    a = h.toarray(order="F")
    if stationary is not None:
        a -= np.outer(stationary, stationary)
    e, u = eigh(a, driver="evd", overwrite_a=True, check_finite=False)
    return e[::-1], u[:, ::-1]


def _blocks(h, count, stationary, members, solvers):
    """Eigenvectors of a direct sum, followed by one global deflation."""
    n = h.shape[0]
    precision = n * EPS
    # Lowering a single eigenvalue can remove at most one leading mode.
    requested = count + int(stationary is not None)
    parts, spectrum = [], []
    for ix, solve in zip(members, solvers):
        values, vectors = solve(requested)
        parts.append((ix, vectors))
        spectrum.append(values)
    values = np.concatenate(spectrum)
    order = np.argsort(-values, kind="stable")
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
            order = np.argsort(-e, kind="stable")
            e, basis = e[order], basis[:, order]
    return e, basis


def _tall_qr(x):
    """QR of a block of columns through its Gram matrix, which is much faster; by reflections if the columns are nearly dependent."""
    try:
        r = np.linalg.cholesky(x.T @ x).T
        if np.diag(r).min() > EPS**0.25 * np.diag(r).max():
            return x @ np.linalg.inv(r), r
    except np.linalg.LinAlgError:
        pass
    return np.linalg.qr(x)


def _tall_qr_cuda(x):
    """GPU Cholesky QR with fallback to torch.linalg.qr for nearly dependent columns."""
    import torch

    g = x.T @ x
    r_lo, info = torch.linalg.cholesky_ex(g)
    if int(info.item()) == 0:
        r = r_lo.T
        diag = torch.diagonal(r)
        if float(diag.min().item()) > (EPS ** 0.25) * float(diag.max().item()):
            q = torch.linalg.solve_triangular(r_lo, x.T, upper=False).T
            return q, r
    return torch.linalg.qr(x, mode="reduced")


class _Krylov:
    """A growing orthonormal basis for the leading modes of one symmetric operator.

    A block of vectors is multiplied at once, which costs little more than a single product. A request for more modes goes on where the last one ended. The
    basis never takes more memory than the operator: then it is contracted to its best approximations.
    """

    def __init__(self, h, stationary, device, width=8):
        self.stationary, self.n = stationary, h.shape[0]
        self.capacity = (h.data.nbytes + h.indices.nbytes) // (8 * self.n)
        self.product = action(h, device)
        self.use_cuda = self.product.csr is not None
        if self.use_cuda:
            import torch

            self.torch = torch
            self.stationary_g = (
                torch.as_tensor(np.ascontiguousarray(stationary), dtype=torch.float64, device="cuda")
                if stationary is not None
                else None
            )
        self.begin(width)

    def begin(self, width):
        self.width, self.size, self.recent = width, 0, 0
        self.projected = np.empty((0, 0))
        if self.use_cuda:
            torch = self.torch
            with torch.no_grad():
                self.basis = torch.empty((self.n, 4 * width), dtype=torch.float64, device="cuda")
                self.next, self.link = self.orthonormal(self.probe_cuda(width, 0))[0], None
        else:
            self.basis = np.empty((self.n, 4 * width), order="F")
            self.next, self.link = self.orthonormal(self.probe(width, 0))[0], None

    def probe(self, width, offset):
        # Irrational turns give a reproducible start to which no mode of the operator is orthogonal.
        i = np.arange(1, self.n + 1, dtype=float)
        return np.sin(np.outer(i, np.arange(offset, offset + width)) + (i * i)[:, None])

    def probe_cuda(self, width, offset):
        torch = self.torch
        i = torch.arange(1, self.n + 1, dtype=torch.float64, device="cuda")
        cols = torch.arange(offset, offset + width, dtype=torch.float64, device="cuda")
        return torch.sin(i[:, None] * cols[None, :] + (i * i)[:, None])

    def orthonormal(self, x, first=0):
        """Orthonormal q, orthogonal to the basis, with x = basis @ c + q @ r."""
        if self.use_cuda:
            torch = self.torch
            with torch.no_grad():
                k_col = x.shape[1]
                total = torch.zeros((self.size, k_col), dtype=torch.float64, device="cuda")
                r = torch.eye(k_col, dtype=torch.float64, device="cuda")
                for start in (first, 0):
                    if start < self.size:
                        near = self.basis[:, start:self.size]
                        c = near.T @ x
                        x = x - near @ c
                        total[start:] += c @ r
                    if self.stationary_g is not None:
                        s_dot = self.stationary_g @ x
                        x = x - self.stationary_g[:, None] * s_dot[None, :]
                    x, step = _tall_qr_cuda(x)
                    r = step @ r
                return x, r.cpu().numpy(), total.cpu().numpy()

        total, r = np.zeros((self.size, x.shape[1])), np.eye(x.shape[1])
        for start in (first, 0):
            near = self.basis[:, start:self.size]
            c = near.T @ x
            x = x - near @ c
            if self.stationary is not None:
                x -= np.outer(self.stationary, self.stationary @ x)
            total[start:] += c @ r
            x, step = _tall_qr(x)
            r = step @ r
        return x, r, total

    def grow(self):
        """Append the next block, and find the one after it."""
        if self.use_cuda:
            torch = self.torch
            with torch.no_grad():
                old, self.size = self.size, self.size + self.next.shape[1]
                if self.size > self.basis.shape[1]:
                    wider = torch.empty((self.n, self.size + self.size // 2), dtype=torch.float64, device="cuda")
                    wider[:, :old] = self.basis[:, :old]
                    self.basis = wider
                self.basis[:, old:self.size] = self.next
                prod = torch.sparse.mm(self.product.csr, self.next)
                after, self.link, column = self.orthonormal(prod, self.recent)
                self.recent = old
                ended = np.abs(np.diag(self.link)) <= self.n * EPS
                if ended.any():
                    self.link[ended] = 0.0
                    keep_idx = torch.as_tensor(np.flatnonzero(~ended), dtype=torch.long, device="cuda")
                    repl = self.probe_cuda(int(ended.sum()), self.size)
                    comb = torch.cat((after[:, keep_idx], repl), dim=1)
                    after = self.orthonormal(comb)[0]
                self.next = after
        else:
            old, self.size = self.size, self.size + self.next.shape[1]
            if self.size > self.basis.shape[1]:
                wider = np.empty((self.n, self.size + self.size // 2), order="F")
                wider[:, :old] = self.basis[:, :old]
                self.basis = wider
            self.basis[:, old:self.size] = self.next
            after, self.link, column = self.orthonormal(self.product @ self.next, self.recent)
            self.recent = old
            ended = np.abs(np.diag(self.link)) <= self.n * EPS
            if ended.any():
                self.link[ended] = 0.0
                after[:, ended] = self.probe(int(ended.sum()), self.size)
                after = self.orthonormal(np.column_stack((after[:, ~ended], after[:, ended])))[0]
            self.next = after

        projected = np.empty((self.size, self.size))
        projected[:old, :old] = self.projected
        projected[:, old:], projected[old:, :old] = column, column[:old].T
        projected[old:, old:] = (column[old:] + column[old:].T) / 2
        self.projected = projected

    def leading(self, count):
        """At least `count` leading modes and all that cannot be told from the last of them; None if the basis would have to span half the space."""
        precision = self.n * EPS
        check = max(self.size, 2 * (count + self.width))
        while True:
            limit = max(4 * (count + self.width), self.capacity)
            while self.size < check or self.link is None:
                self.grow()
            if 2 * (self.size + self.width) >= self.n:
                return None
            values, vectors = np.linalg.eigh(self.projected)
            values, vectors = values[::-1], vectors[:, ::-1]
            error = np.sqrt(squared_norm((self.link @ vectors[-self.link.shape[1]:]).T))
            lower = values + error < values[count - 1] - precision
            last = count + int(np.argmax(lower[count:])) if lower[count:].any() else self.size
            if np.all(error[:last] <= precision / 2):
                together = np.split(np.arange(last), np.flatnonzero(-np.diff(values[:last]) > np.sqrt(precision)) + 1)
                if max(map(len, together)) < self.width:
                    if self.use_cuda:
                        torch = self.torch
                        with torch.no_grad():
                            v_g = torch.as_tensor(np.ascontiguousarray(vectors[:, :last]), dtype=torch.float64, device="cuda")
                            out = (self.basis[:, :self.size] @ v_g).cpu().numpy()
                        return values[:last].copy(), np.ascontiguousarray(out)
                    return values[:last].copy(), np.ascontiguousarray(self.basis[:, :self.size] @ vectors[:, :last])
                self.begin(2 * self.width)
                check = 2 * (count + self.width)
            elif self.size + self.width > limit:
                kept = (limit + count) // 2
                if self.use_cuda:
                    torch = self.torch
                    with torch.no_grad():
                        v_g = torch.as_tensor(np.ascontiguousarray(vectors[:, :kept]), dtype=torch.float64, device="cuda")
                        self.basis[:, :kept] = self.basis[:, :self.size] @ v_g
                else:
                    self.basis[:, :kept] = self.basis[:, :self.size] @ vectors[:, :kept]
                self.size, self.recent, self.projected = kept, 0, np.diag(values[:kept])
                check = limit
            else:
                check = min(limit, self.size + max(self.width, self.size // 5))


def spectrum(h, stationary=None, *, device="cpu", connected=False):
    """Leading modes of one fixed symmetric operator, for one request after another."""
    n = h.shape[0]
    # Compressed storage that exceeds the original array saves nothing over a dense decomposition.
    compressed = h.data.nbytes + h.indices.nbytes < n * n * h.dtype.itemsize
    kept = {}

    def request(count):
        if compressed and 2 * count < n:
            if "members" not in kept:
                if connected:
                    kept["members"] = [np.arange(n, dtype=np.int64)]
                else:
                    labels = connected_components(h, directed=False)[1]
                    kept["members"] = np.split(np.argsort(labels, kind="stable"), np.cumsum(np.bincount(labels))[:-1])
                if len(kept["members"]) > 1:
                    kept["solvers"] = [spectrum(h[ix][:, ix].tocsr(), device=device) for ix in kept["members"]]
                else:
                    kept["basis"] = _Krylov(h, stationary, device)
            if len(kept["members"]) > 1:
                return _whole_modes(*_blocks(h, count, stationary, kept["members"], kept["solvers"]), count, n)
            found = kept["basis"].leading(count)
            # The stationary mode has the value zero now and is not in the basis.
            if found is not None and (stationary is None or found[0][-1] > 0):
                # Inspect the accuracy on the original eigenproblem.
                e, x = _whole_modes(*found, count, n)
                residual = kept["basis"].product @ x - x * e
                if stationary is not None:
                    residual -= np.outer(stationary, stationary @ x)
                if np.max(squared_norm(residual.T)) <= (n * EPS)**2:
                    return e, x
        if "all" not in kept:
            kept["all"] = _dense(h, stationary)
        return kept["all"] if 2 * count >= n else _whole_modes(*kept["all"], count, n)
    return request


def _whole_modes(e, x, count, n):
    """The leading modes without a cut through a multiple eigenvalue."""
    keep = e >= e[count - 1] - n * EPS
    return e[keep], x[:, keep]


def leading(h, count, stationary=None, *, device="cpu"):
    """Descending symmetric spectrum, optionally without the stationary mode.

    On a cut through a multiple eigenvalue return the entire numerical eigenspace. Only a request spanning half the ambient space returns all modes
    unconditionally.
    """
    return spectrum(h, stationary, device=device)(count)
