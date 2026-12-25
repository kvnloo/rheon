"""Cell fates: the ends of the order, and the chance of every cell to arrive at each of them."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.special import xlogy

from .arrival import Arrival, _gpu_batched_cg
from .device import action
from .geometry import EPS, squared_norm
from .graph import Transfer, edge_blocks, normalized, scale_csr_cols_inplace, scale_csr_rows_inplace, tract_size
from .solve import positive_factor
from ._transit import Resident


@dataclass
class Absorption:
    probabilities: np.ndarray
    sites: np.ndarray
    excess: np.ndarray

    @property
    def entropy(self):
        return -xlogy(self.probabilities, self.probabilities).sum(axis=1)


@dataclass
class End:
    """An arm of the order that goes on to no later cell: its cells, the one whose neighborhood is latest, and its excess mass."""

    cells: np.ndarray
    tip: int
    excess: float


def mobility(graph: Transfer, u: np.ndarray, time: float):
    """Inverse rms displacement in one lifetime (stationary measure)."""
    result = graph.square(u) if isinstance(graph, Resident) else None
    if result is None:
        result = _quadratic(graph.weight, u)
    variance = float(result / graph.degree.sum())
    return 1.0 / np.sqrt(variance * time) if variance > 0 else 0.0


def _quadratic(w, u):
    # Build the same contiguous vector for the one original dot product;
    # no edge-length vector of row indices or displacements is retained.
    square = np.empty(w.nnz, dtype=u.dtype)
    for rows, edges in edge_blocks(w, 3):
        counts = np.diff(w.indptr[rows.start:rows.stop+1])
        du = u[w.indices[edges]] - np.repeat(u[rows], counts)
        np.multiply(du, du, out=square[edges])
    return w.data @ square


def tilted(graph: Transfer, u: np.ndarray, beta: float):
    """Tilt the edge midpoint distribution by a scalar potential."""
    z = beta * u / 2
    s = np.exp(z - z.max())
    w = graph.weight
    # A resident reader already receives a private copy.
    out = w if isinstance(graph, Resident) else sparse.csr_matrix(
        (w.data.astype(np.float64, copy=True), w.indices, w.indptr),
        shape=w.shape,
        copy=False,
    )
    if out.nnz:
        scale_csr_cols_inplace(out.data, out.indices, s)
        scale_csr_rows_inplace(out.data, out.indptr, s)
    return out


def _norms(x: np.ndarray) -> np.ndarray:
    """Lengths of columns whose squares may leave the range of floating point numbers."""
    scale = np.max(np.abs(x), axis=0, initial=0.0)
    usable = np.isfinite(scale) & (scale > 0)
    return np.where(usable, scale * np.sqrt(squared_norm((x / np.where(usable, scale, 1.0)).T)), scale)


def _normalized_cg(op, rhs: np.ndarray, tol: np.ndarray, maxiter: int) -> tuple[np.ndarray, np.ndarray]:
    """Conjugate gradients for several right sides at once, keeping unit residuals and directions. Returns the solutions and which of them converged."""
    solution = np.zeros_like(rhs, dtype=np.float64)
    converged = np.zeros(rhs.shape[1], dtype=bool)
    gamma = _norms(rhs)
    converged[gamma <= tol] = True
    column = np.flatnonzero(np.isfinite(gamma) & ~converged)
    gamma, x = gamma[column], np.zeros((len(rhs), len(column)))
    r_hat = rhs[:, column] / gamma
    q_hat, rho = r_hat.copy(), np.ones(len(column))
    for _ in range(maxiter):
        if not len(column):
            break
        aq = op @ q_hat
        delta = np.einsum("ij,ij->j", q_hat, aq)
        go = np.isfinite(delta) & (delta > 0)
        step = np.divide(rho, delta, out=np.zeros_like(rho), where=go)
        x += (gamma * step) * q_hat
        aq *= step
        w = r_hat - aq
        eta = _norms(w)
        go &= np.isfinite(eta)
        gamma = gamma * np.where(go, eta, 1.0)
        ready = go & ((gamma <= tol[column]) | (eta == 0.0))
        converged[column[ready]] = True
        r_hat = w / np.where(eta > 0, eta, 1.0)
        u = rho * r_hat + eta * q_hat
        nu = _norms(u)
        go &= ~ready & np.isfinite(nu) & (nu > 0)
        q_hat = u / np.where(nu > 0, nu, 1.0)
        rho = rho / np.where(nu > 0, nu, 1.0)
        if not go.all():
            solution[:, column[~go]] = x[:, ~go]
            column, gamma, rho = column[go], gamma[go], rho[go]
            x, r_hat, q_hat = x[:, go], r_hat[:, go], q_hat[:, go]
    solution[:, column] = x
    return solution, converged


def committors(weight, accept, time, *, device: str = "cpu"):
    """Absorb at rate 1/time in the accepting regions and nowhere else."""
    n, targets = accept.shape
    if targets == 1:
        return np.ones((n, 1))
    from ._positive import shifted

    rates = accept.toarray() / time
    diag_phys = 1.0 + rates.sum(axis=1)
    w_csr = weight.tocsr()
    d = np.asarray(weight.sum(axis=1)).ravel()
    if np.any(d <= 0):
        raise ValueError("Zero degree in transfer operator")
    root = np.sqrt(d)
    rhs = rates * root[:, None]
    max_deg = int(np.max(np.diff(w_csr.indptr))) if n else 0
    gamma_row = (max_deg + 2) * EPS
    root_min = float(root.min())
    maxiter = max(n, 1) * max(max_deg, 2)

    op = shifted(w_csr, d, diag_phys, 1., device) if device == "cuda" and n > 4096 else None
    if op is None:
        h, _ = normalized(weight)
        op = (sparse.diags(diag_phys) - h).tocsr()
        del h
        lu = positive_factor(op)
    else:
        lu = None
    fallback = None

    def host_product():
        nonlocal fallback
        if fallback is None:
            fallback = action(op, "cpu")
        return fallback

    if lu is not None:
        answer = lu.solve(rhs)
    else:
        answer, ok = _gpu_batched_cg(op, rhs, tol=EPS) if device == "cuda" and n > 4096 else (np.zeros_like(rhs), np.zeros(targets, dtype=bool))
        rest = np.flatnonzero(~ok)
        if len(rest):
            answer[:, rest], ok = _normalized_cg(host_product(), rhs[:, rest], EPS * root_min * np.maximum(_norms(rates[:, rest]), 1.0), maxiter)
            if not ok.all():
                raise ArithmeticError("Absorption equation did not converge")
    answer /= root[:, None]

    # Physical-unit backward residual refinement (acts only when residual exceeds
    # floating-point roundoff for the longest row, repeating only while strictly decreasing).
    def state(field, j):
        """Residual, its largest entry, and the largest that rounding explains."""
        drift, absolute = np.empty(n), np.empty(n)
        positive = np.abs(field)
        # Form only the current rows of the physical Markov matrix. Its
        # sparse products keep the same row and accumulation order.
        ptr = w_csr.indptr
        for rows, edges in edge_blocks(w_csr, 2):
            index = ptr[rows.start:rows.stop+1] - ptr[rows.start]
            vals = w_csr.data[edges].astype(np.float64, copy=True)
            part = sparse.csr_matrix((vals, w_csr.indices[edges], index),
                                     shape=(rows.stop-rows.start, n), copy=False)
            scale_csr_rows_inplace(part.data, part.indptr, 1.0 / d[rows])
            drift[rows], absolute[rows] = part @ field, part @ positive
        residual = rates[:, j] - diag_phys * field + drift
        scale = float(np.max(diag_phys * positive + absolute + np.abs(rates[:, j])))
        return residual, float(np.max(np.abs(residual))), gamma_row * max(scale, 1.0)

    for j in range(targets):
        residual, err, thresh = state(answer[:, j], j)
        while err > thresh:
            target = residual * root
            if lu is not None:
                change = lu.solve(target)
            else:
                change, ok = _normalized_cg(host_product(), target[:, None], EPS * root_min * np.maximum(_norms(residual[:, None]), EPS), maxiter)
                if not ok[0]:
                    break
                change = change[:, 0]
            better = answer[:, j] + change / root
            residual, new, bound = state(better, j)
            if not np.isfinite(new) or new >= err:
                break
            answer[:, j], err, thresh = better, new, bound

    tol = np.sqrt(EPS)
    if (not np.isfinite(answer).all() or answer.min() < -tol
            or np.max(abs(answer.sum(axis=1) - 1.0)) > tol):
        raise ArithmeticError("Absorption solution failed mass conservation")
    np.maximum(answer, 0.0, out=answer)
    answer /= answer.sum(axis=1, keepdims=True)
    return answer


def _arm_tree(depth, weight, device):
    """The stable forest of passes, ordered as on a row-major edge list."""
    from .device import cuda_array

    cp = cuda_array(device)
    if cp is not None:
        from ._mesh import terminal_forest

        result = terminal_forest(cp, depth, weight)
        if result is not None:
            return result
    edge = sparse.triu(weight, 1, format="coo")
    passes = sparse.csr_matrix((np.maximum(depth[edge.row], depth[edge.col]) + 1.0, (edge.row, edge.col)), shape=weight.shape)
    del edge, depth
    tree = minimum_spanning_tree(passes, overwrite=True).tocoo()
    order = np.argsort(tree.data, kind="stable")
    return tree.data[order], tree.row[order], tree.col[order]


def arms(rank: np.ndarray, weight, *, device="cpu") -> list[tuple[np.ndarray, float]]:
    """Cells and excess mass of every arm of an order, if it has at least two.

    Cells are added from the latest to the earliest. Where groups of later cells meet at a cell of rank r, each has the excess mass sum(rank - r) / n.
    Two arms with one tract of k cells each, side by side, take the last 2k ranks and have the excess mass k * k / n = 1. Two or more groups with at least
    that much are arms of their own. A group with less is an unevenness of the front that it joins.
    """
    n = len(rank)
    # Twice a midrank is a whole number, so every sum and comparison is exact.
    height = np.rint(2 * rank).astype(np.int64)
    high = int(height.max())
    depth = high - height
    edges, row, col = _arm_tree(depth, weight, device)
    level, first = np.unique(edges, return_index=True)
    stop = np.append(first[1:], len(edges)).tolist()
    row, col = row.tolist(), col.tolist()
    del depth, edges
    parent, size, total = list(range(n)), [1] * n, height.tolist()
    # A group is a chain of cells beginning at its representative. A join
    # only appends to that chain: every earlier group is still an interval
    # starting at its old representative and of its original length.
    last, following = parent.copy(), parent.copy()
    beside = parent.copy()
    found = {}

    def group(v):
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    for at, begin, end in zip(level.tolist(), first.tolist(), stop):
        # All passes at this height open at once. First link only the
        # representatives. Compare the groups as they were before the join.
        joined = {}
        for t in range(begin, end):
            a, b = group(row[t]), group(col[t])
            if size[a] < size[b]:
                a, b = b, a
            beside[joined.pop(a, a)] = b
            joined[a] = joined.pop(b, b)
            parent[b] = a
        low = high + 1 - int(at)
        for a, tail in joined.items():
            large, count, mass = [], 0, 0
            v = a
            while True:
                excess = total[v] - size[v] * low
                if excess >= 2 * n:
                    known = found.pop(v, None)
                    large.append(known or (v, size[v], at, excess))
                count += size[v]
                mass += total[v]
                if v == tail:
                    break
                following[last[v]] = beside[v]
                v = beside[v]
            size[a], total[a], last[a] = count, mass, last[tail]
            if len(large) > 1:
                found[a] = large
            elif large and isinstance(large[0], list):
                found[a] = large[0]

    # Flatten the tree once. The stable height order also preserves the
    # order of arms discovered at the same pass.
    arms_left, intervals = list(reversed(found.values())), []
    while arms_left:
        item = arms_left.pop()
        if isinstance(item, list):
            arms_left.extend(reversed(item))
        else:
            intervals.append(item)
    out = []
    for v, length, _, excess in sorted(intervals, key=lambda arm: arm[2]):
        cells = np.empty(length, dtype=np.int64)
        for i in range(length):
            cells[i] = v
            v = following[v]
        cells.sort()
        out.append((cells, excess / (2 * n)))
    return out


def ends(walk: Arrival, rank: np.ndarray, chart: np.ndarray, start) -> list[End]:
    """Where the order that begins at `start` ends. An arm belongs to the beginning if the start lies in the first third of the way from its tip to the
    farthest other end: then the order runs through the start, which is an early cell but not the first."""
    graph = walk.graph
    edges = graph.structure() if isinstance(graph, Resident) else graph.weight
    found = [End(cells, int(cells[np.argmax(chart[cells])]), excess)
             for cells, excess in arms(rank, edges, device=walk.device)]
    del edges
    if not found:
        n = len(rank)
        return [End(np.arange(n), int(np.argmax(chart)), float((rank - rank.min()).sum() / n))]
    tips = [end.tip for end in found]
    depth = walk.depth(tips)
    way = np.where(np.eye(len(tips), dtype=bool), 0.0, depth[tips]).max(axis=0)
    early = 3 * depth[start].min(axis=0) < way
    return found if early.all() else [end for end, drop in zip(found, early) if not drop]


def fates(walk: Arrival, clock: np.ndarray, *, root: list[int] | None = None, rank: np.ndarray | None = None, oriented: bool = True, device: str = "cpu") -> Absorption:
    """The ends of the order, and the chance of every cell to arrive at each of them.

    The order begins at the root (`rank` holds the ranks of arrival from there), otherwise at the earliest cell of the clock. If the direction of the clock
    is not known, it may as well begin at the latest one: both orders count half, and an end whose latest tract is found in both is one end.
    """
    n, graph = walk.n, walk.graph
    starts = [root] if root is not None else [[int(np.argmin(clock))], [int(np.argmax(clock))]][:1 if oriented else 2]
    columns, sites, excess, tracts = [], [], [], []
    for start in starts:
        if rank is None or root is None:
            rank = walk.ranks(start)
        chart = walk.local.average(rank / (n + 1))
        found = ends(walk, rank, chart, start)
        accept = np.zeros((n, len(found)))
        for j, end in enumerate(found):
            accept[end.cells, j] = 1
        share = committors(tilted(graph, chart, mobility(graph, chart, graph.life)), sparse.csr_matrix(accept), graph.life, device=device) / len(starts)
        for end, column in zip(found, share.T):
            tract = end.cells[np.argsort(-rank[end.cells], kind="stable")[:tract_size(n)]]
            same = next((j for j, known in enumerate(tracts) if np.isin(tract, known).any()), None)
            if same is None:
                columns.append(column)
                sites.append(end.tip)
                excess.append(end.excess)
                tracts.append(tract)
            else:
                columns[same] = columns[same] + column
                excess[same] = max(excess[same], end.excess)
    return Absorption(np.stack(columns, axis=1), np.array(sites, dtype=np.int64), np.array(excess))
