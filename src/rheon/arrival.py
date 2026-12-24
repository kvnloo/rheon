"""First-passage ordering and uncertainty in a choice of boundary."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import cg
from scipy.special import softmax

from .geometry import EPS, midrank, precision_groups, squared_norm
from .graph import Neighborhood, Transfer, tract_size
from .kinetic import Harmonics, lifetime
from .solve import positive_factor


def unit_interval(x):
    """Return a monotone affine chart, constant zero at zero spread."""
    y = x - np.min(x)
    high = np.max(y)
    return y / high if high > 0 else np.zeros_like(y)


def _gpu_batched_cg(mat_csr, rhs_mat: np.ndarray, tol: float = EPS, max_iter: int = 2000) -> tuple[np.ndarray, np.ndarray]:
    """Exact float64 batched Conjugate Gradient on CUDA for SPD M-matrix systems (I - alpha H) U = B."""
    import torch

    n, m = rhs_mat.shape
    mat = mat_csr.tocsr()
    with torch.no_grad():
        A_gpu = torch.sparse_csr_tensor(
            torch.as_tensor(mat.indptr, dtype=torch.int64, device="cuda"),
            torch.as_tensor(mat.indices, dtype=torch.int64, device="cuda"),
            torch.as_tensor(mat.data, dtype=torch.float64, device="cuda"),
            size=mat.shape, dtype=torch.float64, device="cuda",
        )
        B = torch.as_tensor(rhs_mat, dtype=torch.float64, device="cuda")
        X = torch.zeros_like(B)
        R = B.clone()
        P = R.clone()
        rz_old = (R * R).sum(dim=0)
        b_norm2 = torch.clamp(rz_old, min=1e-300)
        tol2 = (tol * tol) * b_norm2
        active = rz_old > tol2
        for _ in range(max_iter):
            if not bool(active.any()):
                break
            AP = torch.sparse.mm(A_gpu, P)
            pAp = (P * AP).sum(dim=0)
            valid = active & (pAp > 1e-300)
            if not bool(valid.any()):
                break
            alpha = torch.where(valid, rz_old / torch.clamp(pAp, min=1e-300), torch.zeros_like(rz_old))
            X = X + P * alpha[None, :]
            R = R - AP * alpha[None, :]
            rz_new = (R * R).sum(dim=0)
            active = valid & (rz_new > tol2)
            beta = torch.where(active, rz_new / torch.clamp(rz_old, min=1e-300), torch.zeros_like(rz_old))
            P = R + P * beta[None, :]
            rz_old = rz_new
        ok = (~active).cpu().numpy()
        return X.cpu().numpy(), ok


def _log_resolvent(p, index, decay):
    """Log-sum the discounted path measure for a single root or root set, including subnormal tails.

    A shortest path in negative log probability is a lower bound on the
    full path sum. Bellman updates add in all alternative paths. The linear
    equation is contractive in unlogged values because exp(-decay) < 1.
    """
    cost = p.copy()
    cost.data = decay - np.log(p.data)
    idx_arr = np.atleast_1d(np.asarray(index, dtype=np.int64))
    z = -dijkstra(cost.T.tocsr(), directed=True, indices=idx_arr, min_only=True)
    if not np.all(np.isfinite(z)):
        raise ArithmeticError("A root is unreachable in the transition graph")
    log_p = np.log(p.data) - decay
    while True:
        next_z = np.logaddexp.reduceat(log_p + z[p.indices], p.indptr[:-1])
        next_z[idx_arr] = np.logaddexp(0.0, next_z[idx_arr])
        tol = EPS * np.maximum(1.0, abs(next_z))
        if np.all(next_z <= z + tol):
            return next_z
        z = next_z


def _scaled_green(matrix, index, gap):
    """Log of a column of the positive inverse, including subnormals."""
    n = matrix.shape[0]
    x = np.zeros(n)
    result = np.empty(n)
    live = np.ones(n, dtype=bool)
    r = np.zeros(n)
    r[index] = 1.0
    p = r.copy()
    amplitude = correction = 0.0
    for step in range(1, n + 1):
        action = matrix @ p
        gain = 1.0 / (p @ action)
        x += gain * p
        residual = r - gain * action
        c = np.linalg.norm(residual)
        done = live if step == n or c == 0 else live & (x > c / (EPS * gap))
        if np.any(done):
            if np.any(x[done] <= 0):
                return None
            result[done] = np.log(x[done]) + amplitude
            live[done] = False
            if not np.any(live):
                return result
        increment = np.log(c) - correction
        total = amplitude + increment
        correction = (total - amplitude) - increment
        amplitude = total
        x[~live] = 0.0
        x /= c
        r = residual / c
        p = r + c * p
    return None


def _log_error(p, index, decay, z):
    """Largest log-relative mismatch of the killed walk equation."""
    height = z.max()
    if z.min() - height >= np.log(np.finfo(float).tiny):
        u = np.exp(z - height)
        expected = np.exp(-decay) * (p @ u)
        expected[index] += np.exp(-height)
        return float(np.max(abs(np.log(expected / u))))
    value = np.log(p.data) - decay + z[p.indices]
    expected = np.logaddexp.reduceat(value, p.indptr[:-1])
    expected[index] = np.logaddexp(0.0, expected[index])
    return float(np.max(abs(expected - z)))


class Arrival:
    """A killed random walk that reaches a specified observation."""

    def __init__(self, graph: Transfer, local: Neighborhood, *, device: str = "cpu"):
        self.graph = graph
        self.local = local
        self.device = device
        self.n = len(graph.degree)
        self.decay = 1.0 / lifetime(self.n)
        self.alpha = np.exp(-self.decay)
        self.matrix = sparse.eye(self.n, format="csr") - self.alpha * graph.symmetric
        self.scale = np.sqrt(graph.degree)
        self.log_scale = np.log(self.scale)
        # A single memory-accounted sparse elimination serves every arrival query.
        self.factor = positive_factor(self.matrix)

    def _fallback_log_green(self, index: int) -> np.ndarray:
        shift = self.log_scale[index] - self.log_scale
        value = _scaled_green(self.matrix, index, 1.0 - self.alpha)
        if value is not None:
            z = value + shift
            if _log_error(self.graph.p, index, self.decay, z) <= np.sqrt(EPS):
                return z
        return _log_resolvent(self.graph.p, index, self.decay)

    def _check_and_log(self, u: np.ndarray, index: int) -> np.ndarray:
        if np.all(u > 0):
            z = np.log(u) - self.log_scale
            if _log_error(self.graph.p, index, self.decay, z) <= np.sqrt(EPS):
                return z
        return self._fallback_log_green(index)

    def log_green(self, index: int) -> np.ndarray:
        if self.factor is not None:
            rhs = np.zeros(self.n)
            rhs[index] = 1.0
            u = self.factor.solve(rhs)
            if np.all(u > 0):
                z = np.log(u) + (self.log_scale[index] - self.log_scale)
                if _log_error(self.graph.p, index, self.decay, z) <= np.sqrt(EPS):
                    return z
            return self._fallback_log_green(index)
        if self.device == "cuda" and self.n > 4096:
            rhs = np.zeros(self.n)
            rhs[index] = self.scale[index]
            U, ok = _gpu_batched_cg(self.matrix, rhs[:, None], tol=EPS)
            if ok[0]:
                return self._check_and_log(U[:, 0], index)
        return self._fallback_log_green(index)

    def log_green_batch(self, indices: np.ndarray) -> np.ndarray:
        """Solve log-Green's functions for multiple poles simultaneously (batched GPU CG for large n)."""
        m = len(indices)
        if m == 0:
            return np.empty((self.n, 0))
        if self.factor is None and self.device == "cuda" and self.n > 4096 and m >= 2:
            rhs_mat = np.zeros((self.n, m), dtype=np.float64)
            for j, idx in enumerate(indices):
                rhs_mat[int(idx), j] = self.scale[int(idx)]
            U_mat, ok = _gpu_batched_cg(self.matrix, rhs_mat, tol=EPS)
            out = np.empty((self.n, m), dtype=np.float64)
            for j, idx in enumerate(indices):
                if ok[j]:
                    out[:, j] = self._check_and_log(U_mat[:, j], int(idx))
                else:
                    out[:, j] = self._fallback_log_green(int(idx))
            return out
        out = np.empty((self.n, m), dtype=np.float64)
        for j, idx in enumerate(indices):
            out[:, j] = self.log_green(int(idx))
        return out

    def distance(self, index: int) -> np.ndarray:
        """First-hitting Laplace distance; zero at the conditioned root."""
        z = self.log_green(index)
        return unit_interval(z[index] - z)

    def _fields_from_z(self, z: np.ndarray, index: int):
        distance = unit_interval(z[index] - z)
        source = z + self.decay
        p = self.graph.p
        row = slice(p.indptr[index], p.indptr[index + 1])
        source[index] = np.logaddexp.reduce(z[p.indices[row]] + np.log(p.data[row]))
        work = self.graph.p @ (np.max(source) - source)
        mass = midrank(work) / (self.n + 1)
        return distance, self.local.average(mass), float(work.mean())

    def fields(self, index: int):
        z = self.log_green(index)
        return self._fields_from_z(z, index)

    def fields_multi(self, indices: list[int] | np.ndarray):
        """Multi-root first-passage fields for a root cluster/mask."""
        idx_arr = np.asarray(indices, dtype=np.int64)
        if len(idx_arr) == 1:
            return self.fields(int(idx_arr[0]))
        # Solve exact hitting probability to the root set with uniform root-set source weight
        rhs = np.zeros(self.n, dtype=np.float64)
        rhs[idx_arr] = self.scale[idx_arr]
        if self.factor is not None:
            u, status = self.factor.solve(rhs), 0
        elif self.device == "cuda" and self.n > 4096:
            U, ok = _gpu_batched_cg(self.matrix, rhs[:, None], tol=EPS)
            u, status = U[:, 0], (0 if ok[0] else 1)
        else:
            u, status = cg(self.matrix, rhs, rtol=EPS)
        if not status and np.all(u > 0):
            residual = self.matrix @ u - rhs
            if np.max(np.abs(residual) / u) <= np.sqrt(EPS):
                z = np.log(u / self.scale)
                z_root = float(np.max(z[idx_arr]))
                dist = unit_interval(np.maximum(0.0, z_root - z))
                dist[idx_arr] = 0.0
                work = self.graph.p @ (np.max(z) - z)
                mass = midrank(work) / (self.n + 1)
                return dist, self.local.average(mass), float(work.mean())
        # Exact multi-source log-resolvent fallback over the full root set (zero cap, exact row-order invariance)
        z = _log_resolvent(self.graph.p, idx_arr, self.decay)
        z_root = float(np.max(z[idx_arr]))
        dist = unit_interval(np.maximum(0.0, z_root - z))
        dist[idx_arr] = 0.0
        work = self.graph.p @ (np.max(z) - z)
        mass = midrank(work) / (self.n + 1)
        return dist, self.local.average(mass), float(work.mean())


@dataclass
class Ordering:
    primary: np.ndarray
    opposite: np.ndarray
    potential: np.ndarray
    pole: int | None
    eccentricity: np.ndarray
    poles: np.ndarray | None = None
    charts: np.ndarray | None = None


def terminal_multiplicity(chart, profiles, k):
    """Number of distinguishable terminal directions under last-of-k mass."""
    weights = softmax((k - 1) * np.log(chart))
    x = profiles - profiles[np.argmax(weights)]
    x -= weights @ x
    covariance = (x.T * weights) @ x
    total = covariance.trace()
    if total <= 0:
        return 1.0
    fractions = covariance / total
    return 1.0 / np.sum(fractions * fractions)


def boundary_order(arrival: Arrival, modes: Harmonics) -> Ordering:
    """Choose the most isolated resolved boundary, integrating terminal multiplicity."""
    poles = modes.poles
    n = arrival.n
    if not len(poles):
        neutral = np.full(n, 0.5)
        return Ordering(neutral, neutral, neutral, None, np.empty(0))
    Z = arrival.log_green_batch(poles)
    charts = np.empty((n, len(poles)))
    eccentricity = np.empty(len(poles))
    for j, pole in enumerate(poles):
        _, charts[:, j], eccentricity[j] = arrival._fields_from_z(Z[:, j], int(pole))
    profile = modes.right * modes.weights
    profile /= np.sqrt(squared_norm(profile))[:, None]
    k = tract_size(n)
    multiplicity = [terminal_multiplicity(y, profile, k) for y in charts.T]
    score = eccentricity + np.log(multiplicity)
    # Eccentricity reduces n observations, not the number of poles.
    # The heat response has derivative at most t; the sensitivity of its
    # retained subspace scales inversely with the first excluded gap.
    gamma = EPS * n / (1 - EPS * n)
    uncertainty = gamma * (np.max(abs(score)) + modes.time
                           + 1 / max(modes.edge_gap, gamma))
    classes = precision_groups(score, uncertainty)
    origins = np.flatnonzero(classes == classes.max())
    potential = np.zeros(n)
    opposite = np.zeros(n)
    for j in origins:
        first = charts[:, j]
        at_pole = charts[poles[j]]
        separation = (at_pole + first[poles]) / 2
        mass = softmax((k - 1) * np.log(separation))
        signed = mass * (1 - 2 * at_pole)
        second = (charts - 0.5) @ signed
        potential += (first - 0.5 + second) / (1 + np.sum(np.abs(signed)))
        opposite += second
    pole = int(poles[origins[0]]) if len(origins) == 1 else None
    first = charts[:, origins].mean(axis=1)
    return Ordering(first, 0.5 + opposite / len(origins),
                    0.5 + potential / len(origins), pole, eccentricity, poles, charts)


def conditioned(rooted, unrooted, root):
    """Equal-prior orientation, conditioned on an early observation (or root set)."""
    u_r = float(np.mean(unrooted[root])) if isinstance(root, (list, np.ndarray)) else float(unrooted[root])
    evidence = 1.0 - 2.0 * u_r
    return unit_interval(rooted + evidence * (unrooted - 0.5))
