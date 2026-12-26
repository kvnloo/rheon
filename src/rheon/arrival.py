"""First-passage ordering and uncertainty in a choice of boundary."""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import LinearOperator, cg
from scipy.special import softmax

from .device import DeviceCSR, action, cuda_array, to_cuda_csr
from .geometry import EPS, midrank, precision_groups, squared_norm
from .graph import Neighborhood, StagedTransfer, Transfer, tract_size
from .kinetic import Harmonics
from .solve import positive_factor
from ._transit import Resident


def unit_interval(x):
    """Return a monotone affine chart, constant zero at zero spread."""
    y = x - np.min(x)
    high = np.max(y)
    return y / high if high > 0 else np.zeros_like(y)


def _gpu_batched_cg(mat_csr, rhs_mat: np.ndarray, tol: float = EPS, max_iter: int = 2000) -> tuple[np.ndarray, np.ndarray]:
    """Exact float64 batched Conjugate Gradient on CUDA for SPD M-matrix systems (I - alpha H) U = B."""
    if cuda_array("cuda") is not None:
        from ._positive import solve

        matrix = mat_csr if isinstance(mat_csr, DeviceCSR) else to_cuda_csr(mat_csr)
        return solve(matrix, rhs_mat, tol, max_iter)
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
    """Log of columns of the positive inverse, including subnormals; one column for a single index. A column that fails is nan."""
    poles = np.atleast_1d(np.asarray(index, dtype=np.int64))
    n = matrix.shape[0]
    result = np.full((n, len(poles)), np.nan)
    column = np.arange(len(poles))                                                      # the poles that are still solved
    x, live = np.zeros((n, len(poles))), np.ones((n, len(poles)), dtype=bool)
    r = np.zeros((n, len(poles)))
    r[poles, column] = 1.0
    p = r.copy()
    amplitude, correction = np.zeros(len(poles)), np.zeros(len(poles))
    for step in range(1, n + 1):
        image = matrix @ p
        gain = 1.0 / np.einsum("ij,ij->j", p, image)
        x += gain * p
        image *= gain
        r -= image
        c = np.sqrt(squared_norm(r.T))
        with np.errstate(divide="ignore"):
            done = live & (x > np.where((c == 0) | (step == n), -np.inf, c / (EPS * gap)))
        if done.any():
            lost = np.any(done & (x <= 0), axis=0)
            row, at = np.nonzero(done & ~lost)
            result[row, column[at]] = np.log(x[row, at]) + amplitude[at]
            live &= ~done
            go = live.any(axis=0) & ~lost
            result[:, column[lost]] = np.nan
            if not go.all():
                column, amplitude, correction, c = column[go], amplitude[go], correction[go], c[go]
                x, r, p, live = x[:, go], r[:, go], p[:, go], live[:, go]
                if not len(column):
                    break
        increment = np.log(c) - correction
        total = amplitude + increment
        correction = (total - amplitude) - increment
        amplitude = total
        x[~live] = 0.0
        x /= c
        r /= c
        p *= c
        p += r
    return result if np.ndim(index) else result[:, 0]




def _scaled_green_cuda(a_gpu, index, gap):
    """Exact GPU-resident dynamically rescaled CG for log columns of the positive inverse (handles subnormals)."""
    if isinstance(a_gpu, DeviceCSR):
        from ._positive import log_columns

        return log_columns(a_gpu, index, gap)
    import torch

    poles = np.atleast_1d(np.asarray(index, dtype=np.int64))
    n = int(a_gpu.shape[0])
    m = len(poles)
    with torch.no_grad():
        out_g = torch.full((n, m), float("nan"), dtype=torch.float64, device="cuda")
        col_g = torch.arange(m, dtype=torch.long, device="cuda")
        x = torch.zeros((n, m), dtype=torch.float64, device="cuda")
        r = torch.zeros((n, m), dtype=torch.float64, device="cuda")
        r[torch.as_tensor(poles, dtype=torch.long, device="cuda"), col_g] = 1.0
        p = r.clone()
        live = torch.ones((n, m), dtype=torch.bool, device="cuda")
        amplitude = torch.zeros(m, dtype=torch.float64, device="cuda")
        correction = torch.zeros(m, dtype=torch.float64, device="cuda")
        inv_eps_gap = 1.0 / (EPS * gap)
        neg_inf = torch.full((1,), float("-inf"), dtype=torch.float64, device="cuda")

        for step in range(1, n + 1):
            image = torch.sparse.mm(a_gpu, p)
            p_im = (p * image).sum(dim=0)
            gain = 1.0 / p_im
            x.add_(p * gain[None, :])
            r.sub_(image * gain[None, :])
            c = torch.sqrt((r * r).sum(dim=0))
            thresh = torch.where((c == 0.0) | (step == n), neg_inf, c * inv_eps_gap)
            done = live & (x > thresh[None, :])
            # Update resident GPU output buffer with zero host sync!
            lost = (done & (x <= 0.0)).any(dim=0)
            good = done & (~lost[None, :])
            safe_x = torch.where(good, x, torch.ones_like(x))
            vals = torch.log(safe_x) + amplitude[None, :]
            cur_out = out_g[:, col_g]
            cur_out = torch.where(good, vals, cur_out)
            cur_out = torch.where(lost[None, :], torch.full_like(cur_out, float("nan")), cur_out)
            out_g[:, col_g] = cur_out
            live.logical_and_(~done)
            live.logical_and_(~lost[None, :])
            if (step & 15) == 0 or step == n:
                go = live.any(dim=0)
                if not bool(go.all()):
                    if not bool(go.any()):
                        break
                    col_g = col_g[go]
                    x = x[:, go]
                    r = r[:, go]
                    p = p[:, go]
                    live = live[:, go]
                    amplitude = amplitude[go]
                    correction = correction[go]
                    c = c[go]
            increment = torch.log(torch.clamp(c, min=1e-300)) - correction
            total = amplitude + increment
            correction = (total - amplitude) - increment
            amplitude = total
            x.masked_fill_(~live, 0.0)
            c_safe = torch.where(c > 0.0, c, torch.ones_like(c))
            x.div_(c_safe[None, :])
            r.div_(c_safe[None, :])
            p.mul_(c_safe[None, :])
            p.add_(r)
        result = out_g.cpu().numpy()
    return result if np.ndim(index) else result[:, 0]


def _log_error(p, index, decay, z, *, p_op=None):
    """Largest log-relative mismatch of the killed walk equation."""
    height = z.max()
    if z.min() - height >= np.log(np.finfo(float).tiny):
        u = np.exp(z - height)
        expected = np.exp(-decay) * ((p_op if p_op is not None else p) @ u)
        expected[index] += np.exp(-height)
        return float(np.max(abs(np.log(expected / u))))
    if p is None:
        p = p_op.csr.host()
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
        self.decay = 1.0 / graph.life
        self.alpha = np.exp(-self.decay)
        self.scale = np.sqrt(graph.degree)
        self.log_scale = np.log(self.scale)
        # A single memory-accounted sparse elimination serves every arrival query.
        self._a_gpu = None
        self._p_op = None
        if isinstance(graph, StagedTransfer) and device == "cuda" and self.n > 4096:
            from ._positive import shifted

            if isinstance(graph, Resident):
                from ._motion import Tracts

                self._a_gpu = graph.shift(self.alpha)
                if self._a_gpu is not None and isinstance(local, Tracts):
                    local.retain()
            else:
                self._a_gpu = shifted(graph.weight, graph.degree, np.ones(self.n), self.alpha, device)
        self.factor = positive_factor(self.matrix) if self._a_gpu is None else None

    @cached_property
    def matrix(self):
        if isinstance(self._a_gpu, DeviceCSR):
            return self._a_gpu.host()
        return (sparse.eye(self.n, format="csr") - self.alpha * self.graph.symmetric).tocsr()

    def _transition(self):
        if self._p_op is None:
            if isinstance(self.graph, Resident) and isinstance(self._a_gpu, DeviceCSR):
                p = self.graph.transfer()
                if p is not None:
                    self._p_op = action(p, self.device)
            elif isinstance(self.graph, StagedTransfer) and isinstance(self._a_gpu, DeviceCSR):
                from ._cosine import _workspace
                from .device import device_product

                w, cp = self.graph.weight, self._a_gpu.cp
                if device_product(w.data.nbytes + w.indices.nbytes):
                    try:
                        with _workspace(cp):
                            transition = DeviceCSR(cp, w)._normalize(1.0 / self.graph.degree)
                            self._p_op = action(transition, self.device)
                    except cp.cuda.memory.OutOfMemoryError:
                        pass
            if self._p_op is None:
                self._p_op = action(self.graph.p, self.device)
        return self._p_op

    def _resolved(self, z, index):
        op = self._transition()
        p = None if isinstance(op.matrix, DeviceCSR) else self.graph.p
        return np.all(np.isfinite(z)) and _log_error(p, index, self.decay, z, p_op=op) <= np.sqrt(EPS)

    def log_green(self, index: int) -> np.ndarray:
        return self.log_green_batch([index])[:, 0]

    def log_green_batch(self, indices: np.ndarray) -> np.ndarray:
        """Log Green's functions of several poles: by the factor if there is one, otherwise by conjugate gradients for all of them at once. What fails the
        equation of the killed walk is summed on the logarithmic scale."""
        poles = np.asarray(indices, dtype=np.int64)
        out = np.full((self.n, len(poles)), np.nan)
        if not len(poles):
            return out
        shift = self.log_scale[poles] - self.log_scale[:, None]
        if self.factor is not None:
            for j, index in enumerate(poles):
                rhs = np.zeros(self.n)
                rhs[index] = 1.0
                u = self.factor.solve(rhs)
                if np.all(u > 0):
                    out[:, j] = np.log(u) + shift[:, j]
        elif self.device == "cuda" and self.n > 4096:
            if self._a_gpu is None:
                self._a_gpu = to_cuda_csr(self.matrix)
            out = _scaled_green_cuda(self._a_gpu, poles, 1.0 - self.alpha) + shift
        failed = np.array([j for j, index in enumerate(poles) if not self._resolved(out[:, j], index)], dtype=np.int64)
        if len(failed) and self.device == "cuda":
            op = self._transition()
            if isinstance(op.matrix, DeviceCSR):
                from ._positive import log_resolvent_polish

                polished = log_resolvent_polish(op.matrix, poles[failed], self.decay, init_z=out[:, failed])
                if polished is not None:
                    out[:, failed] = polished
                    failed = np.array([j for j in failed if not self._resolved(out[:, j], poles[j])], dtype=np.int64)
        if len(failed):
            out[:, failed] = _scaled_green(action(self.matrix, "cpu"), poles[failed], 1.0 - self.alpha) + shift[:, failed]
            for j in failed:
                if not self._resolved(out[:, j], poles[j]):
                    out[:, j] = _log_resolvent(self.graph.p, poles[j], self.decay)
        return out

    def _arriving(self, z: np.ndarray, index: int) -> np.ndarray:
        """Log chance to be there after the next step. At the pole itself this is the average over its neighbors, not the pole."""
        if isinstance(self.graph, Resident):
            columns, values = self.graph.row(index)
        else:
            staged = isinstance(self.graph, StagedTransfer)
            p = self.graph.weight if staged else self.graph.p
            row = slice(p.indptr[index], p.indptr[index + 1])
            columns, values = p.indices[row], p.data[row]
            if staged:
                values = values * (1.0 / self.graph.degree[index])
        source = z + self.decay
        source[index] = np.logaddexp.reduce(z[columns] + np.log(values))
        return source

    def depth(self, indices) -> np.ndarray:
        """How far every cell is from each of the given ones: the fall of the log chance of arriving there, from its highest value on."""
        z = self.log_green_batch(indices)
        for j, index in enumerate(indices):
            source = self._arriving(z[:, j], int(index))
            z[:, j] = source.max() - source
        return z

    def _ranks(self, source: np.ndarray):
        """Ranks of the mean depth of every cell's neighbors, and its average."""
        work = self._transition() @ (np.max(source) - source)
        return midrank(work, device=self.device), float(work.mean())

    def chart(self, z: np.ndarray, index: int):
        """Ranks of arrival at one pole, averaged over neighborhoods, and the mean depth of the walk from it."""
        rank, eccentricity = self._ranks(self._arriving(z, index))
        return self.local.average(rank / (self.n + 1)), eccentricity

    def ranks(self, indices) -> np.ndarray:
        """Ranks of arrival at the nearest of the given cells, not averaged over neighborhoods."""
        start = np.asarray(indices, dtype=np.int64)
        if len(start) == 1:
            index = int(start[0])
            return self._ranks(self._arriving(self.log_green(index), index))[0]
        # The chance to reach the set at all: every member is a source of the same weight.
        rhs = np.zeros(self.n, dtype=np.float64)
        rhs[start] = self.scale[start]
        if self.factor is not None:
            u, status = self.factor.solve(rhs), 0
        elif self.device == "cuda" and self.n > 4096:
            matrix = self._a_gpu if isinstance(self._a_gpu, DeviceCSR) else self.matrix
            U, ok = _gpu_batched_cg(matrix, rhs[:, None], tol=EPS)
            u, status = U[:, 0], (0 if ok[0] else 1)
        else:
            u, status = cg(LinearOperator(self.matrix.shape, matvec=action(self.matrix, "cpu").__matmul__, dtype=float), rhs, rtol=EPS)
        z = None
        if not status and np.all(u > 0):
            residual = self.matrix @ u - rhs
            if np.max(np.abs(residual) / u) <= np.sqrt(EPS):
                z = np.log(u / self.scale)
        if z is None:
            # Exact multi-source log-resolvent fallback over the full root set (zero cap, exact row-order invariance)
            z = _log_resolvent(self.graph.p, start, self.decay)
        return self._ranks(z)[0]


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
        charts[:, j], eccentricity[j] = arrival.chart(Z[:, j], int(pole))
    profile = modes.right * modes.weights
    profile /= np.sqrt(squared_norm(profile))[:, None]
    k = tract_size(n)
    # Eccentricity reduces n observations, not the number of poles.
    # The heat response has derivative at most t; the sensitivity of its
    # retained subspace scales inversely with the first excluded gap.
    gamma = EPS * n / (1 - EPS * n)

    def error(size):
        return gamma * (size + modes.time + 1 / max(modes.edge_gap, gamma))

    origins = None
    matrix = getattr(arrival, '_a_gpu', None)
    if isinstance(matrix, DeviceCSR):
        from ._terminal import isolated

        origins = isolated(matrix.cp, charts, profile, k, eccentricity, error)
    if origins is None:
        multiplicity = [terminal_multiplicity(y, profile, k) for y in charts.T]
        score = eccentricity + np.log(multiplicity)
        classes = precision_groups(score, error(np.max(abs(score))))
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
