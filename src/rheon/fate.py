"""Finite-horizon causal terminal fate absorption with exact 0-D superlevel topological barrier."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.special import xlogy

from .arrival import _gpu_batched_cg
from .geometry import EPS, squared_norm
from .graph import Transfer, scale_csr_cols_inplace, scale_csr_rows_inplace, normalized
from .kinetic import Harmonics
from .solve import positive_factor


@dataclass
class Absorption:
    probabilities: np.ndarray
    sites: np.ndarray
    terminal_mass: np.ndarray
    rate: float

    @property
    def entropy(self):
        return -xlogy(self.probabilities, self.probabilities).sum(axis=1)


def _frame_error(modes):
    """Arithmetic resolution of the *whole* retained eigenspace.

    The Ritz solver resolves columns to n*eps. Against the omitted
    spectrum the sine for each column is bounded by its residual divided
    by its separation. The Frobenius norm combines those bounds; sqrt(2)
    turns a sine bound into a bound after optimal orthogonal alignment.
    Internal gaps and rotations are irrelevant for this comparison.
    """
    n = len(modes.degree)
    unit = n * EPS / (1.0 - n * EPS)
    distance = modes.values - modes.values[-1] + modes.edge_gap
    quotient = np.divide(unit, distance, out=np.ones_like(distance),
                         where=distance > unit)
    angle = min(1.0, np.linalg.norm(quotient))
    error = unit + np.sqrt(2.0) * angle
    # Duhamel on the Ritz frame: both heat semigroups are contractions.
    # The Frobenius residual of r columns is at most sqrt(r) times unit.
    thermal = error + modes.time * np.sqrt(modes.rank) * unit
    return error, thermal


def basins(modes: Harmonics, scalar):
    """Pivot profiles on the quotient distinguishable by observables."""
    sites, labels, _ = modes.observable(scalar)
    count = len(sites)
    n = len(labels)
    group = sparse.csr_matrix((np.ones(n), labels, np.arange(n + 1)), shape=(n, count))
    degree = group.T @ modes.degree
    # Normalized disjoint group indicators have operator norm one.
    frame = (group.T @ (modes.vectors * np.sqrt(modes.degree[:, None])))
    frame /= np.sqrt(degree[:, None])
    error, thermal = _frame_error(modes)
    norm = np.sqrt(squared_norm(frame))
    residual = frame.copy()
    pivots = []
    uncertainty = np.full(count, error)
    while len(pivots) < modes.rank:
        magnitude = np.sqrt(squared_norm(residual))
        best = np.max(magnitude - uncertainty)
        if pivots and best <= 0:
            break
        # Compare overlapping intervals, not the error in an arbitrary
        # individual frequency. Quotient order supplies the tie rule.
        j = int(np.flatnonzero(magnitude + uncertainty >= best)[0])
        pivots.append(j)
        if magnitude[j] <= uncertainty[j]:
            break
        unit = residual[j] / magnitude[j]
        residual -= (residual @ unit)[:, None] * unit
        # The distance to losing a selected direction is its least
        # singular value. Projecting rows into the remaining span can
        # amplify error by the inverse of this distance.
        least = np.linalg.svd(frame[pivots], compute_uv=False)[-1]
        uncertainty = error + norm * (error / max(error, least))
    heat = frame * modes.weights
    length = np.sqrt(squared_norm(heat))
    heat /= length[:, None]
    profiles = heat @ heat[pivots].T
    # A normalized row moves at most twice its relative perturbation.
    # A dot product of unit vectors moves by at most both row motions.
    radius = 2.0 * thermal / length
    delta = radius[:, None] + radius[pivots]
    high = (profiles - delta).max(axis=1, keepdims=True)
    chosen = (profiles + delta >= high).argmax(axis=1)
    used, chosen = np.unique(chosen, return_inverse=True)
    return chosen[labels], sites[np.array(pivots)[used]]


def mobility(graph: Transfer, u: np.ndarray, time: float):
    """Inverse rms displacement in one lifetime (stationary measure)."""
    w = graph.weight
    i = np.repeat(np.arange(len(u)), np.diff(w.indptr))
    du = u[w.indices] - u[i]
    variance = float(w.data @ (du * du) / graph.degree.sum())
    return 1.0 / np.sqrt(variance * time) if variance > 0 else 0.0


def tilted(graph: Transfer, u: np.ndarray, beta: float):
    """Tilt the edge midpoint distribution by a scalar potential."""
    z = beta * u / 2
    s = np.exp(z - z.max())
    w = graph.weight
    out = sparse.csr_matrix(
        (w.data.astype(np.float64, copy=True), w.indices, w.indptr),
        shape=w.shape,
        copy=False,
    )
    if out.nnz:
        scale_csr_cols_inplace(out.data, out.indices, s)
        scale_csr_rows_inplace(out.data, out.indptr, s)
    return out


def terminal_posterior(w, states, means, time):
    """Probability of seeing no forward exit in a Poisson interval."""
    flux = (states.T @ (w @ states)).toarray()
    change = means[None, :] - means[:, None]
    tol = EPS * len(means) * np.max(np.abs(means))
    advance = np.sum(flux * (change > tol), axis=1) / flux.sum(axis=1)
    return np.exp(-time * advance)


def terminals(mass):
    """Nearest integer posterior count, retaining every tied state."""
    number = max(1, int(np.rint(mass.sum())))
    last = np.partition(mass, -number)[-number]
    return np.flatnonzero(mass >= last - EPS * len(mass))


def _cell_graph_tip_barrier(phi: np.ndarray, graph_csr: sparse.csr_matrix, tips: dict[int, int], cand: np.ndarray) -> dict[int, float]:
    """Exact 0-D superlevel persistence barrier of candidate basin tips on the sparse cell graph.

    Runs in O(nnz + n log n) time with zero magic constants. Any internal stage basin
    sitting on a monotone uphill ramp into a strictly higher downstream terminal has
    barrier == 0.0 identically; true terminal branches separated by a fork saddle have
    strictly positive barrier > 0.0.
    """
    n = len(phi)
    if len(cand) <= 1:
        span = float(np.max(phi) - np.min(phi)) if n > 0 else 0.0
        return {int(k): span for k in cand}
    indptr, indices = graph_csr.indptr, graph_csr.indices
    tol = EPS * n * max(float(np.max(np.abs(phi))), 1.0)
    order = np.argsort(-phi, kind="mergesort")
    parent = np.arange(n, dtype=np.int32)
    best_c = np.full(n, -1, dtype=np.int32)
    v_to_ks: dict[int, list[int]] = {}
    barrier: dict[int, float] = {}
    p_min = float(np.min(phi))
    for k in cand:
        ki = int(k)
        vk = int(tips[ki])
        best_c[vk] = vk
        v_to_ks.setdefault(vk, []).append(ki)
        barrier[ki] = float(phi[vk] - p_min)
    active = np.zeros(n, dtype=bool)
    for u in order:
        ui = int(u)
        active[ui] = True
        s0, s1 = int(indptr[ui]), int(indptr[ui + 1])
        if s0 == s1:
            continue
        ru = ui
        while parent[ru] != ru:
            parent[ru] = parent[parent[ru]]
            ru = int(parent[ru])
        roots = [ru]
        for idx_nb in range(s0, s1):
            v = int(indices[idx_nb])
            if not active[v] or v == ui:
                continue
            rv = v
            while parent[rv] != rv:
                parent[rv] = parent[parent[rv]]
                rv = int(parent[rv])
            if rv not in roots:
                roots.append(rv)
        if len(roots) <= 1:
            continue
        with_c = [r for r in roots if best_c[r] >= 0]
        if len(with_c) <= 1:
            winner = with_c[0] if with_c else roots[0]
            for r in roots:
                if r != winner:
                    parent[r] = winner
        else:
            with_c.sort(key=lambda r: (-float(phi[best_c[r]]), int(best_c[r])))
            winner = with_c[0]
            top_v = int(best_c[winner])
            for r in roots:
                if r == winner:
                    continue
                if best_c[r] >= 0 and float(phi[best_c[r]]) < float(phi[top_v]) - tol:
                    bv = int(best_c[r])
                    bar = float(phi[bv] - phi[ui])
                    for kk in v_to_ks.get(bv, []):
                        if bar < barrier[kk]:
                            barrier[kk] = bar
                parent[r] = winner
    return barrier


def _safe_norm(v: np.ndarray) -> float:
    scale = float(np.max(np.abs(v))) if v.size else 0.0
    if scale == 0.0 or not np.isfinite(scale):
        return scale
    return scale * float(np.linalg.norm(v / scale))


def _normalized_cg(op, rhs: np.ndarray, tol: float, maxiter: int) -> tuple[np.ndarray, bool]:
    """Scale-free conjugate gradient keeping unit residual and direction vectors."""
    x = np.zeros_like(rhs, dtype=np.float64)
    gamma = _safe_norm(rhs)
    if not np.isfinite(gamma):
        return x, False
    if gamma <= tol:
        return x, True
    r_hat = rhs / gamma
    q_hat = r_hat.copy()
    rho = 1.0
    for _ in range(maxiter):
        aq = op @ q_hat
        delta = float(q_hat @ aq)
        if not np.isfinite(delta) or delta <= 0.0:
            return x, False
        step = rho / delta
        x += (gamma * step) * q_hat
        w = r_hat - step * aq
        eta = _safe_norm(w)
        if not np.isfinite(eta):
            return x, False
        gamma *= eta
        if gamma <= tol or eta == 0.0:
            return x, True
        r_hat = w / eta
        u = rho * r_hat + eta * q_hat
        nu = _safe_norm(u)
        if not np.isfinite(nu) or nu == 0.0:
            return x, False
        q_hat = u / nu
        rho /= nu
    return x, False


def committors(weight, accept, time, *, device: str = "cpu"):
    """Absorb at rate 1/time in the accepting regions and nowhere else."""
    n, targets = accept.shape
    if targets == 1:
        return np.ones((n, 1))
    h, d = normalized(weight)
    root = np.sqrt(d)
    rates = accept.toarray() / time
    total_rate = rates.sum(axis=1)
    op = (sparse.diags(1.0 + total_rate) - h).tocsr()
    rhs = rates * root[:, None]
    w_csr = weight.tocsr()
    q_mat = sparse.csr_matrix(
        (w_csr.data.astype(np.float64, copy=True), w_csr.indices, w_csr.indptr),
        shape=w_csr.shape,
        copy=False,
    )
    if q_mat.nnz:
        scale_csr_rows_inplace(q_mat.data, q_mat.indptr, 1.0 / d)
    max_deg = int(np.max(np.diff(q_mat.indptr))) if n else 0
    gamma_row = (max_deg + 2) * EPS
    diag_phys = 1.0 + total_rate
    root_min = float(root.min())
    maxiter = max(n, 1) * max(max_deg, 2)

    lu = positive_factor(op)
    if lu is not None:
        answer = lu.solve(rhs) / root[:, None]
    else:
        if device == "cuda" and n > 4096:
            answer, ok = _gpu_batched_cg(op, rhs, tol=EPS)
            for j in np.flatnonzero(~ok):
                tol_j = EPS * root_min * max(_safe_norm(rates[:, j]), 1.0)
                field, conv = _normalized_cg(op, rhs[:, j], tol_j, maxiter)
                if not conv:
                    raise ArithmeticError("Absorption equation did not converge")
                answer[:, j] = field
        else:
            answer = np.empty_like(rhs)
            for j in range(targets):
                tol_j = EPS * root_min * max(_safe_norm(rates[:, j]), 1.0)
                field, conv = _normalized_cg(op, rhs[:, j], tol_j, maxiter)
                if not conv:
                    raise ArithmeticError("Absorption equation did not converge")
                answer[:, j] = field
        answer /= root[:, None]

    # Physical-unit backward residual refinement (acts only when residual exceeds
    # floating-point roundoff for the longest row, repeating only while strictly decreasing).
    for j in range(targets):
        f = answer[:, j]
        res = rates[:, j] - diag_phys * f + q_mat @ f
        scale_eq = float(np.max(diag_phys * np.abs(f) + (q_mat @ np.abs(f)) + np.abs(rates[:, j])))
        err = float(np.max(np.abs(res)))
        thresh = gamma_row * max(scale_eq, 1.0)
        while err > thresh:
            corr_rhs = res * root
            if lu is not None:
                dy = lu.solve(corr_rhs)
            else:
                tol_c = EPS * root_min * max(_safe_norm(res), EPS)
                dy, conv = _normalized_cg(op, corr_rhs, tol_c, maxiter)
                if not conv:
                    break
            cand = f + dy / root
            cand_res = rates[:, j] - diag_phys * cand + q_mat @ cand
            cand_err = float(np.max(np.abs(cand_res)))
            if not np.isfinite(cand_err) or cand_err >= err:
                break
            f, res, err = cand, cand_res, cand_err
            scale_eq = float(np.max(diag_phys * np.abs(f) + (q_mat @ np.abs(f)) + np.abs(rates[:, j])))
            thresh = gamma_row * max(scale_eq, 1.0)
        answer[:, j] = f

    tol = np.sqrt(EPS)
    if (not np.isfinite(answer).all() or answer.min() < -tol
            or np.max(abs(answer.sum(axis=1) - 1.0)) > tol):
        raise ArithmeticError("Absorption solution failed mass conservation")
    np.maximum(answer, 0.0, out=answer)
    answer /= answer.sum(axis=1, keepdims=True)
    return answer


def fates(
    graph: Transfer,
    modes: Harmonics,
    potential: np.ndarray,
    *,
    oriented: bool,
    root_indices: list[int] | np.ndarray | None = None,
    device: str = "cpu",
) -> Absorption:
    """Causal forward finite-horizon absorption into topologically separated terminal basins.

    Internal stage clusters lying on a monotone uphill ramp into a downstream terminal
    have zero 0-D superlevel persistence barrier on the cell graph and are collapsed
    automatically before solving the forward absorption equations (zero magic constants).
    """
    n = len(potential)
    scalar = potential if oriented else abs(potential - 0.5)
    labels, leaders = basins(modes, scalar)
    count = len(leaders)
    one = sparse.csr_matrix((np.ones(n), labels, np.arange(n + 1)), shape=(n, count))
    means = np.asarray(one.T @ (graph.degree * potential)).ravel() / np.asarray(one.T @ graph.degree).ravel()
    beta = mobility(graph, potential, modes.time)
    w_coo = graph.weight.tocoo()
    prob = np.zeros((n, count))
    mass = np.zeros(count)
    used = np.zeros(count, bool)
    signs = (1.0,) if oriented else (-1.0, 1.0)
    root_basins: set[int] = set()
    if oriented and root_indices is not None:
        root_basins = {int(labels[int(r)]) for r in np.atleast_1d(root_indices)}
    for sign in signs:
        weight = tilted(graph, potential, sign * beta)
        s_means = sign * means
        s_phi = sign * potential
        posterior = terminal_posterior(weight, one, s_means, modes.time)
        flux_u = (one.T @ (graph.weight @ one)).toarray()
        np.fill_diagonal(flux_u, 0.0)
        flux_tot = flux_u.sum(axis=1)
        tol_m = EPS * count * max(float(np.max(np.abs(s_means))), 1.0)
        up_flux = np.sum(flux_u * ((s_means[None, :] - s_means[:, None]) > tol_m), axis=1)
        up_frac = np.divide(up_flux, flux_tot, out=np.zeros(count), where=flux_tot > 0.0)
        cand = np.flatnonzero((posterior > 0.5) & (up_frac < 0.5))
        if not len(cand):
            cand = np.array([int(np.argmax(posterior))], dtype=int)
        if len(cand) >= 2:
            has_higher = np.zeros(n, dtype=bool)
            if w_coo.nnz:
                np.logical_or.at(
                    has_higher,
                    w_coo.row,
                    s_means[labels[w_coo.col]] > s_means[labels[w_coo.row]],
                )
            tips = {}
            for k in cand:
                ki = int(k)
                in_k = np.flatnonzero(labels == ki)
                if len(in_k):
                    interior = in_k[~has_higher[in_k]]
                    pool = interior if len(interior) else in_k
                    tips[ki] = int(pool[int(np.argmax(s_phi[pool]))])
                else:
                    tips[ki] = int(leaders[ki])
            bar = _cell_graph_tip_barrier(s_phi, graph.weight, tips, cand)
            tol = EPS * n * max(float(np.max(np.abs(s_phi))), 1.0)
            selected = np.array([int(k) for k in cand if bar[int(k)] > tol], dtype=int)
            if len(selected) == 0:
                selected = np.array([int(cand[int(np.argmax(s_means[cand]))])], dtype=int)
        else:
            selected = cand
        if root_basins and len(selected) >= 2:
            sel_nr = np.array([k for k in selected if int(k) not in root_basins], dtype=int)
            if len(sel_nr) >= 1:
                selected = sel_nr
        prob[:, selected] += committors(weight, one[:, selected], modes.time, device=device)
        mass += posterior
        used[selected] = True
    return Absorption(prob[:, used] / len(signs), leaders[used], mass[used] / len(signs), beta)
