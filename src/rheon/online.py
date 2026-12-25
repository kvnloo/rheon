"""Frozen local interpolation and symmetric conformal density ranking."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist

from .device import cuda_array
from .geometry import EPS, Projection, blocks, dense, observations, squared_norm
from .graph import _exact_sqdist_shortlist, nearest, tract_size


def _fractional_shell(dist, k, tolerance):
    """Indices, unit-mass weights and boundary of a k-point empirical ball."""
    high = np.partition(dist, k - 1)[k - 1]
    core = dist < high - tolerance
    shell = np.abs(dist - high) <= tolerance
    idx = np.flatnonzero(core | shell)
    fraction = (k - int(core.sum())) / int(shell.sum())
    weights = np.where(core[idx], 1.0, fraction) / k
    return idx, weights, high


def _relative_spread(variance, radius2):
    variance = np.asarray(variance)
    spread = np.divide(variance, radius2, out=np.ones_like(variance), where=radius2 > 0)
    return np.clip(spread, 0.0, 1.0)


@dataclass
class Calibration:
    x: np.ndarray
    k: int
    previous: np.ndarray
    radius: np.ndarray
    shift: np.ndarray
    variance: np.ndarray
    shell_mean: np.ndarray
    equal: np.ndarray
    score: np.ndarray
    sorted_score: np.ndarray
    error: float

    @classmethod
    def fit(cls, x, *, device="cpu"):
        """Precompute the leave-one-out tracts *before* query insertion."""
        n, d = x.shape
        k = tract_size(n + 1)
        if k >= n or k < 2:
            raise ValueError("Full conformal calibration needs four reference rows")
        error = 8 * EPS * (d + 2) * np.max(squared_norm(x))
        count = min(k + 1, n - 1)
        cp = cuda_array(device)
        reduced = None
        if cp is not None:
            from ._survey import moments

            reduced = moments(cp, x, k)
        if reduced is not None:
            (previous, high, after, variance), (shift, means) = reduced
            equal = np.full(n, 0.5)
            ties = (high - previous <= error) | (after - high <= error)
        else:
            indices, distance = nearest(x, count, device=device)
            high = distance[:, k - 1].copy()
            previous = distance[:, k - 2].copy()
            shift = np.empty_like(x)
            means = np.empty_like(x)
            equal = np.empty(n)
            variance = np.empty(n)
            if device == "cuda" and n > 4096 and d > 0 and cp is None:
                import torch
                with torch.no_grad():
                    x_g = torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float64, device="cuda")
                    sub = max(1, (64 * 1024 * 1024) // max(1, k * d * 8))
                    for s0 in range(0, n, sub):
                        s1 = min(n, s0 + sub)
                        ix_g = torch.as_tensor(indices[s0:s1, :k], dtype=torch.long, device="cuda")
                        rows_g = x_g[ix_g]
                        ctr_g = rows_g.mean(dim=1)
                        shift[s0:s1] = (x_g[s0:s1] - ctr_g).cpu().numpy()
                        diff_g = rows_g - ctr_g[:, None, :]
                        variance[s0:s1] = ((diff_g * diff_g).sum(dim=(1, 2)) / k).cpu().numpy()
                        means[s0:s1] = rows_g[:, -1, :].cpu().numpy()
                        equal[s0:s1] = 0.5
                    del x_g
            else:
                for sl in blocks(n, k * d):
                    ix = indices[sl, :k]
                    rows = x[ix]
                    centers = rows.mean(axis=1)
                    shift[sl] = x[sl] - centers
                    differences = rows - centers[:, None, :]
                    variance[sl] = np.einsum("ijk,ijk->i", differences, differences) / k
                    means[sl] = rows[:, -1]
                    equal[sl] = 0.5
            ties = high - previous <= error
            if count > k:
                ties |= distance[:, k] - high <= error
        for row in np.flatnonzero(ties):
            dist = squared_norm(x - x[row])
            dist[row] = np.inf
            ix, prob, cut = _fractional_shell(dist, k, error)
            border = np.abs(dist[ix] - cut) <= error
            means[row] = x[ix[border]].mean(axis=0)
            equal[row] = k * prob[border].sum() / (border.sum() + 1)
            center = prob @ x[ix]
            shift[row] = x[row] - center
            variance[row] = prob @ squared_norm(x[ix] - center)
        score = _relative_spread(variance, high)
        return cls(x, k, previous, high, shift, variance, means, equal,
                   score, np.sort(score), error)

    def insert(self, q, residual2, dist):
        """Return the affected scores after insertion (one independent query)."""
        near, prob, high = _fractional_shell(dist, self.k, self.error)
        offset = self.x[near] - self.x[near[0]]
        center = prob @ offset
        spread = prob @ squared_norm(offset - center)
        if high <= self.error * EPS * (self.x.shape[1] + 2):
            high = 0.0
        value = float(_relative_spread(spread, high))
        ix = np.flatnonzero(dist <= self.radius + self.error)
        border = self.radius[ix]
        z = dist[ix]
        amount = np.where(z < border - self.error, 1.0, self.equal[ix]) / self.k
        delta = (self.shell_mean[ix] - q) * amount[:, None]
        displacement = np.einsum("ij,ij->i", self.shift[ix], delta)
        change = (amount * (z - border) - 2 * displacement
                  - squared_norm(delta) - amount**2 * residual2)
        variance = self.variance[ix] + change
        updated = _relative_spread(variance, np.clip(z, self.previous[ix], border))
        return value, ix, updated

    def _pvalues_exact_block(self, queries, residual2, tol):
        """Exact direct-distance fallback for tiny inputs."""
        n = len(self.x)
        p = np.empty(len(queries), dtype=np.float64)
        for sl in blocks(len(queries), n):
            cost = cdist(queries[sl], self.x, "sqeuclidean")
            cost += residual2[sl, None]
            for offset, dist in enumerate(cost):
                i = sl.start + offset
                value, ix, changed = self.insert(queries[i], residual2[i], dist)
                bound = value + tol
                count = self.sorted_score.searchsorted(bound, side="right")
                count += np.count_nonzero(changed <= bound)
                count -= np.count_nonzero(self.score[ix] <= bound)
                p[i] = (count + 1.0) / (n + 1.0)
        return p

    def pvalues(self, queries, residual2, *, device="cpu"):
        """Full conformal upper-tail p-values with conservative ties.

        The CUDA backends can screen forward and reverse neighborhoods
        in the same product. Candidate distances are then taken directly.
        Include the residual before testing for ties in every backend.
        """
        m = len(queries)
        if m == 0:
            return np.empty(0, dtype=np.float64)
        n, d = self.x.shape
        tol = 8 * EPS * (d + self.k + 2)
        if d == 0 or n * m <= 65536:
            return self._pvalues_exact_block(queries, residual2, tol)

        k = self.k
        count_nn = min(k + 1, n)
        eps_zero = self.error * EPS * (d + 2)

        if device == "cuda" and cuda_array(device) is None:
            import math
            import torch

            with torch.no_grad():
                cache = getattr(self, "_gpu_cache", None)
                if cache is None:
                    x64 = torch.as_tensor(np.ascontiguousarray(self.x), dtype=torch.float64, device="cuda")
                    cache = dict(
                        x64=x64,
                        x64_T=x64.T.contiguous(),
                        xn64=(x64 * x64).sum(dim=1),
                        rad=torch.as_tensor(self.radius, dtype=torch.float64, device="cuda"),
                        prev=torch.as_tensor(self.previous, dtype=torch.float64, device="cuda"),
                        eq=torch.as_tensor(self.equal, dtype=torch.float64, device="cuda"),
                        shift=torch.as_tensor(np.ascontiguousarray(self.shift), dtype=torch.float64, device="cuda"),
                        var=torch.as_tensor(self.variance, dtype=torch.float64, device="cuda"),
                        smean=torch.as_tensor(np.ascontiguousarray(self.shell_mean), dtype=torch.float64, device="cuda"),
                        score=torch.as_tensor(self.score, dtype=torch.float64, device="cuda"),
                        max_x=float(np.max(np.abs(self.x), initial=0.0)),
                    )
                    self._gpu_cache = cache

                x64 = cache["x64"]
                rad_g, prev_g, eq_g = cache["rad"], cache["prev"], cache["eq"]
                shift_g, var_g, smean_g, score_g = cache["shift"], cache["var"], cache["smean"], cache["score"]
                rad_tol_g = rad_g + self.error

                max_abs = float(max(cache["max_x"], np.max(np.abs(queries), initial=0.0)))
                f32 = np.finfo(np.float32)
                g32 = (d + 4) * float(f32.eps)
                use_f32 = False
                if max_abs > 0.0 and np.isfinite(max_abs) and 2.0 * g32 < 0.25:
                    exp_sc = int(np.frexp(max_abs)[1])
                    if abs(exp_sc) < 400:
                        use_f32 = True
                if use_f32:
                    if cache.get("f32_exp") != exp_sc:
                        x32 = (x64 * float(np.ldexp(1.0, -exp_sc))).to(torch.float32)
                        cache["f32_exp"] = exp_sc
                        cache["x32_T"] = x32.T.contiguous()
                        cache["xn32"] = (x32 * x32).sum(dim=1)
                        cache["max_xn32"] = float(cache["xn32"].max().item())
                        cache["rad32"] = (rad_tol_g * float(np.ldexp(1.0, -2 * exp_sc))).to(torch.float32)
                    x32_T = cache["x32_T"]
                    xn32 = cache["xn32"]
                    max_xn32 = cache["max_xn32"]
                    rad32 = cache["rad32"]
                    ef32 = float(4.0 * g32 / (1.0 - g32))
                    ea32 = float(8.0 * d * float(f32.eps))
                    keep_base = min(n, count_nn + max(16, math.isqrt(count_nn) + 1))

                gamma = (d + 3) * EPS
                err_fac = 4.0 * gamma / max(1.0 - gamma, 0.5)
                q_all_g = torch.as_tensor(np.ascontiguousarray(queries), dtype=torch.float64, device="cuda")
                r2_all_g = torch.as_tensor(np.ascontiguousarray(residual2), dtype=torch.float64, device="cuda")
                sorted_score_g = torch.as_tensor(self.sorted_score, dtype=torch.float64, device="cuda")

                q_val_g = torch.empty(m, dtype=torch.float64, device="cuda")
                tied_mask = np.zeros(m, dtype=bool)
                rev_pairs_q = []
                rev_pairs_r = []

                for sl in blocks(m, n, item_bytes=8 if use_f32 else 16):
                    q_blk_g = q_all_g[sl]
                    r2_blk_g = r2_all_g[sl]
                    m_sl = q_blk_g.shape[0]
                    if use_f32 and keep_base < n:
                        q32 = (q_blk_g * float(np.ldexp(1.0, -exp_sc))).to(torch.float32)
                        qn32 = (q32 * q32).sum(dim=1)
                        r2_32 = (r2_blk_g * float(np.ldexp(1.0, -2 * exp_sc))).to(torch.float32)
                        # Single FP32 GEMM tile serves BOTH forward k+1 AND reverse affected balls!
                        dist32 = torch.addmm(xn32[None, :], q32, x32_T, alpha=-2.0)
                        dist32.add_(qn32[:, None])
                        # Forward top-(keep_base+1)
                        span = min(keep_base + 1, n)
                        vals, pos = torch.topk(dist32, span, largest=False, dim=1)
                        row_err = ef32 * (qn32 + max_xn32) + ea32
                        unc = (vals[:, keep_base] - row_err) <= (vals[:, count_nn - 1] + row_err)
                        top_cand = pos[:, :keep_base]
                        # Reverse candidate screen on the EXACT SAME dist32 tile!
                        scale32 = qn32[:, None] + xn32[None, :]
                        cand = torch.nonzero(dist32 + r2_32[:, None] <= rad32[None, :] + ef32 * scale32 + ea32, as_tuple=False)
                        del dist32, q32, qn32, r2_32, scale32, vals, pos

                        # Exact FP64 forward distances on shortlisted candidates
                        sq_cand = _exact_sqdist_shortlist(x64, q_blk_g, top_cand)
                        sq_b, ord_b = torch.topk(sq_cand, count_nn, largest=False, dim=1)
                        nn_sq_g, ord_s = torch.sort(sq_b, dim=1)
                        nn_ix_g = torch.gather(torch.gather(top_cand, 1, ord_b), 1, ord_s)
                        del top_cand, sq_cand, sq_b, ord_b, ord_s

                        unc_rows = torch.nonzero(unc, as_tuple=False).view(-1)
                        if len(unc_rows):
                            qu = q_blk_g[unc_rows]
                            c64 = torch.addmm(cache["xn64"][None, :], qu, cache["x64_T"], alpha=-2.0)
                            tu = torch.topk(c64, count_nn, largest=False, dim=1).indices
                            del c64
                            du = x64[tu] - qu[:, None, :]
                            du.square_()
                            squ, ou = torch.sort(du.sum(dim=2), dim=1)
                            nn_ix_g[unc_rows] = torch.gather(tu, 1, ou)
                            nn_sq_g[unc_rows] = squ
                    else:
                        qn64 = (q_blk_g * q_blk_g).sum(dim=1)
                        dist64 = torch.addmm(cache["xn64"][None, :], q_blk_g, cache["x64_T"], alpha=-2.0)
                        dist64.add_(qn64[:, None])
                        top_ix = torch.topk(dist64, count_nn, largest=False, dim=1).indices
                        scale64 = qn64[:, None] + cache["xn64"][None, :]
                        cand = torch.nonzero(dist64 + r2_blk_g[:, None] <= rad_tol_g[None, :] + err_fac * scale64, as_tuple=False)
                        del dist64, qn64, scale64
                        sub_step = max(1, (128 * 1024 * 1024) // max(1, count_nn * d * 8))
                        sq_all = torch.empty((m_sl, count_nn), dtype=torch.float64, device="cuda")
                        for s0 in range(0, m_sl, sub_step):
                            s1 = min(m_sl, s0 + sub_step)
                            diff = x64[top_ix[s0:s1]] - q_blk_g[s0:s1, None, :]
                            diff.square_()
                            sq_all[s0:s1] = diff.sum(dim=2)
                            del diff
                        nn_sq_g, ord_s = torch.sort(sq_all, dim=1)
                        nn_ix_g = torch.gather(top_ix, 1, ord_s)

                    # Compute q_val on GPU directly for all clear (untied) rows!
                    # Test ties only after adding the out-of-span distance:
                    # two previously distinct endpoints may now round together.
                    high_g = nn_sq_g[:, k - 1] + r2_blk_g
                    prev_g_q = nn_sq_g[:, k - 2] + r2_blk_g
                    tied_g = (high_g - prev_g_q) <= self.error
                    if count_nn > k:
                        tied_g |= (nn_sq_g[:, k] + r2_blk_g - high_g) <= self.error
                    tied_mask[sl] = tied_g.cpu().numpy()

                    clear_idx = torch.nonzero(~tied_g, as_tuple=False).view(-1)
                    if len(clear_idx):
                        sub_q = max(1, (64 * 1024 * 1024) // max(1, k * d * 8))
                        for c0 in range(0, len(clear_idx), sub_q):
                            rc = clear_idx[c0:c0 + sub_q]
                            pts = x64[nn_ix_g[rc, :k]]
                            pts = pts - pts[:, :1, :]
                            ctr = pts.mean(dim=1, keepdim=True)
                            pts.sub_(ctr)
                            pts.square_()
                            sp_q = pts.sum(dim=(1, 2)) / k
                            h_eff = high_g[rc]
                            h_eff = torch.where(h_eff <= eps_zero, torch.zeros_like(h_eff), h_eff)
                            qv = torch.where(h_eff > 0.0, sp_q / torch.clamp(h_eff, min=1e-300), torch.ones_like(sp_q))
                            q_val_g[sl.start + rc] = torch.clamp(qv, 0.0, 1.0)
                            del pts

                    if int(cand.shape[0]) > 0:
                        rev_pairs_q.append(cand[:, 0] + sl.start)
                        rev_pairs_r.append(cand[:, 1])

                # Exact host fallback ONLY for rare tied-shell queries
                if np.any(tied_mask):
                    tied_rows = np.flatnonzero(tied_mask)
                    qv_tied = np.empty(len(tied_rows), dtype=np.float64)
                    for tsl in blocks(len(tied_rows), n):
                        rt = tied_rows[tsl]
                        cost_t = cdist(queries[rt], self.x, "sqeuclidean") + residual2[rt, None]
                        for off, dist in enumerate(cost_t):
                            near, prob, high = _fractional_shell(dist, k, self.error)
                            offset = self.x[near] - self.x[near[0]]
                            center = prob @ offset
                            spread = prob @ squared_norm(offset - center)
                            if high <= eps_zero:
                                high = 0.0
                            qv_tied[tsl.start + off] = float(_relative_spread(spread, high))
                    q_val_g[torch.as_tensor(tied_rows, dtype=torch.long, device="cuda")] = torch.as_tensor(qv_tied, dtype=torch.float64, device="cuda")

                bounds_g = q_val_g + tol
                counts_g = torch.searchsorted(sorted_score_g, bounds_g, side="right").to(torch.int64)

                # Apply exact FP64 reverse-ball updates on GPU
                for qi_all, ri_all in zip(rev_pairs_q, rev_pairs_r):
                    n_cand = int(qi_all.shape[0])
                    step = max(1, (64 * 1024 * 1024) // max(1, d * 24))
                    for c0 in range(0, n_cand, step):
                        c1 = min(n_cand, c0 + step)
                        qi_c = qi_all[c0:c1]
                        ri_c = ri_all[c0:c1]
                        q_c = q_all_g[qi_c]
                        r2_c = r2_all_g[qi_c]
                        diff_c = x64[ri_c] - q_c
                        diff_c.square_()
                        z_c = diff_c.sum(dim=1) + r2_c
                        del diff_c
                        keep_c = z_c <= rad_tol_g[ri_c]
                        if not bool(keep_c.any()):
                            continue
                        qi_k = qi_c[keep_c]
                        ri_k = ri_c[keep_c]
                        q_k = q_c[keep_c]
                        r2_k = r2_c[keep_c]
                        z_k = z_c[keep_c]
                        border_k = rad_g[ri_k]
                        amt_k = torch.where(z_k < border_k - self.error, torch.ones_like(z_k), eq_g[ri_k]) / k
                        delta_k = (smean_g[ri_k] - q_k) * amt_k[:, None]
                        disp_k = (shift_g[ri_k] * delta_k).sum(dim=1)
                        delta_k.square_()
                        dn2_k = delta_k.sum(dim=1)
                        del delta_k
                        chg_k = amt_k * (z_k - border_k) - 2.0 * disp_k - dn2_k - (amt_k * amt_k) * r2_k
                        var_k = var_g[ri_k] + chg_k
                        rad_new = torch.clamp(z_k, min=prev_g[ri_k], max=border_k)
                        upd_k = torch.where(rad_new > 0.0, var_k / torch.clamp(rad_new, min=1e-300), torch.ones_like(var_k))
                        upd_k = torch.clamp(upd_k, 0.0, 1.0)
                        b_k = bounds_g[qi_k]
                        diff_cnt = (upd_k <= b_k).to(torch.int64) - (score_g[ri_k] <= b_k).to(torch.int64)
                        counts_g.index_add_(0, qi_k, diff_cnt)

                return (counts_g.cpu().numpy() + 1.0) / (n + 1.0)

        # An integer product screens both directions. Only the exact
        # forward contacts and the per-query change in rank survive a slab.
        cp = cuda_array(device)
        if cp is not None:
            from ._survey import moments

            reduced = moments(cp, self.x, k, query=queries, table=self,
                              residual=residual2, tolerance=tol)
            if reduced is not None:
                (previous, high, after, spread), delta, repeat = reduced
                radius = high + residual2
                repeat |= (radius - (previous + residual2) <= self.error)
                repeat |= (after + residual2 - radius <= self.error)
                value = _relative_spread(spread, np.where(radius <= eps_zero, 0., radius))
                bounds = value + tol
                left = self.sorted_score.searchsorted(bounds - tol, side="left")
                right = self.sorted_score.searchsorted(bounds + tol, side="right")
                repeat |= left != right
                count = self.sorted_score.searchsorted(bounds, side="right")
                probabilities = (count + delta + 1.0) / (n + 1.0)
                if repeat.any():
                    probabilities[repeat] = self._pvalues_exact_block(queries[repeat], residual2[repeat], tol)
                return probabilities

        # Host path: exact forward neighbors and a BLAS screen for reverse balls.
        nn_idx, nn_sq = nearest(self.x, count_nn, query=queries, device=device)
        high_sq = nn_sq[:, k - 1] + residual2
        prev_sq = nn_sq[:, k - 2] + residual2
        tied = (high_sq - prev_sq) <= self.error
        if count_nn > k:
            tied |= (nn_sq[:, k] + residual2 - high_sq) <= self.error

        q_val = np.empty(m, dtype=np.float64)
        clear = np.flatnonzero(~tied)
        for sl in blocks(len(clear), k * d):
            rows_c = clear[sl]
            pts = self.x[nn_idx[rows_c, :k]]
            pts = pts - pts[:, :1, :]
            ctr = pts.mean(axis=1, keepdims=True)
            diff = pts - ctr
            spread = np.einsum("ijk,ijk->i", diff, diff) / k
            h_eff = high_sq[rows_c]
            h_eff = np.where(h_eff <= eps_zero, 0.0, h_eff)
            q_val[rows_c] = _relative_spread(spread, h_eff)

        if np.any(tied):
            tied_rows = np.flatnonzero(tied)
            for sl in blocks(len(tied_rows), n):
                rows_t = tied_rows[sl]
                cost_t = cdist(queries[rows_t], self.x, "sqeuclidean") + residual2[rows_t, None]
                for off, dist in enumerate(cost_t):
                    near, prob, high = _fractional_shell(dist, k, self.error)
                    offset = self.x[near] - self.x[near[0]]
                    center = prob @ offset
                    spread = prob @ squared_norm(offset - center)
                    if high <= eps_zero:
                        high = 0.0
                    q_val[rows_t[off]] = float(_relative_spread(spread, high))

        bounds = q_val + tol
        counts = self.sorted_score.searchsorted(bounds, side="right").astype(np.int64)
        gamma = (d + 3) * EPS
        err_fac = 4.0 * gamma / max(1.0 - gamma, 0.5)
        x_norm = squared_norm(self.x)
        q_norm = squared_norm(queries)

        for sl in blocks(m, n, item_bytes=16):
            q_blk = queries[sl]
            qn_blk = q_norm[sl]
            r2_blk = residual2[sl]
            scale = qn_blk[:, None] + x_norm[None, :]
            est = scale - 2.0 * (q_blk @ self.x.T) + r2_blk[:, None]
            qi_local, ri_all = np.nonzero(est <= (self.radius + self.error)[None, :] + err_fac * scale)
            del scale, est
            if not len(qi_local):
                continue
            qi_global = sl.start + qi_local
            z_all = np.empty(len(qi_local), dtype=np.float64)
            for csl in blocks(len(qi_local), max(d, 8)):
                diff_c = self.x[ri_all[csl]] - queries[qi_global[csl]]
                z_all[csl] = np.einsum("ij,ij->i", diff_c, diff_c) + residual2[qi_global[csl]]
            keep = z_all <= self.radius[ri_all] + self.error
            if not np.any(keep):
                continue
            qi_g = qi_global[keep]
            ri = ri_all[keep]
            z = z_all[keep]
            border = self.radius[ri]
            amount = np.where(z < border - self.error, 1.0, self.equal[ri]) / k
            updated = np.empty(len(ri), dtype=np.float64)
            for csl in blocks(len(ri), max(d, 8)):
                ri_c = ri[csl]
                qi_c = qi_g[csl]
                amt_c = amount[csl]
                delta_c = (self.shell_mean[ri_c] - queries[qi_c]) * amt_c[:, None]
                disp_c = np.einsum("ij,ij->i", self.shift[ri_c], delta_c)
                dn2_c = np.einsum("ij,ij->i", delta_c, delta_c)
                chg_c = (amt_c * (z[csl] - border[csl]) - 2.0 * disp_c
                         - dn2_c - (amt_c * amt_c) * residual2[qi_c])
                var_c = self.variance[ri_c] + chg_c
                updated[csl] = _relative_spread(var_c, np.clip(z[csl], self.previous[ri_c], border[csl]))
            b_pair = bounds[qi_g]
            add_cnt = (updated <= b_pair).astype(np.int64)
            sub_cnt = (self.score[ri] <= b_pair).astype(np.int64)
            np.add.at(counts, qi_g, add_cnt - sub_cnt)

        return (counts + 1.0) / (n + 1.0)


def projected_queries(projection: Projection, x):
    """Separate new coordinates from distance outside the fitted span."""
    x = observations(x)
    n, d = x.shape
    if d != len(projection.center):
        raise ValueError("Expected the fitted number of features")
    if d == 0:
        return np.empty((n, 0), dtype=np.float64), np.zeros(n, dtype=np.float64)
    scores = np.empty((n, len(projection.values)))
    residual = np.empty(n)
    for sl in blocks(n, d):
        if not len(projection.values):
            residual[sl] = np.any(dense(x[sl]) != projection.center, axis=1)
            continue
        raw = projection.standardize(x[sl])
        scores[sl] = raw @ projection.axes
        if len(projection.values) == d:
            residual[sl] = 0.0
        else:
            fitted = scores[sl] @ projection.axes.T
            length = (d + len(projection.values)) * EPS
            gamma = length / (1 - length)
            distance = squared_norm(raw - fitted)
            residual[sl] = np.where(distance <= gamma**2 * squared_norm(raw),
                                    0.0, distance)
    return scores, residual


def interpolation(metric, queries):
    """Yield local Shepard weights, singular at a fitted observation."""
    n, d = metric.shape
    radius2 = np.max(squared_norm(metric))
    k = tract_size(n)
    gamma = EPS * max(n, d)
    for sl in blocks(len(queries), n):
        cost = cdist(queries[sl], metric, "sqeuclidean")
        for offset, dist in enumerate(cost):
            exact = np.flatnonzero(dist <= 4 * gamma**2 * radius2)
            if len(exact):
                if np.all(metric[exact] == metric[exact[0]]):
                    exact = exact[:1]
                yield sl.start + offset, exact, np.full(len(exact), 1 / len(exact))
                continue
            error = 8 * EPS * (d + 2) * radius2
            ix, w, _ = _fractional_shell(dist, k, error)
            w /= dist[ix]
            yield sl.start + offset, ix, w / w.sum()


def shares(metric, queries, *, device="cpu"):
    """Yield, for blocks of queries, the k nearest fitted rows and their weights: inverse squared distances, or one for an exact copy."""
    n, d = metric.shape
    k = tract_size(n)
    radius2 = np.max(squared_norm(metric))
    error, copy = 8 * EPS * (d + 2) * radius2, 4 * (EPS * max(n, d))**2 * radius2
    for sl in blocks(len(queries), 8 * (k + 1)):
        index, distance = nearest(metric, min(k + 1, n), query=queries[sl], device=device)
        same = distance <= copy
        unclear = np.count_nonzero(same, axis=1) > 1
        for j in (1, k):
            if j < distance.shape[1]:
                unclear |= distance[:, j] - distance[:, j - 1] <= error
        index, distance, same = index[:, :k], distance[:, :k], same[:, :k]
        with np.errstate(divide="ignore", invalid="ignore"):
            weight = np.where(same.any(axis=1)[:, None], same, 1 / distance)
            weight /= weight.sum(axis=1)[:, None]
        weight[unclear] = np.nan
        yield sl, index, weight
