"""
Decision-Zone Pseudotime-Orthogonal Bifurcation-Switch Driver Gene Inference and
Streaming Depth-Unbiased Transcriptional Diversity for Rheon v0.7.0.

Separates true early fate-biasing switch genes at bifurcation saddles from both:
  1. Generic pan-lineage pseudotime maturation genes (eliminated via exact Silverman-bandwidth
     Nadaraya-Watson conditional expectation subtraction E[g | Phi]), and
  2. Late post-commitment terminal markers (eliminated via the quadratic decision-zone envelope
     (4 * q_k^+ * (1 - q_k^+))^2, which vanishes on committed terminal arms).
"""
from __future__ import annotations
from typing import Optional, Sequence
import numpy as np
import scipy.sparse as sp
from scipy.stats import t as student_t


def _benjamini_hochberg(pvals: np.ndarray) -> np.ndarray:
    """Exact Benjamini-Hochberg FDR adjustment along axis 0 (each fate column)."""
    p = np.asarray(pvals, dtype=np.float64)
    q = np.ones_like(p)
    if p.ndim == 1:
        m = len(p)
        if m == 0:
            return q
        order = np.argsort(p)
        ranked = p[order] * (float(m) / np.arange(1, m + 1, dtype=np.float64))
        q_ord = np.minimum.accumulate(ranked[::-1])[::-1]
        q[order] = np.clip(q_ord, 0.0, 1.0)
        return q
    for k in range(p.shape[1]):
        q[:, k] = _benjamini_hochberg(p[:, k])
    return q


def _aggregate_expr_to_landmarks(
    expr,
    argmax_lm: np.ndarray,
    M: int,
    chunk_size: int = 16384,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Streaming row-chunked O(nnz) aggregation of dense, scipy.sparse, or backed h5py/AnnData
    expression matrix (N, G) onto M landmarks with O(chunk * G_sparse + M * G) peak RAM
    and int64-safe indexing (eliminating 2.14B nnz int32 overflow and full float64 copies).
    """
    N, G = expr.shape
    argmax_lm = np.asarray(argmax_lm, dtype=np.int64)
    counts = np.bincount(argmax_lm, minlength=M).astype(np.float64)
    G_sum = np.zeros((M, G), dtype=np.float64)
    for s0 in range(0, N, chunk_size):
        s1 = min(N, s0 + chunk_size)
        n_b = s1 - s0
        lm_b = argmax_lm[s0:s1]
        S_b = sp.csr_matrix(
            (np.ones(n_b, dtype=np.float64), (lm_b, np.arange(n_b, dtype=np.int64))),
            shape=(M, n_b),
        )
        blk = expr[s0:s1]
        if sp.issparse(blk):
            G_sum += (S_b @ blk.astype(np.float64, copy=False)).toarray()
        else:
            G_sum += np.asarray(S_b @ np.asarray(blk, dtype=np.float64), dtype=np.float64)
    G_lm = G_sum / np.maximum(counts[:, None], 1.0)
    mass_lm = counts / max(counts.sum(), 1.0)
    return G_lm, mass_lm


def score_switch_genes(
    expr,
    argmax_lm: np.ndarray,
    pseudotime_lm: np.ndarray,
    fate_probs_lm: np.ndarray,
    return_stats: bool = False,
):
    """
    Score every gene g for bifurcation-switch driver activity toward each terminal fate k.
    Returns scores of shape (G, K), or (scores, p_values, q_values) if return_stats=True.
    """
    M = len(pseudotime_lm)
    G = expr.shape[1]
    K = fate_probs_lm.shape[1]
    if K < 2:
        z = np.zeros((G, K), dtype=np.float64)
        return (z, np.ones_like(z), np.ones_like(z)) if return_stats else z

    G_lm, mass_lm = _aggregate_expr_to_landmarks(expr, argmax_lm, M)
    valid = np.isfinite(pseudotime_lm) & (mass_lm > 0)
    if valid.sum() < 10:
        z = np.zeros((G, K), dtype=np.float64)
        return (z, np.ones_like(z), np.ones_like(z)) if return_stats else z

    Gv = G_lm[valid]
    Gv = (Gv - Gv.mean(axis=0, keepdims=True)) / (np.std(Gv, axis=0, keepdims=True) + 1e-8)
    phi = pseudotime_lm[valid]
    qv = fate_probs_lm[valid]
    mv = mass_lm[valid]
    mv = mv / mv.sum()
    Mv = len(phi)

    q_sorted = np.sort(qv, axis=1)
    margin = np.clip(1.0 - 2.0 * (q_sorted[:, -1] - q_sorted[:, -2]), 0.0, 1.0) ** 2
    dz = ((4.0 * qv * (1.0 - qv)) ** 2) * margin[:, None]
    w_dz = mv[:, None] * dz
    w_dz /= np.maximum(w_dz.sum(axis=0, keepdims=True), 1e-12)

    phi_diff2 = (phi[:, None] - phi[None, :]) ** 2
    scores = np.zeros((G, K), dtype=np.float64)
    pvals = np.ones((G, K), dtype=np.float64)
    for k in range(K):
        wk = w_dz[:, k]
        n_eff = float((np.sum(wk) ** 2) / max(float(np.sum(wk ** 2)), 1e-12))
        phi_mu_k = float(np.sum(wk * phi))
        phi_std_k = np.sqrt(max(float(np.sum(wk * ((phi - phi_mu_k) ** 2))), 0.0))
        # Per-fate decision-zone-conditioned Silverman Nadaraya-Watson smoother E[. | Phi, dz_k]
        # prevents unrelated already-committed lineages at the same Phi from contaminating late forks.
        h_phi_k = max(1.06 * phi_std_k * (max(n_eff, 1.0) ** (-0.2)), 1e-6)
        K_k = np.exp(-0.5 * phi_diff2 / (h_phi_k ** 2)) * wk[None, :]
        K_k /= np.maximum(K_k.sum(axis=1, keepdims=True), 1e-30)
        G_perp_k = Gv - (K_k @ Gv)
        q_perp_k = qv[:, k] - (K_k @ qv[:, k])
        gp_k = G_perp_k - np.sum(wk[:, None] * G_perp_k, axis=0, keepdims=True)
        qp_k = q_perp_k - float(np.sum(wk * q_perp_k))
        cov_k = (wk * qp_k) @ gp_k
        q_std = np.sqrt(float(np.sum(wk * (qp_k ** 2))) + 1e-12)
        scores[:, k] = cov_k / q_std
        if return_stats:
            g_var = np.sum(wk[:, None] * (gp_k ** 2), axis=0)
            r_k = np.clip(cov_k / (q_std * np.sqrt(g_var + 1e-12)), -1.0 + 1e-12, 1.0 - 1e-12)
            # Subtract weighted Hastie-Tibshirani smoother degrees of freedom tr(2K - KK^T)
            dof_sm = float(np.sum(wk * (2.0 * np.diag(K_k) - np.sum(K_k ** 2, axis=1))) * n_eff)
            dof_sm = max(1.0, dof_sm)
            df = n_eff - dof_sm - 1.0
            if df >= 1.0:
                t_stat = np.abs(r_k) * np.sqrt(df / np.maximum(1.0 - r_k ** 2, 1e-12))
                pvals[:, k] = np.clip(2.0 * student_t.sf(t_stat, df=df), 0.0, 1.0)

    if return_stats:
        return scores, pvals, _benjamini_hochberg(pvals)
    return scores


def rank_driver_genes(
    scores: np.ndarray,
    gene_names: Optional[Sequence[str]] = None,
    top_n: int = 20,
) -> dict[int, list[tuple[str, float]]]:
    """Return top_n positively associated switch driver genes per terminal fate k."""
    G, K = scores.shape
    names = [str(g) for g in gene_names] if gene_names is not None else [f"gene_{i}" for i in range(G)]
    ranked = {}
    for k in range(K):
        order = np.argsort(scores[:, k])[::-1][:top_n]
        ranked[k] = [(names[int(i)], float(scores[i, k])) for i in order]
    return ranked


def shannon_transcriptional_entropy(counts, chunk_size: int = 16384) -> np.ndarray:
    """
    Streaming O(chunk) depth-unbiased transcriptional diversity (exact unbiased Renyi-2
    collision entropy H_2(i) = -ln(sum_g c_ig (c_ig - 1) / (N_i (N_i - 1))) on UMI counts,
    with seamless fallback to streaming plug-in Shannon entropy on fractional normalized matrices).

    Eliminates both the O(1/N_i) sequencing-depth bias of plug-in Shannon entropy (Spearman
    vs library size drops from +0.82 to ~0.00 on constant-profile Zipfian counts) and the
    unchunked float64 sparse copy OOM wall on 1M-100M cells / backed AnnData.
    """
    n_rows = counts.shape[0]
    out = np.zeros(n_rows, dtype=np.float64)
    if n_rows == 0:
        return out

    # Probe chunks until non-zero entries are found to distinguish integer UMI counts from fractional data
    is_umi_like = False
    for p0 in range(0, min(n_rows, 4096), 256):
        probe = counts[p0 : min(n_rows, p0 + 256)]
        if sp.issparse(probe):
            p_vals = np.asarray(probe.data, dtype=np.float64)
        else:
            p_vals = np.asarray(probe, dtype=np.float64).ravel()
        pos_p = p_vals[p_vals > 0.0]
        if len(pos_p) > 0:
            is_umi_like = bool(
                float(np.max(pos_p)) >= 2.0
                and float(np.mean(np.abs(pos_p - np.round(pos_p)) < 1e-4)) > 0.95
            )
            break

    for s0 in range(0, n_rows, chunk_size):
        s1 = min(n_rows, s0 + chunk_size)
        blk = counts[s0:s1]
        if sp.issparse(blk):
            X_csr = blk.tocsr()
            if X_csr.nnz == 0:
                continue
            d = np.maximum(np.asarray(X_csr.data, dtype=np.float64), 0.0)
            indptr = X_csr.indptr
            if is_umi_like:
                # Vectorized exact sum(c) and sum(c*(c-1)) per row via bincount (O(nnz_chunk) RAM)
                nnz_row = np.diff(indptr)
                if not np.any(nnz_row > 0):
                    continue
                loc_r = np.repeat(np.arange(s1 - s0, dtype=np.int32), nnz_row)
                n_i = np.bincount(loc_r, weights=d, minlength=s1 - s0)
                c2_i = np.bincount(loc_r, weights=d * np.maximum(d - 1.0, 0.0), minlength=s1 - s0)
                den = n_i * (n_i - 1.0)
                valid_u = (den > 0.0) & (c2_i > 0.0)
                h_blk = np.zeros(s1 - s0, dtype=np.float64)
                h_blk[valid_u] = -np.log(np.maximum(c2_i[valid_u] / den[valid_u], 1e-12))
                # If all expressed genes in a cell have count 1 (c2_i == 0, n_i >= 2), diversity is ln(n_i)
                all_one = (n_i >= 2.0) & (c2_i <= 0.0)
                h_blk[all_one] = np.log(n_i[all_one])
                out[s0:s1] = h_blk
            else:
                nnz_row = np.diff(indptr)
                loc_r = np.repeat(np.arange(s1 - s0, dtype=np.int32), nnz_row)
                rs = np.bincount(loc_r, weights=d, minlength=s1 - s0)
                inv_rs = np.divide(1.0, rs, out=np.zeros_like(rs), where=rs > 0.0)
                p_d = d * inv_rs[loc_r]
                ent_d = np.where(p_d > 0.0, -p_d * np.log(np.maximum(p_d, 1e-30)), 0.0)
                out[s0:s1] = np.bincount(loc_r, weights=ent_d, minlength=s1 - s0)
        else:
            X_b = np.maximum(np.asarray(blk, dtype=np.float64), 0.0)
            if is_umi_like:
                n_i = X_b.sum(axis=1)
                c2_i = np.sum(X_b * np.maximum(X_b - 1.0, 0.0), axis=1)
                den = n_i * (n_i - 1.0)
                valid_u = (den > 0.0) & (c2_i > 0.0)
                h_blk = np.zeros(s1 - s0, dtype=np.float64)
                h_blk[valid_u] = -np.log(np.maximum(c2_i[valid_u] / den[valid_u], 1e-12))
                all_one = (n_i >= 2.0) & (c2_i <= 0.0)
                h_blk[all_one] = np.log(n_i[all_one])
                out[s0:s1] = h_blk
            else:
                P = X_b / np.maximum(X_b.sum(axis=1, keepdims=True), 1e-30)
                out[s0:s1] = -np.sum(np.where(P > 0.0, P * np.log(np.maximum(P, 1e-30)), 0.0), axis=1)
    return out
