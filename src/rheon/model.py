"""
Main Rheon estimator: unified splicing-free trajectory, cycle, and cell-fate inference
with zero tuning knobs and exact zero-drift streaming transform() for Rheon.
"""
from __future__ import annotations
from typing import Optional, Union
import warnings
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import lsmr

from .geometry import (
    _DENSE_EIGH_MAX,
    build_mesoscopic_substrate,
    test_component_static_null,
    nystrom_lift_streaming,
    resolve_device,
    _project_linear_streaming,
    _read_rows_dense,
    _canonical_norm_subsample,
    _canonical_cell_order,
)
from .topology import weighted_rips_h1
from .transport import (
    _spanning_face_basis,
    sparse_local_graph,
    solve_unbalanced_wfr_timecourse,
    find_timecourse_roots_and_sinks,
    calibrate_velocity_prior,
    solve_hodge_potential,
)
from .tpt import (
    discover_tips_and_origin,
    rayleigh_diffusion_origin,
    partition_tips_by_prior,
    solve_tpt_and_pseudotime,
    compute_varadhan_distance,
    compute_cyclic_velocity,
)
from .drivers import (
    _DeclaredTotalCounts,
    _ResolvedCounts,
    _ensure_row_sliceable_sparse,
    resolve_counts_matrix,
    shannon_transcriptional_entropy,
    score_switch_genes,
    rank_driver_genes,
)


def _stationary_dist(P: np.ndarray, pi_init: np.ndarray, tol: float = 1e-9, max_iter: int = 5000) -> tuple[np.ndarray, bool]:
    pi = pi_init.copy()
    for _ in range(max_iter):
        pi_new = pi @ P
        pi_new /= (pi_new.sum() + 1e-30)
        if float(np.max(np.abs(pi_new - pi))) < tol:
            return pi_new, True
        pi = pi_new
    return pi, False


def _is_lazy_matrix(X) -> bool:
    """True for scipy.sparse, backed h5py/zarr datasets, and backed AnnData sparse datasets (CSRDataset/CSCDataset)."""
    return sp.issparse(X) or hasattr(X, "chunks") or hasattr(X, "to_memory")


def _validate_matrix_streaming(
    X,
    name: str = "X",
    expected_cols: Optional[int] = None,
    min_rows: int = 1,
    min_cols: int = 1,
) -> tuple[int, int]:
    """Chunked shape, real-valued, and finiteness validation supporting dense, scipy.sparse, and backed h5py/AnnData matrices."""
    if not _is_lazy_matrix(X) and (not hasattr(X, "shape") or not hasattr(X, "ndim")):
        X = np.asarray(X)
    if len(getattr(X, "shape", ())) != 2 or X.shape[0] < min_rows or X.shape[1] < min_cols:
        if expected_cols is not None:
            raise ValueError(f"Expected {name} of shape (N, {expected_cols}), got {getattr(X, 'shape', None)}.")
        raise ValueError(f"Expected 2D array {name} with at least {min_rows} cells and {min_cols} feature(s), got shape {getattr(X, 'shape', None)}.")
    N, D = int(X.shape[0]), int(X.shape[1])
    if expected_cols is not None and D != expected_cols:
        raise ValueError(f"Expected {name} of shape (N_new, {expected_cols}), got {X.shape}.")
    dtype = getattr(X, "dtype", None)
    if dtype is not None and np.issubdtype(dtype, np.complexfloating):
        raise ValueError(f"Input {name} must be real-valued, not complex.")
    chunk = 65536
    for s0 in range(0, N, chunk):
        s1 = min(N, s0 + chunk)
        blk = X[s0:s1]
        if sp.issparse(blk):
            if np.iscomplexobj(blk.data):
                raise ValueError(f"Input {name} must be real-valued, not complex.")
            if not np.all(np.isfinite(blk.data)):
                raise ValueError(f"Input {name} must contain only finite values (no NaN or Inf).")
        else:
            arr = np.asarray(blk)
            if np.iscomplexobj(arr):
                raise ValueError(f"Input {name} must be real-valued, not complex.")
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"Input {name} must contain only finite values (no NaN or Inf).")
    return N, D


def _streaming_time_flux_r2(X_den: np.ndarray, cell_c: np.ndarray, t_vals: np.ndarray) -> float:
    """
    Exact chunked normal-equations R^2 for Schwarz BIC time-flux test in O(r^2) memory
    (eliminating full-N_c float64 dense copies and full-N_c SVD on 10M-100M cell components).
    """
    n_ft = len(cell_c)
    r = X_den.shape[1]
    t_mean = float(np.mean(t_vals))
    x_mean = np.zeros(r, dtype=np.float64)
    chunk = 65536
    for s0 in range(0, n_ft, chunk):
        s1 = min(n_ft, s0 + chunk)
        x_mean += np.asarray(X_den[cell_c[s0:s1]], dtype=np.float64).sum(axis=0)
    x_mean /= float(n_ft)

    XtX = np.zeros((r, r), dtype=np.float64)
    Xtt = np.zeros(r, dtype=np.float64)
    ss_tot = 0.0
    for s0 in range(0, n_ft, chunk):
        s1 = min(n_ft, s0 + chunk)
        xb = np.asarray(X_den[cell_c[s0:s1]], dtype=np.float64) - x_mean[None, :]
        tb = t_vals[s0:s1] - t_mean
        XtX += xb.T @ xb
        Xtt += xb.T @ tb
        ss_tot += float(np.dot(tb, tb))
    ss_tot += 1e-30
    coef, _, _, _ = np.linalg.lstsq(XtX, Xtt, rcond=None)
    ss_reg = float(np.dot(coef, Xtt))
    return max(0.0, min(1.0 - 1e-12, ss_reg / ss_tot))


def _hodge_decompose_cycle(
    J_net: np.ndarray,
    coc: dict,
) -> tuple[float, float, float]:
    """
    W_e-weighted Hodge decomposition of an antisymmetric edge 1-form restricted to the cycle core:
    returns (e_harm, e_grad, circ), where circ = <J, eta_harm>_{W_e} gives signed circulation
    aligned with increasing circular coordinate theta, e_harm = circ^2 / ||eta_harm||^2_{W_e},
    and e_grad = ||P_grad(J)||^2_{W_e}. Restricting to coc['core_mask'] keeps gradient flow on
    long exiting branches from masking harmonic circulation on the cycle itself.
    """
    eu = coc["edges_u"]
    ev = coc["edges_v"]
    sub_i = coc["sub_idx"]
    eta = coc["eta_e"]
    w_e = coc.get("w_e")
    sw = np.sqrt(np.maximum(np.asarray(w_e, dtype=np.float64), 1e-30)) if w_e is not None else np.ones(len(eu), dtype=np.float64)
    core_mask = coc.get("core_mask")
    keep = (np.asarray(core_mask, dtype=bool)[sub_i][eu] & np.asarray(core_mask, dtype=bool)[sub_i][ev]) if core_mask is not None else None
    if keep is not None and int(np.sum(keep)) >= 3:
        eu, ev, eta, sw = eu[keep], ev[keep], eta[keep], sw[keep]
    n_e = len(eu)
    if n_e == 0:
        return 0.0, 1.0, 0.0
    j_w = sw * np.asarray(J_net[sub_i[eu], sub_i[ev]], dtype=np.float64)
    j_scale = float(np.max(np.abs(j_w)))
    if j_scale <= 0.0 or not np.isfinite(j_scale):
        return 0.0, 0.0, 0.0
    eta_w = sw * eta
    circ = float(np.dot(j_w, eta_w))
    e_harm = (circ * circ) / (float(np.dot(eta_w, eta_w)) + 1e-30)
    Ms = len(sub_i)
    rows = np.concatenate([np.arange(n_e), np.arange(n_e)])
    cols = np.concatenate([eu, ev])
    vals = np.concatenate([-sw, sw])
    B_w = sp.csr_matrix((vals, (rows, cols)), shape=(n_e, Ms))
    phi_j = lsmr(B_w, j_w / j_scale, atol=1e-10, btol=1e-10)[0] * j_scale
    j_grad_w = sw * (phi_j[ev] - phi_j[eu])
    e_grad = float(np.dot(j_grad_w, j_grad_w))
    return e_harm, e_grad, circ


def _resolve_explicit_root_lms(
    root: Optional[Union[int, np.ndarray]],
    cell_c: np.ndarray,
    lm_c: np.ndarray,
    argmax_lm: np.ndarray,
    Zc: np.ndarray,
) -> tuple[bool, Optional[list[int]]]:
    """
    Determine whether ``root`` intersects component ``cell_c`` and return its canonically
    ordered component-local landmark list (full unique set for boolean masks, single-element
    list for integer roots), invariant to row permutation and orthogonal rotation.
    """
    if root is None:
        return False, None
    if isinstance(root, (int, np.integer)):
        r_idx = int(root)
        if not bool(np.any(cell_c == r_idx)):
            return False, None
        g_lm = int(argmax_lm[r_idx])
        pos = np.where(lm_c == g_lm)[0]
        return True, ([int(pos[0])] if len(pos) > 0 else None)
    rm_c = np.asarray(root, dtype=bool)[cell_c]
    if not bool(np.any(rm_c)):
        return False, None
    r_lms = np.unique(argmax_lm[cell_c[rm_c]])
    in_c = np.where(np.isin(lm_c, r_lms))[0]
    if len(in_c) == 0:
        return True, None
    if len(in_c) == 1:
        return True, [int(in_c[0])]
    ord_r = _canonical_cell_order(Zc[in_c]) if Zc.shape[1] > 0 else np.arange(len(in_c))
    return True, [int(in_c[i]) for i in ord_r]


class Rheon:
    """
    Self-calibrating, splicing-free manifold flow, persistent-cohomology cycle,
    and non-equilibrium cell-fate inference estimator.

    Parameters
    ----------
    device : {"auto", "cpu", "cuda"}, default="auto"
        Compute backend for streaming O(N * M) pivoted-Cholesky landmark selection and Nystrom operations.
    random_state : int, default=0
        Deterministic seed for matched Gaussian null draws in H^1 persistence testing and large-N subsampling.
    """

    def __init__(self, device: str = "auto", random_state: int = 0):
        self.device = device
        self.random_state = int(random_state)
        self.is_fitted_ = False

    def fit(
        self,
        X,
        time_labels: Optional[np.ndarray] = None,
        root: Optional[Union[int, np.ndarray]] = None,
        potency_prior: Optional[np.ndarray] = None,
        velocity_prior: Optional[np.ndarray] = None,
        counts=None,
    ) -> "Rheon":
        """Fit Rheon on an (N, D) biological manifold embedding (dense, scipy.sparse, or backed h5py)."""
        if not _is_lazy_matrix(X):
            X = np.asarray(X)
        else:
            X = _ensure_row_sliceable_sparse(X)
        N, D = _validate_matrix_streaming(X, name="X", min_rows=4, min_cols=0)

        if root is not None:
            if isinstance(root, (bool, np.bool_)):
                raise ValueError("root must be an integer cell index or boolean mask of length N, not a scalar bool.")
            if isinstance(root, (int, np.integer)):
                if int(root) < 0 or int(root) >= N:
                    raise ValueError(f"root index {int(root)} out of bounds for N={N} cells.")
            else:
                rm_raw = np.asarray(root)
                if rm_raw.dtype != np.bool_:
                    raise ValueError("Array root must be a boolean mask (dtype=bool) of shape (N,), or pass a scalar integer cell index.")
                if rm_raw.shape != (N,) or not np.any(rm_raw):
                    raise ValueError(f"root boolean mask must have shape ({N},) with at least one True entry.")
        if time_labels is not None:
            tl = np.asarray(time_labels, dtype=np.float64)
            if tl.shape != (N,) or np.any(np.isinf(tl)) or not np.any(np.isfinite(tl)):
                raise ValueError(f"time_labels must have shape ({N},) with finite values (no Inf).")
        if potency_prior is not None:
            pp = np.asarray(potency_prior, dtype=np.float64)
            if pp.shape != (N,) or not np.all(np.isfinite(pp)):
                raise ValueError(f"potency_prior must have shape ({N},) with finite values.")
        if velocity_prior is not None:
            if not _is_lazy_matrix(velocity_prior):
                velocity_prior = np.asarray(velocity_prior, dtype=np.float64)
            else:
                velocity_prior = _ensure_row_sliceable_sparse(velocity_prior)
            _validate_matrix_streaming(velocity_prior, name="velocity_prior", expected_cols=D, min_rows=N, min_cols=0)
            if velocity_prior.shape[0] != N:
                raise ValueError(f"velocity_prior must have shape ({N}, {D}) with finite values.")
        if counts is not None and not isinstance(counts, _ResolvedCounts):
            if not _is_lazy_matrix(counts):
                counts = np.asarray(counts)
            if len(getattr(counts, "shape", ())) != 2 or counts.shape[0] != N:
                raise ValueError(f"counts must be a 2D matrix with N={N} rows.")
            if isinstance(counts, _DeclaredTotalCounts):
                mat_rs = _ensure_row_sliceable_sparse(counts.matrix)
                if mat_rs is not counts.matrix:
                    counts = _DeclaredTotalCounts(mat_rs, counts.total_counts, key=counts.key)
            else:
                counts = _ensure_row_sliceable_sparse(counts)

        if D == 0:
            rd_note = " root_distance_ is set to NaN." if root is not None else ""
            warnings.warn(
                f"Rheon.fit received an empty zero-column latent matrix X with shape ({N}, 0); "
                f"returning a cleanly abstained fit with no inferred trajectory.{rd_note}",
                UserWarning,
                stacklevel=2,
            )
            dev = resolve_device(self.device)
            self.device_ = dev
            self.sub_ = {
                "gd": {
                    "X_den": np.zeros((N, 0), dtype=np.float64),
                    "mean": np.zeros((1, 0), dtype=np.float64),
                    "rms_scale": 0.0,
                    "V_r": np.zeros((0, 0), dtype=np.float64),
                    "shrink": np.zeros(0, dtype=np.float64),
                    "s": np.zeros(0, dtype=np.float64),
                    "r_gd": 0, "r_mp": 0, "r_subspace": 0,
                    "sigma_mp2": 0.0, "sigma_entry2": 0.0, "tau_gd": 0.0,
                    "rank_branch": "empty_latent",
                },
                "X_den": np.zeros((N, 0), dtype=np.float64),
                "vel_den": None,
                "N": N, "D": 0, "M": 0, "device": dev,
                "lm_idx": np.zeros(0, dtype=int),
                "Z": np.zeros((0, 0), dtype=np.float64),
                "D2": np.zeros((0, 0), dtype=np.float64),
                "eps_a": np.zeros(0, dtype=np.float64),
                "d_loc_a": np.zeros(0, dtype=np.float64),
                "mass": np.zeros(0, dtype=np.float64),
                "z_cell": np.zeros(N, dtype=np.float64),
                "z_sorted": np.zeros(0, dtype=np.float64),
                "argmax_lm": np.zeros(N, dtype=np.int32),
                "comp_lm": np.zeros(0, dtype=int),
                "comp_cell": np.zeros(N, dtype=int),
                "n_components": 1,
                "components": [],
            }
            self.phi_lm_ = np.zeros(0, dtype=np.float64)
            self.root_dist_lm_ = None if root is None else np.zeros(0, dtype=np.float64)
            self.theta_lm_ = np.zeros(0, dtype=np.float64)
            self.entropy_lm_ = np.zeros(0, dtype=np.float64)
            self.vel_lm_den_ = np.zeros((0, 0), dtype=np.float64)
            self.vel_lm_orig_ = np.zeros((0, 0), dtype=np.float64)
            self.growth_lm_ = np.zeros(0, dtype=np.float64)
            self.static_lm_ = np.zeros(0, dtype=bool)
            self.comp_lm_ = np.zeros(0, dtype=np.int64)
            self.branch_lm_ = np.zeros(0, dtype=int)
            self.P_dir_lm_ = np.zeros((0, 0), dtype=np.float64)
            self.fate_lm_ = np.zeros((0, 0), dtype=np.float64)
            self.rank_branch_ = "empty_latent"
            self.components_ = [{
                "cid": 0, "regime": "static", "is_static": True,
                "static_exit": "empty_latent",
                "n_cycles": 0, "n_roots": 0, "n_terminals": 0,
            }]
            self.roots_lm_ = []
            self.terminals_lm_ = []
            self.vel_prior_weight_ = 0.0
            self.n_cycles_ = 0
            self.converged_ = {"sinkhorn": True, "stationary": True}
            self.pseudotime_ = np.full(N, np.nan, dtype=np.float64)
            self.root_distance_ = None if root is None else np.full(N, np.nan, dtype=np.float64)
            self.cyclic_phase_ = np.full(N, np.nan, dtype=np.float64)
            self.fate_probs_ = np.zeros((N, 0), dtype=np.float64)
            self.fate_entropy_ = np.zeros(N, dtype=np.float64)
            self.growth_rate_ = np.zeros(N, dtype=np.float64)
            self.velocity_ = np.zeros((N, 0), dtype=np.float64)
            self.is_static_ = np.ones(N, dtype=bool)
            self.branch_labels_ = np.zeros(N, dtype=int)
            self.abstained_ = True
            self.orientation_identifiable_ = False
            self.roots_ = np.array([], dtype=int)
            self.terminals_ = np.array([], dtype=int)
            self.n_roots_ = 0
            self.n_terminals_ = 0
            self.n_fates_ = 0
            self.branchpoints_ = np.array([], dtype=int)
            self.branch_graph_ = {"n_roots": 0, "n_terminals": 0, "n_cycles": 0}
            self.count_mode_ = "none" if counts is None else resolve_counts_matrix(counts, warn=False).mode
            self.is_fitted_ = True
            return self

        resolved_counts = resolve_counts_matrix(counts, warn=True)
        if resolved_counts.mode == "empty":
            warnings.warn(
                "counts contains no positive entries, so molecule depth is unavailable; "
                "Poisson compositional depth-null abstention and depth-unbiased UMI potency calibration are skipped.",
                UserWarning,
                stacklevel=2,
            )
        self.count_mode_ = resolved_counts.mode
        shannon_pot = None
        if potency_prior is None and resolved_counts.is_usable and time_labels is None and root is None:
            shannon_pot = shannon_transcriptional_entropy(resolved_counts)

        sub = build_mesoscopic_substrate(
            X,
            time_labels=time_labels,
            potency_prior=potency_prior if potency_prior is not None else shannon_pot,
            velocity_prior=velocity_prior,
            seed=self.random_state,
            device=self.device,
        )
        self.sub_ = sub
        self.device_ = sub["device"]
        M = sub["M"]
        Z = sub["Z"]
        gd = sub["gd"]
        self.rank_branch_ = str(gd.get("rank_branch", "pass1"))
        d_emb = Z.shape[1]

        self.phi_lm_ = np.full(M, np.nan, dtype=np.float64)
        self.root_dist_lm_ = None if root is None else np.full(M, np.nan, dtype=np.float64)
        self.theta_lm_ = np.full(M, np.nan, dtype=np.float64)
        self.entropy_lm_ = np.zeros(M, dtype=np.float64)
        self.vel_lm_den_ = np.zeros((M, d_emb), dtype=np.float64)
        self.growth_lm_ = np.zeros(M, dtype=np.float64)
        self.static_lm_ = np.zeros(M, dtype=bool)
        self.branch_lm_ = np.zeros(M, dtype=int)
        self.P_dir_lm_ = np.eye(M, dtype=np.float64)

        self.components_ = []
        self.roots_lm_ = []
        self.terminals_lm_ = []
        self.vel_prior_weight_ = 0.0
        self.n_cycles_ = 0
        self.converged_ = {"sinkhorn": True, "stationary": True}

        has_time = (sub["rhos"] is not None) and (len(sub["uniq_t"]) >= 2)
        explicit_pot_lm = sub["potency_lm"] if potency_prior is not None else None
        shannon_pot_lm = sub["potency_lm"] if (potency_prior is None and shannon_pot is not None) else None

        # Unified multi-timepoint unbalanced transport on MST-augmented geodesic graph
        wfr = None
        d_glob_wfr = float(np.median(sub["d_loc_a"])) if len(sub["d_loc_a"]) > 0 else 1.0
        if has_time:
            D_ZZ = np.sqrt(np.maximum(sub["D2"], 0.0))
            eps_g = np.sqrt(np.outer(sub["eps_a"], sub["eps_a"]))
            K_all = np.exp(-sub["D2"] / (4.0 * eps_g))
            wfr = solve_unbalanced_wfr_timecourse(
                sub["rhos"], sub["uniq_t"], D_ZZ, K_all, sub["mass"], sub["eps_a"],
                d_glob_wfr,
            )
            self.growth_lm_ = wfr["growth_lm"]
            self.converged_["sinkhorn"] = bool(wfr.get("converged", True))

        # Unite disconnected components linked by active WFR transport across time slices
        comp_list = [dict(c) for c in sub["components"]]
        if has_time and wfr is not None and len(comp_list) > 1:
            from scipy.sparse.csgraph import connected_components as _cc
            n_cl = len(comp_list)
            Pi_sym = wfr["Pi_total"] + wfr["Pi_total"].T
            adj_cc = np.zeros((n_cl, n_cl), dtype=int)
            for i_c in range(n_cl):
                li = comp_list[i_c]["lm_idx"]
                mi = float(sub["mass"][li].sum()) + 1e-12
                for j_c in range(i_c + 1, n_cl):
                    lj = comp_list[j_c]["lm_idx"]
                    mj = float(sub["mass"][lj].sum()) + 1e-12
                    cross_flow = float(Pi_sym[np.ix_(li, lj)].sum())
                    dt_comp = abs(float(np.mean(wfr["t_mean_lm"][li])) - float(np.mean(wfr["t_mean_lm"][lj])))
                    if dt_comp > 1e-6 and cross_flow >= 0.10 * min(mi, mj):
                        adj_cc[i_c, j_c] = adj_cc[j_c, i_c] = 1
            n_u, u_lbl = _cc(sp.csr_matrix(adj_cc), directed=False)
            if n_u < n_cl:
                D_ZZ_all = np.sqrt(np.maximum(sub["D2"], 0.0))
                eps_g_all = np.sqrt(np.outer(sub["eps_a"], sub["eps_a"]))
                K_all_m = np.exp(-sub["D2"] / (4.0 * eps_g_all))
                merged = []
                for uid in range(n_u):
                    members = [comp_list[k] for k in range(n_cl) if u_lbl[k] == uid]
                    if len(members) == 1:
                        merged.append(members[0])
                        continue
                    lm_u = np.sort(np.concatenate([m_c["lm_idx"] for m_c in members]))
                    cell_u = np.sort(np.concatenate([m_c["cell_idx"] for m_c in members]))
                    mu_c = sub["mass"][lm_u]
                    mu_c = mu_c / (mu_c.sum() + 1e-30)
                    Ku = K_all_m[np.ix_(lm_u, lm_u)]
                    D_u = D_ZZ_all[np.ix_(lm_u, lm_u)]
                    eps_bar_u = float(np.average(sub["eps_a"][lm_u], weights=mu_c))
                    _, mst_u, _ = _spanning_face_basis(D_u)
                    eps_br_u = max(eps_bar_u, (mst_u ** 2) / (4.0 * np.log(max(len(lm_u), 2))))
                    K_bu = np.exp(-(D_u ** 2) / (4.0 * max(eps_br_u, 1e-12)))
                    q_bu = np.maximum(K_bu @ mu_c, 1e-30)
                    K1_u = K_bu / np.outer(q_bu, q_bu)
                    P_sym_u = K1_u * mu_c[None, :]
                    P_sym_u /= np.maximum(P_sym_u.sum(axis=1, keepdims=True), 1e-30)
                    pi_sym_u = mu_c * (K1_u * mu_c[None, :]).sum(axis=1)
                    pi_sym_u /= (pi_sym_u.sum() + 1e-30)
                    sp_u = np.sqrt(pi_sym_u)
                    S_u = 0.5 * ((sp_u[:, None] * P_sym_u) / (sp_u[None, :] + 1e-30) + ((sp_u[:, None] * P_sym_u) / (sp_u[None, :] + 1e-30)).T)
                    from scipy.linalg import eigh as _eigh
                    from scipy.sparse.linalg import eigsh as _eigsh
                    Mc_u = len(lm_u)
                    k_u = min(Mc_u - 2, max(32, int(np.ceil(2.5 * np.sqrt(Mc_u)))))
                    if Mc_u > _DENSE_EIGH_MAX and k_u < Mc_u // 2:
                        try:
                            ev_u, vec_u = _eigsh(sp.csr_matrix(S_u), k=k_u, which="LA", v0=np.ones(Mc_u) / np.sqrt(float(Mc_u)), maxiter=2000)
                        except Exception:
                            ev_u, vec_u = _eigh(S_u)
                    else:
                        ev_u, vec_u = _eigh(S_u)
                    ord_u = np.argsort(ev_u)[::-1]
                    ev_u = np.clip(ev_u[ord_u], -1.0, 1.0)
                    psi_u = vec_u[:, ord_u] / (sp_u[:, None] + 1e-30)
                    mu_u = np.maximum(1.0 - ev_u, 0.0) / max(eps_br_u, 1e-12)
                    mu1_u = max(float(mu_u[1]) if Mc_u >= 2 and mu_u[1] > 1e-12 else 1.0, 1e-6)
                    merged.append({
                        "cid": int(members[0]["cid"]), "lm_idx": lm_u, "cell_idx": cell_u,
                        "M_c": Mc_u, "N_c": len(cell_u), "Z_c": Z[lm_u],
                        "D2_c": sub["D2"][np.ix_(lm_u, lm_u)], "eps_c": sub["eps_a"][lm_u],
                        "eps_bar": eps_bar_u,
                        "mass_c": mu_c, "d_c": float(np.median([m_c["d_c"] for m_c in members])),
                        "K_c": Ku, "adj_local_c": None,
                        "op_one": {"P": P_sym_u, "pi": pi_sym_u, "evals": ev_u, "psi": psi_u, "mu": mu_u},
                        "mu1": mu1_u,
                    })
                comp_list = merged

        # Canonicalize final post-WFR component ordering and IDs (invariant to row permutation & rotation)
        comp_list.sort(
            key=lambda c: (
                -int(c["N_c"]),
                -int(c["M_c"]),
                int(np.min(c["lm_idx"])) if len(c["lm_idx"]) > 0 else M,
            )
        )

        # Build final post-WFR component labels for all M landmarks and mark unvisited zero-cell landmarks static
        comp_lm_final = np.full(M, -1, dtype=np.int64)
        for new_cid, comp in enumerate(comp_list):
            comp["cid"] = new_cid
            comp_lm_final[comp["lm_idx"]] = new_cid
        unvisited_lm = comp_lm_final < 0
        if np.any(unvisited_lm):
            self.static_lm_[unvisited_lm] = True
            orig_comp = np.asarray(sub["comp_lm"], dtype=np.int64)
            _, inv_unv = np.unique(orig_comp[unvisited_lm], return_inverse=True)
            comp_lm_final[unvisited_lm] = len(comp_list) + inv_unv
        self.comp_lm_ = comp_lm_final
        sub["comp_lm"] = self.comp_lm_
        sub["comp_cell"] = self.comp_lm_[sub["argmax_lm"]]

        n_comps_tot = max(1, len(comp_list))
        n_comps_h1 = max(
            1,
            sum(
                1 for c in comp_list
                if c["op_one"] is not None
                and c["M_c"] >= 12
                and c["D2_c"].size > 0
                and float(np.max(c["D2_c"])) > 0.0
            ),
        )
        rooted_comp_abstained = False
        fate_blocks = []
        fate_offset = 0
        for comp in comp_list:
            lm_c = comp["lm_idx"]
            cell_c = comp["cell_idx"]
            Mc = comp["M_c"]
            Zc = comp["Z_c"]
            Dc = np.sqrt(np.maximum(comp["D2_c"], 0.0))
            is_zero_diam = (Dc.size == 0) or (float(np.max(Dc)) <= 0.0)

            has_explicit_root_c, explicit_root_lms = _resolve_explicit_root_lms(
                root, cell_c, lm_c, sub["argmax_lm"], Zc,
            )
            edge_mask_c = None
            edge_len_c = None
            D_geo_c = None
            precomp_varadhan_c: Optional[np.ndarray] = None
            if explicit_root_lms is not None and self.root_dist_lm_ is not None:
                if is_zero_diam or Mc <= 1 or comp["op_one"] is None:
                    self.root_dist_lm_[lm_c] = 0.0
                else:
                    edge_mask_c, edge_len_c, D_geo_c = sparse_local_graph(
                        Dc, comp["K_c"], adj_local=comp.get("adj_local_c"),
                    )
                    d_lm_r = compute_varadhan_distance(
                        comp["op_one"], D_geo_c, edge_mask_c, edge_len_c,
                        explicit_root_lms, Zc, pi=comp["op_one"]["pi"],
                    )
                    precomp_varadhan_c = d_lm_r
                    d_min_r = float(np.min(d_lm_r))
                    d_span_r = float(np.max(d_lm_r) - d_min_r)
                    self.root_dist_lm_[lm_c] = (
                        (d_lm_r - d_min_r) / d_span_r if d_span_r > 1e-12 else np.zeros(Mc, dtype=np.float64)
                    )

            if is_zero_diam or comp["op_one"] is None:
                if has_explicit_root_c:
                    rooted_comp_abstained = True
                self.static_lm_[lm_c] = True
                self.components_.append({
                    "cid": comp["cid"], "regime": "static", "is_static": True,
                    "static_exit": "zero_diameter",
                    "static_reason": "zero_diameter",
                    "n_cycles": 0, "n_roots": 0, "n_terminals": 0,
                    "orientation_identifiable": False,
                })
                continue

            if len(cell_c) > 16384:
                _sub_h1 = _canonical_norm_subsample(sub["X_den"], cell_c, max_rows=16384)
                _X_h1 = np.asarray(sub["X_den"][_sub_h1], dtype=np.float64)
            else:
                _X_h1 = np.asarray(sub["X_den"][cell_c], dtype=np.float64)
            _sig_mp = float(np.sqrt(max(gd.get("sigma_mp2", 0.0), 0.0)))
            _shrink = gd.get("shrink")
            _sig_proj = _sig_mp * (float(np.median(_shrink)) if _shrink is not None and len(_shrink) > 0 else 1.0)
            if edge_mask_c is None:
                edge_mask_c, edge_len_c, D_geo_c = sparse_local_graph(
                    Dc, comp["K_c"], adj_local=comp.get("adj_local_c"),
                )
            _d_loc_all = sub.get("d_loc_a")
            if _d_loc_all is not None and len(lm_c) > 0 and int(np.max(lm_c)) < len(_d_loc_all):
                _d_loc_c = np.asarray(_d_loc_all[lm_c], dtype=np.float64)
            else:
                _d_loc_c = np.full(Mc, float(comp["d_c"]), dtype=np.float64)
            _r_local_c = np.sqrt(np.maximum(2.0 * (_d_loc_c + np.sqrt(2.0 * _d_loc_c)) * comp["eps_c"], 0.0))
            # Exact Bonferroni FWER <= 0.01 across all K components (with exact early exit in weighted_rips_h1)
            n_b_bonf = 100 * n_comps_h1 - 1
            h1 = weighted_rips_h1(
                Zc, Dc, comp["eps_c"], comp["d_c"],
                seed=self.random_state + comp["cid"], n_null_draws=n_b_bonf,
                X_c=_X_h1, sigma_noise=_sig_proj,
                motion_edge_mask=edge_mask_c, r_local=_r_local_c,
            )

            comp_has_flux = False
            time_has_flux = False
            omega_c = None
            t_mean_c = None
            if has_time and wfr is not None and time_labels is not None:
                t_mean_c = wfr["t_mean_lm"][lm_c]
                # Exact O(r^2) streaming Schwarz BIC F-test (zero full-N_c dense copy / SVD!)
                tl_c = np.asarray(time_labels, dtype=np.float64)[cell_c]
                fin_t = np.isfinite(tl_c)
                if int(fin_t.sum()) >= 6 and float(np.var(tl_c[fin_t])) > 1e-12:
                    r2_t = _streaming_time_flux_r2(sub["X_den"], cell_c[fin_t], tl_c[fin_t])
                    n_ft = float(fin_t.sum())
                    r_dim = float(sub["X_den"].shape[1])
                    if -n_ft * float(np.log(1.0 - r2_t)) > r_dim * float(np.log(n_ft)):
                        comp_has_flux = True
                        time_has_flux = True
                        omega_c = wfr["omega"][np.ix_(lm_c, lm_c)]

            w_vel_c = None
            w_cal_c = 0.0
            if velocity_prior is not None and sub["velocity_lm"] is not None:
                pi_sym_c = (wfr["Pi_total"] + wfr["Pi_total"].T)[np.ix_(lm_c, lm_c)] if (omega_c is not None and wfr is not None) else None
                vr_lm_all = sub.get("vel_raw_lm")
                vp_lm_all = sub.get("vel_par_lm")
                vg_all = sub.get("vel_raw_gram")
                w_vel_c, w_cal_c = calibrate_velocity_prior(
                    Zc, sub["velocity_lm"][lm_c], sub["vel_den"][cell_c],
                    sub["argmax_lm"][cell_c], lm_c, comp["K_c"], comp["eps_c"],
                    omega_time=omega_c, edge_weight=pi_sym_c,
                    op_one=comp["op_one"], eps_bar=comp["eps_bar"],
                    h1_cocycles=h1.get("cocycles"),
                    vel_raw_lm=(vr_lm_all[lm_c] if vr_lm_all is not None else None),
                    vel_par_lm=(vp_lm_all[lm_c] if vp_lm_all is not None else None),
                    vel_raw_gram=(vg_all[np.ix_(lm_c, lm_c)] if vg_all is not None else None),
                    v_subspace=gd["V_r"],
                    n_comps=n_comps_tot,
                )
                if w_cal_c > 0.0 and Mc >= 3:
                    self.vel_prior_weight_ = max(self.vel_prior_weight_, w_cal_c)
                    comp_has_flux = True
                    omega_c = w_vel_c if omega_c is None else (omega_c + w_vel_c)

            if len(cell_c) > 16384:
                if len(cell_c) == N and gd.get("sub_idx") is not None:
                    _sub_st = gd["sub_idx"]
                else:
                    _sub_st = _canonical_norm_subsample(sub["X_den"], cell_c, max_rows=16384)
                _X_st = _read_rows_dense(X, _sub_st, dtype=np.float64)
            else:
                _sub_st = cell_c
                _X_st = _read_rows_dense(X, cell_c, dtype=np.float64)

            st = test_component_static_null(
                _X_st, comp,
                has_significant_h1=(h1["n_cycles"] > 0),
                has_significant_flux=comp_has_flux,
                seed=self.random_state + comp["cid"],
                counts=(resolved_counts if (resolved_counts.is_usable or (resolved_counts.mode == 'binary_01' and resolved_counts.binary_counts is not None)) else None),
                counts_idx=_sub_st,
            )
            if st["is_static"]:
                if has_explicit_root_c:
                    rooted_comp_abstained = True
                self.static_lm_[lm_c] = True
                self.components_.append({
                    "cid": comp["cid"], "regime": "static", "is_static": True,
                    "static_exit": st["static_exit"],
                    "n_cycles": 0, "n_roots": 0, "n_terminals": 0,
                    "delta_bic": st["delta_bic"],
                })
                continue

            if edge_mask_c is None:
                edge_mask_c, edge_len_c, D_geo_c = sparse_local_graph(
                    Dc, comp["K_c"], adj_local=comp.get("adj_local_c"),
                )
            op_one = comp["op_one"]
            P_c = op_one["P"].copy()
            pi_c = op_one["pi"].copy()

            Pi_list_c = None
            rhos_c_use = None
            slice_weights_c = None
            J_c_hodge = None
            phi_vel_c = None
            delta_lms_wfr_c = None
            if has_time and time_has_flux and wfr is not None and time_labels is not None:
                tl_use = sub["tl_binned"] if sub.get("tl_binned") is not None else np.asarray(time_labels, dtype=np.float64)
                tl_c_act = tl_use[cell_c]
                fin_tl_c = tl_c_act[np.isfinite(tl_c_act)]
                uniq_t_all = wfr["uniq_t"]
                active_t_mask = np.isin(uniq_t_all, np.unique(fin_tl_c)) if len(fin_tl_c) > 0 else np.ones(len(uniq_t_all), dtype=bool)
                if int(np.sum(active_t_mask)) < 2:
                    active_t_mask = np.ones(len(uniq_t_all), dtype=bool)
                rhos_c_raw = wfr["rhos"][np.ix_(active_t_mask, lm_c)]
                row_sums_c = rhos_c_raw.sum(axis=1, keepdims=True)
                valid_rows = row_sums_c[:, 0] > 1e-12
                t_sw_all = sub.get("t_slice_mass")
                if int(np.sum(valid_rows)) >= 2:
                    rhos_c_use = rhos_c_raw[valid_rows] / row_sums_c[valid_rows]
                    uniq_t_c = uniq_t_all[active_t_mask][valid_rows]
                    if t_sw_all is not None and len(t_sw_all) == len(uniq_t_all):
                        slice_weights_c = np.asarray(t_sw_all, dtype=np.float64)[active_t_mask][valid_rows] * row_sums_c[valid_rows, 0]
                else:
                    rhos_c_use = rhos_c_raw / np.maximum(row_sums_c, 1e-15)
                    uniq_t_c = uniq_t_all[active_t_mask]
                    if t_sw_all is not None and len(t_sw_all) == len(uniq_t_all):
                        slice_weights_c = np.asarray(t_sw_all, dtype=np.float64)[active_t_mask] * row_sums_c[:, 0]
                is_staggered = len(uniq_t_c) < len(uniq_t_all)
                use_vel_tilt = (w_cal_c > 0.0 and w_vel_c is not None and Mc >= 3)
                if use_vel_tilt or is_staggered or len(comp_list) > 1:
                    wfr_c = solve_unbalanced_wfr_timecourse(
                        rhos_c_use, uniq_t_c, Dc, comp["K_c"], comp["mass_c"], comp["eps_c"],
                        d_glob_wfr, omega_tilt=(w_vel_c if use_vel_tilt else None),
                    )
                    Pi_list_c = wfr_c["Pi_list"]
                    J_c_hodge = wfr_c["J_wfr"]
                    delta_lms_wfr_c = wfr_c["delta_lms"]
                    t_mean_c = wfr_c["t_mean_lm"]
                    self.growth_lm_[lm_c] = wfr_c["growth_lm"]
                    self.converged_["sinkhorn"] = self.converged_["sinkhorn"] and bool(wfr_c.get("converged", True))
                else:
                    Pi_list_c = [pk[np.ix_(lm_c, lm_c)] for pk in wfr["Pi_list"]]
                    J_c_hodge = wfr["J_wfr"][np.ix_(lm_c, lm_c)]
                    delta_lms_wfr_c = wfr["delta_lms"]
            elif omega_c is not None:
                P_c = P_c * np.exp(np.clip(0.5 * omega_c, -6.0, 6.0))
                P_c /= np.maximum(P_c.sum(axis=1, keepdims=True), 1e-30)
                pi_c, st_conv = _stationary_dist(P_c, pi_c)
                self.converged_["stationary"] = self.converged_["stationary"] and st_conv
                eps_g_c = np.sqrt(np.outer(comp["eps_c"], comp["eps_c"]))
                J_c_hodge = omega_c * (2.0 * np.sqrt(np.maximum(eps_g_c, 1e-12)))
                phi_vel_c = solve_hodge_potential(omega_c, edge_mask_c, edge_len_c, comp["eps_c"])

            has_h1 = h1["n_cycles"] > 0
            # W_e-weighted Hodge harmonic-vs-gradient test & signed orientation on the cycle core
            if has_h1 and J_c_hodge is not None:
                e_harm, e_grad, circ = _hodge_decompose_cycle(J_c_hodge, h1["cocycles"][0])
                if e_grad > e_harm:
                    has_h1 = False
                elif circ < 0.0:
                    h1["theta"] = (-h1["theta"]) % (2.0 * np.pi)
                    h1["cocycles"][0]["theta"] = h1["theta"]
                    h1["cocycles"][0]["eta_e"] = -h1["cocycles"][0]["eta_e"]

            core_mask = h1["cycle_core_mask"] if has_h1 else np.zeros(Mc, dtype=bool)
            vp = discover_tips_and_origin(
                op_one, D_geo_c, comp["K_c"], Zc, comp["eps_c"],
                has_h1, core_mask, adj_local=comp.get("adj_local_c"),
            )

            # Pure cycle iff persistent H^1 is active and zero exiting branch tips exist!
            if has_h1 and len(vp["tips"]) == 0 and not has_explicit_root_c:
                self.n_cycles_ += h1["n_cycles"]
                self.theta_lm_[lm_c] = h1["theta"]
                _em_cyc = edge_mask_c
                if h1.get("repair_edges"):
                    _em_cyc = edge_mask_c.copy()
                    for _ru, _rv in h1["repair_edges"]:
                        _em_cyc[_ru, _rv] = _em_cyc[_rv, _ru] = True
                _dth_h = None
                if h1.get("cocycles"):
                    _c0 = h1["cocycles"][0]
                    if len(_c0.get("sub_idx", ())) == Mc and len(_c0.get("edges_u", ())) > 0:
                        _th0 = h1["theta"]
                        _dth_h = (_th0[None, :] - _th0[:, None] + np.pi) % (2.0 * np.pi) - np.pi
                        _eu0, _ev0, _et0 = _c0["edges_u"], _c0["edges_v"], 2.0 * np.pi * _c0["eta_e"]
                        _dth_h[_eu0, _ev0] = _et0
                        _dth_h[_ev0, _eu0] = -_et0
                v_cyc, P_cyc = compute_cyclic_velocity(
                    Zc, h1["theta"], _em_cyc, edge_len_c, comp["eps_bar"], harmonic_dth=_dth_h
                )
                self.vel_lm_den_[lm_c] = v_cyc
                self.P_dir_lm_[np.ix_(lm_c, lm_c)] = P_cyc
                self.components_.append({
                    "cid": comp["cid"], "regime": "pure_cycle", "is_static": False,
                    "static_exit": "none",
                    "n_cycles": h1["n_cycles"], "n_roots": 0, "n_terminals": 0,
                    "h1_ratio": round(h1["max_ratio"], 2),
                })
                continue

            h_refl_c = vp["h_refl"]

            def _exclude_root_tips(r_lms: Union[int, list[int]]) -> list[int]:
                r_list = [int(r_lms)] if isinstance(r_lms, (int, np.integer)) else [int(r) for r in r_lms]
                tips_c = vp["tips"]
                excluded_owners: set[int] = set()
                if len(tips_c) >= 2 and len(r_list) >= 1:
                    adj_t = vp.get("tip_adj", edge_mask_c)
                    adj_t = adj_t | adj_t.T

                    def _widest_cap(src: int) -> np.ndarray:
                        cap = np.full(Mc, -np.inf, dtype=np.float64)
                        cap[src] = float(h_refl_c[src])
                        vis = np.zeros(Mc, dtype=bool)
                        for _ in range(Mc):
                            u = int(np.argmax(np.where(vis, -np.inf, cap)))
                            cu = float(cap[u])
                            if not np.isfinite(cu):
                                break
                            vis[u] = True
                            nb = adj_t[u] & (~vis)
                            cap[nb] = np.maximum(cap[nb], np.minimum(cu, h_refl_c[nb]))
                        return cap

                    if len(r_list) <= len(tips_c):
                        tb_mat = np.vstack([_widest_cap(r_lm)[tips_c] for r_lm in r_list])
                    else:
                        tb_mat = np.column_stack([_widest_cap(int(t))[r_list] for t in tips_c])
                    for row_i in range(len(r_list)):
                        tb = tb_mat[row_i]
                        ord_b = np.argsort(tb)
                        t_top = int(tips_c[int(ord_b[-1])])
                        b1, b2 = float(tb[ord_b[-1]]), float(tb[ord_b[-2]])
                        if np.isfinite(b1) and np.isfinite(b2) and (b1 - b2) >= 0.5 * max(float(h_refl_c[t_top]) - b2, 1e-12):
                            excluded_owners.add(t_top)

                root_set = set(r_list)
                r_arr = np.asarray(r_list, dtype=int)
                eps_c = comp["eps_c"]
                kept = [
                    t for t in tips_c
                    if t not in root_set and t not in excluded_owners
                    and bool(np.all(D_geo_c[t, r_arr] >= 3.0 * np.sqrt(eps_c[t] + eps_c[r_arr])))
                ]
                if kept:
                    return kept
                d_min = D_geo_c[r_list[0]].copy() if len(r_list) == 1 else np.min(D_geo_c[r_arr], axis=0).copy()
                if excluded_owners:
                    mask_excl = np.zeros(Mc, dtype=bool)
                    for ex_i in excluded_owners:
                        mask_excl[int(ex_i)] = True
                    if not np.all(mask_excl):
                        d_min = np.where(mask_excl, -np.inf, d_min)
                tied = np.where(d_min == float(np.max(d_min)))[0]
                if len(tied) > 1:
                    return [int(tied[int(_canonical_cell_order(Zc[tied])[0])])]
                return [int(tied[0])]

            if explicit_root_lms is not None:
                roots = explicit_root_lms
                sinks = _exclude_root_tips(explicit_root_lms)
                orient_ok = True
            elif has_time and time_has_flux and not has_h1 and rhos_c_use is not None:
                delta_lms_c = delta_lms_wfr_c if delta_lms_wfr_c is not None else float((1.0 / np.pi) * np.sqrt(2.0 * comp["d_c"] / max(comp["mu1"], 1e-6)))
                roots, sinks = find_timecourse_roots_and_sinks(
                    rhos_c_use, Dc, comp["eps_c"], delta_lms=delta_lms_c,
                    adj_local=edge_mask_c, D_geo=D_geo_c, P_smooth=op_one["P"],
                    slice_weights=slice_weights_c,
                )
                orient_ok = True
            elif has_h1 or explicit_pot_lm is not None or shannon_pot_lm is not None or omega_c is not None:
                pot_use = explicit_pot_lm[lm_c] if explicit_pot_lm is not None else (
                    None if shannon_pot_lm is None else shannon_pot_lm[lm_c]
                )
                p_cnt = sub["pot_cell_cnt"][lm_c] if sub.get("pot_cell_cnt") is not None else None
                p_sum = sub["pot_cell_sum"][lm_c] if sub.get("pot_cell_sum") is not None else None
                p_sq = sub["pot_cell_sq"][lm_c] if sub.get("pot_cell_sq") is not None else None
                t_use_c = t_mean_c if time_has_flux else None
                t_cnt = sub["time_cell_cnt"][lm_c] if (t_use_c is not None and sub.get("time_cell_cnt") is not None) else None
                t_sum = sub["time_cell_sum"][lm_c] if (t_use_c is not None and sub.get("time_cell_sum") is not None) else None
                t_sq = sub["time_cell_sq"][lm_c] if (t_use_c is not None and sub.get("time_cell_sq") is not None) else None
                roots, sinks, orient_ok = partition_tips_by_prior(
                    vp["tips"], D_geo_c, op_one["P"], has_h1, core_mask,
                    t_mean_lm=t_use_c, potency_lm=pot_use, omega_ext=omega_c,
                    pot_cell_cnt=p_cnt, pot_cell_sum=p_sum, pot_cell_sq=p_sq,
                    time_cell_cnt=t_cnt, time_cell_sum=t_sum, time_cell_sq=t_sq,
                    n_comps=n_comps_tot,
                    phi_vel=phi_vel_c, edge_mask=edge_mask_c, eps_c=comp["eps_c"],
                )
            else:
                hub, _ = rayleigh_diffusion_origin(
                    op_one["P"], op_one["pi"], Zc, Dc, D_geo_c,
                    edge_mask_c, edge_len_c, evals=op_one.get("evals"),
                )
                roots = [hub]
                sinks = _exclude_root_tips(hub)
                orient_ok = False

            tpt = solve_tpt_and_pseudotime(
                P_c, pi_c, D_geo_c, edge_mask_c, edge_len_c, roots, sinks, Zc,
                t_mean_lm=t_mean_c if (has_time and time_has_flux) else None,
                op_local=op_one,
                branch_offset=fate_offset,
                Pi_list=Pi_list_c,
                rhos_c=rhos_c_use,
                phi_vel=(phi_vel_c if (phi_vel_c is not None and orient_ok and explicit_root_lms is None and not has_h1) else None),
                precomputed_phi=(precomp_varadhan_c if (explicit_root_lms is not None and t_mean_c is None) else None),
            )
            fate_offset += tpt["fate_probs"].shape[1]
            self.phi_lm_[lm_c] = tpt["pseudotime"]
            self.entropy_lm_[lm_c] = tpt["fate_entropy"]
            self.vel_lm_den_[lm_c] = tpt["velocity_lm"]
            self.branch_lm_[lm_c] = tpt["branch_lm"]
            self.P_dir_lm_[np.ix_(lm_c, lm_c)] = tpt["P_dir_lm"]

            if has_h1:
                self.n_cycles_ += h1["n_cycles"]
                self.theta_lm_[lm_c[core_mask]] = h1["theta"][core_mask]
                _em_cyc = edge_mask_c
                if h1.get("repair_edges"):
                    _em_cyc = edge_mask_c.copy()
                    for _ru, _rv in h1["repair_edges"]:
                        _em_cyc[_ru, _rv] = _em_cyc[_rv, _ru] = True
                _dth_h = None
                if h1.get("cocycles"):
                    _c0 = h1["cocycles"][0]
                    if len(_c0.get("sub_idx", ())) == Mc and len(_c0.get("edges_u", ())) > 0:
                        _th0 = h1["theta"]
                        _dth_h = (_th0[None, :] - _th0[:, None] + np.pi) % (2.0 * np.pi) - np.pi
                        _eu0, _ev0, _et0 = _c0["edges_u"], _c0["edges_v"], 2.0 * np.pi * _c0["eta_e"]
                        _dth_h[_eu0, _ev0] = _et0
                        _dth_h[_ev0, _eu0] = -_et0
                v_cyc, P_cyc = compute_cyclic_velocity(
                    Zc, h1["theta"], _em_cyc, edge_len_c, comp["eps_bar"], harmonic_dth=_dth_h
                )
                self.vel_lm_den_[lm_c[core_mask]] = v_cyc[core_mask]
                for loc_i in np.where(core_mask)[0]:
                    self.P_dir_lm_[lm_c[loc_i], lm_c] = P_cyc[loc_i]

            if not has_h1:
                self.roots_lm_.extend([int(lm_c[r]) for r in roots])
            else:
                self.roots_lm_.append(int(lm_c[roots[0]]))
            self.terminals_lm_.extend([int(lm_c[s]) for s in sinks])
            fate_blocks.append((lm_c, tpt["fate_probs"]))
            self.components_.append({
                "cid": comp["cid"], "regime": "cycle_to_branch" if has_h1 else "acyclic",
                "is_static": False, "static_exit": "none",
                "n_cycles": h1["n_cycles"] if has_h1 else 0,
                "n_roots": 1 if has_h1 else len(roots), "n_terminals": len(sinks),
                "orientation_identifiable": bool(orient_ok),
                "h1_ratio": round(h1["max_ratio"], 2),
            })

        for _k_tmp in ("vel_raw_lm", "vel_par_lm", "vel_raw_gram"):
            sub.pop(_k_tmp, None)

        total_fates = sum(fb.shape[1] for _, fb in fate_blocks)
        self.fate_lm_ = np.zeros((M, total_fates), dtype=np.float64)
        col = 0
        for lm_b, fb in fate_blocks:
            k_b = fb.shape[1]
            self.fate_lm_[lm_b, col : col + k_b] = fb
            col += k_b

        if gd["r_gd"] > 0:
            self.vel_lm_orig_ = (self.vel_lm_den_ @ gd["V_r"].T) * float(gd["rms_scale"])
        else:
            self.vel_lm_orig_ = np.zeros((M, D), dtype=np.float64)

        lift_fields_1d = {
            "pseudotime": self.phi_lm_,
            "fate_entropy": self.entropy_lm_,
            "growth_rate": self.growth_lm_,
            "is_static_prob": self.static_lm_.astype(np.float64),
        }
        if self.root_dist_lm_ is not None:
            lift_fields_1d["root_distance"] = self.root_dist_lm_

        lifted = nystrom_lift_streaming(
            sub["X_den"], Z, sub["eps_a"],
            fields_1d=lift_fields_1d,
            fields_2d={
                "fate_probs": self.fate_lm_,
                "velocity": self.vel_lm_orig_,
            },
            theta_lm=self.theta_lm_ if self.n_cycles_ > 0 else None,
            device=sub["device"],
            lm_comp=self.comp_lm_,
            owner_lm=sub["argmax_lm"],
        )

        self.is_static_ = lifted["is_static_prob"] > 0.5
        self.pseudotime_ = lifted["pseudotime"]
        self.pseudotime_[self.is_static_] = np.nan
        self.root_distance_ = (
            np.clip(lifted["root_distance"], 0.0, 1.0)
            if self.root_dist_lm_ is not None
            else None
        )
        self.cyclic_phase_ = lifted.get("cyclic_phase", np.full(N, np.nan, dtype=np.float64))
        self.fate_probs_ = lifted["fate_probs"]
        self.fate_entropy_ = lifted["fate_entropy"]
        self.growth_rate_ = lifted["growth_rate"]
        self.velocity_ = lifted["velocity"]
        # Strictly zero velocity on static cells in both fit() and transform()
        self.velocity_[self.is_static_] = 0.0
        self.branch_labels_ = self.branch_lm_[sub["argmax_lm"]]
        self.abstained_ = bool(np.all(self.is_static_))
        self.orientation_identifiable_ = bool(
            any(bool(c.get("orientation_identifiable", False)) for c in self.components_)
        )
        if root is not None and (self.abstained_ or rooted_comp_abstained):
            warnings.warn(
                "Rheon did not certify a statistically significant trajectory on the rooted component; "
                "pseudotime_ is set to NaN there. Uncertified manifold distance from the root is "
                "available in root_distance_.",
                UserWarning,
                stacklevel=2,
            )
        self.roots_ = np.array([sub["lm_idx"][r] for r in self.roots_lm_], dtype=int)
        self.terminals_ = np.array([sub["lm_idx"][t] for t in self.terminals_lm_], dtype=int)
        self.n_roots_ = len(self.roots_)
        self.n_terminals_ = len(self.terminals_)
        self.n_fates_ = total_fates
        self.branchpoints_ = np.array([], dtype=int)
        if total_fates >= 2:
            ent_max = float(np.nanmax(self.entropy_lm_)) if len(self.entropy_lm_) > 0 else 0.0
            if ent_max > 0.1:
                bp_lm = np.where((self.branch_lm_ == 0) & (self.entropy_lm_ >= 0.5 * ent_max))[0]
                self.branchpoints_ = np.array([sub["lm_idx"][b] for b in bp_lm], dtype=int)
        self.branch_graph_ = {"n_roots": self.n_roots_, "n_terminals": self.n_terminals_, "n_cycles": self.n_cycles_}
        self.is_fitted_ = True
        return self

    def summary(self) -> dict:
        """Return a compact topology, convergence, and regime summary dictionary."""
        if not self.is_fitted_:
            raise RuntimeError("Call fit() before summary().")
        return {
            "n_cells": int(self.sub_["N"]),
            "n_landmarks": int(self.sub_["M"]),
            "n_components": int(len(self.components_)),
            "n_cycles": int(self.n_cycles_),
            "n_roots": int(self.n_roots_),
            "n_terminals": int(self.n_terminals_),
            "n_fates": int(self.n_fates_),
            "abstained": bool(self.abstained_),
            "orientation_identifiable": bool(self.orientation_identifiable_),
            "static_fraction": float(np.mean(self.is_static_)),
            "converged": dict(self.converged_),
            "count_mode": str(getattr(self, "count_mode_", "none")),
            "rank_branch": str(getattr(self, "rank_branch_", "unknown")),
            "static_exit": [str(c.get("static_exit", "none")) for c in self.components_],
            "components": list(self.components_),
        }

    def transform(self, X_new) -> dict:
        """
        Streaming O(N_new * M) out-of-sample Nystrom pushforward (zero refit drift)
        with empirical leave-self-kernel-out in-distribution density percentile p_id (fitted landmarks and bandwidths held fixed; not a refit finite-sample conformal guarantee).
        """
        if not self.is_fitted_:
            raise RuntimeError("Call fit() before transform().")
        if not _is_lazy_matrix(X_new):
            X_new = np.asarray(X_new)
        else:
            X_new = _ensure_row_sliceable_sparse(X_new)
        D_fit = int(self.sub_["D"])
        N_new, _ = _validate_matrix_streaming(X_new, name="X_new", expected_cols=D_fit, min_rows=1, min_cols=0)
        has_root_dist = getattr(self, "root_dist_lm_", None) is not None
        if D_fit == 0:
            return {
                "pseudotime": np.full(N_new, np.nan, dtype=np.float64),
                "root_distance": np.full(N_new, np.nan, dtype=np.float64) if has_root_dist else None,
                "cyclic_phase": np.full(N_new, np.nan, dtype=np.float64),
                "fate_probs": np.zeros((N_new, 0), dtype=np.float64),
                "fate_entropy": np.zeros(N_new, dtype=np.float64),
                "growth_rate": np.zeros(N_new, dtype=np.float64),
                "velocity": np.zeros((N_new, 0), dtype=np.float64),
                "is_static": np.ones(N_new, dtype=bool),
                "branch_labels": np.zeros(N_new, dtype=int),
                "p_id": np.ones(N_new, dtype=np.float64),
            }

        gd = self.sub_["gd"]
        rms = float(gd["rms_scale"])
        fit_x_dtype = self.sub_["X_den"].dtype
        fit_out2_dtype = self.fate_probs_.dtype
        if gd["r_gd"] > 0 and rms > 0.0:
            proj = gd["V_r"] * (gd["shrink"] / rms)[None, :]
            X_den_new = _project_linear_streaming(
                X_new, gd["mean"], proj, device=self.sub_["device"], out_dtype=fit_x_dtype,
            )
        else:
            X_den_new = np.zeros((N_new, self.sub_["Z"].shape[1]), dtype=fit_x_dtype)

        tr_fields_1d = {
            "pseudotime": self.phi_lm_,
            "fate_entropy": self.entropy_lm_,
            "growth_rate": self.growth_lm_,
            "is_static_prob": self.static_lm_.astype(np.float64),
        }
        if has_root_dist:
            tr_fields_1d["root_distance"] = self.root_dist_lm_

        lifted = nystrom_lift_streaming(
            X_den_new, self.sub_["Z"], self.sub_["eps_a"],
            fields_1d=tr_fields_1d,
            fields_2d={
                "fate_probs": self.fate_lm_,
                "velocity": self.vel_lm_orig_,
            },
            theta_lm=self.theta_lm_ if self.n_cycles_ > 0 else None,
            device=self.sub_["device"],
            out2_dtype=fit_out2_dtype,
            lm_comp=getattr(self, "comp_lm_", None),
        )
        z_ref = self.sub_["z_sorted"]
        z_new = lifted["z_cell"]
        ranks = np.searchsorted(z_ref, z_new, side="right")
        p_id = (1.0 + ranks) / (float(len(z_ref)) + 1.0)
        branch_new = self.branch_lm_[lifted["argmax_lm"]]
        is_static_new = lifted["is_static_prob"] > 0.5
        pt_new = lifted["pseudotime"]
        pt_new[is_static_new] = np.nan
        rd_new = np.clip(lifted["root_distance"], 0.0, 1.0) if has_root_dist else None
        vel_new = lifted["velocity"]
        vel_new[is_static_new] = 0.0

        return {
            "pseudotime": pt_new,
            "root_distance": rd_new,
            "cyclic_phase": lifted.get("cyclic_phase", np.full(N_new, np.nan, dtype=np.float64)),
            "fate_probs": lifted["fate_probs"],
            "fate_entropy": lifted["fate_entropy"],
            "growth_rate": lifted["growth_rate"],
            "velocity": vel_new,
            "is_static": is_static_new,
            "branch_labels": branch_new,
            "p_id": p_id,
        }

    def driver_genes(
        self,
        expr,
        gene_names: Optional[list[str]] = None,
        top_n: int = 20,
    ) -> dict:
        """Identify early bifurcation-switch driver genes with decision-zone trend subtraction, p-values, and BH-FDR."""
        if not self.is_fitted_:
            raise RuntimeError("Call fit() before driver_genes().")
        scores, pvals, qvals = score_switch_genes(
            expr, self.sub_["argmax_lm"], self.phi_lm_, self.fate_lm_, return_stats=True,
        )
        return {
            "scores": scores,
            "p_values": pvals,
            "q_values": qvals,
            "top_genes": rank_driver_genes(scores, gene_names=gene_names, top_n=top_n),
        }
