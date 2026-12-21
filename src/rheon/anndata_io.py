"""
Drop-in AnnData integration and distortion-free 2D embedding velocity projection for Rheon.
"""
from __future__ import annotations
from typing import Optional
import numpy as np
import scipy.sparse as sp

from .drivers import _DeclaredTotalCounts
from .model import Rheon, _is_lazy_matrix
from .geometry import nystrom_lift_streaming

_OBS_TOTAL_COUNT_KEYS = ("total_counts", "n_counts", "nCount_RNA", "n_umi", "total_umis")


def _obs_to_float64(col) -> np.ndarray:
    """Convert an AnnData.obs column (including pandas nullable/object columns with pd.NA) to float64."""
    try:
        return np.asarray(col.to_numpy(dtype=np.float64, na_value=np.nan), dtype=np.float64)
    except TypeError:
        return np.asarray(col.to_numpy(dtype=np.float64), dtype=np.float64)


def _is_numeric_obs_column(col) -> bool:
    """Return True for numpy or pandas nullable numeric obs columns, excluding booleans."""
    dtype = getattr(col, "dtype", None)
    if dtype is not None:
        try:
            import pandas as pd
            return bool(pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_bool_dtype(dtype))
        except ImportError:
            pass
        if isinstance(dtype, np.dtype):
            return bool(np.issubdtype(dtype, np.number) and not np.issubdtype(dtype, np.bool_))
    arr = np.asarray(col.to_numpy())
    return bool(np.issubdtype(arr.dtype, np.number) and not np.issubdtype(arr.dtype, np.bool_))


def project_velocity_to_embedding(model: Rheon, X_emb: np.ndarray) -> np.ndarray:
    """
    Project Rheon's mesoscopic directed transition operator P_dir cleanly onto any 2D/3D
    visualization embedding X_emb (N, d_emb) (e.g., UMAP) without ambient vector distortion.
    """
    X_emb = np.asarray(X_emb, dtype=np.float64)
    sub = model.sub_
    M = sub["M"]
    argmax_lm = sub["argmax_lm"]
    # Compute landmark barycenters in the 2D embedding
    counts = np.bincount(argmax_lm, minlength=M).astype(np.float64)
    emb_lm = np.zeros((M, X_emb.shape[1]), dtype=np.float64)
    zero_c = counts == 0
    for d in range(X_emb.shape[1]):
        emb_lm[:, d] = np.bincount(argmax_lm, weights=X_emb[:, d], minlength=M) / np.maximum(counts, 1.0)
    if np.any(zero_c):
        emb_lm[zero_c] = X_emb[sub["lm_idx"][zero_c]]
    # Exact transition-kernel displacement in 2D embedding space: v_emb(a) = sum_b P_dir[a, b] * (y_b - y_a)
    P_dir = model.P_dir_lm_
    v_emb_lm = (P_dir @ emb_lm) - (P_dir.sum(axis=1, keepdims=True) * emb_lm)
    lifted = nystrom_lift_streaming(
        sub["X_den"], sub["Z"], sub["eps_a"],
        fields_1d={}, fields_2d={"v_emb": v_emb_lm},
        device=sub["device"],
    )
    v_emb = lifted["v_emb"]
    v_emb[model.is_static_] = 0.0
    return v_emb


def embed_anndata(
    adata,
    use_rep: str = "X_pca",
    time_key: Optional[str] = None,
    velocity_key: Optional[str] = None,
    potency_key: Optional[str] = None,
    root: Optional[int | str | np.ndarray] = None,
    root_cluster_key: Optional[str] = None,
    counts_layer: Optional[str] = None,
    embedding_key: Optional[str] = "X_umap",
    device: str = "auto",
    random_state: int = 0,
    copy: bool = False,
) -> tuple[object, Rheon]:
    """
    Drop-in AnnData interface for Rheon.

    Reads representation `adata.obsm[use_rep]` (auto-computing standard Scanpy PCA if absent),
    fits Rheon, and stores outputs cleanly into:
      - `adata.obs['rheon_pseudotime']`
      - `adata.obs['rheon_root_distance']` (when `root` is provided)
      - `adata.obs['rheon_cyclic_phase']`
      - `adata.obs['rheon_fate_entropy']`
      - `adata.obs['rheon_growth_rate']`
      - `adata.obs['rheon_branch']`
      - `adata.obs['rheon_is_static']`
      - `adata.obsm['rheon_fate_probs']`
      - `adata.obsm['rheon_velocity']`
      - `adata.obsm['rheon_velocity_umap']` (if `embedding_key` is in `adata.obsm`)
      - `adata.uns['rheon']` (topology summary, roots, terminals, branchpoints, branch graph)
    """
    ad = adata.copy() if copy else adata

    if use_rep in ad.obsm:
        X = ad.obsm[use_rep]
        if not _is_lazy_matrix(X):
            X = np.asarray(X)
    else:
        if getattr(ad, "isbacked", False):
            raise ValueError(
                f"Representation {use_rep!r} not found in backed AnnData.obsm; "
                "pass an existing embedding key via use_rep (e.g. 'X_pca') or load into memory."
            )
        import scanpy as sc
        import anndata as _anndata
        # Build a lightweight view-free AnnData holding ONLY X (never cloning all layers/obsm!)
        ad_tmp = _anndata.AnnData(X=ad.X.copy())
        sc.pp.normalize_total(ad_tmp, target_sum=1e4)
        sc.pp.log1p(ad_tmp)
        n_hvg = min(2000, ad_tmp.n_vars)
        if ad_tmp.n_vars > n_hvg:
            sc.pp.highly_variable_genes(ad_tmp, n_top_genes=n_hvg)
            ad_tmp = ad_tmp[:, ad_tmp.var["highly_variable"]].copy()
        n_pcs = min(50, ad_tmp.n_obs - 1, ad_tmp.n_vars - 1)
        sc.tl.pca(ad_tmp, n_comps=n_pcs, random_state=random_state)
        X = np.asarray(ad_tmp.obsm["X_pca"])
        ad.obsm[use_rep] = X

    time_labels = _obs_to_float64(ad.obs[time_key]) if time_key is not None else None
    potency_prior = _obs_to_float64(ad.obs[potency_key]) if potency_key is not None else None
    velocity_prior = np.asarray(ad.obsm[velocity_key], dtype=np.float64) if velocity_key is not None else None

    root_arg = root
    if root is not None and root_cluster_key is not None:
        if root_cluster_key not in ad.obs:
            raise ValueError(f"root_cluster_key={root_cluster_key!r} not found in adata.obs.")
        if isinstance(root, (bool, np.bool_)) or not isinstance(root, (str, int, np.integer)):
            raise ValueError("root must be a cluster label (str or int) when root_cluster_key is provided.")
        col = ad.obs[root_cluster_key]
        eq = col == root
        mask = np.asarray(eq.fillna(False).to_numpy() if hasattr(eq, "fillna") else eq, dtype=bool)
        if not np.any(mask) and isinstance(root, str):
            mask = np.asarray(col.astype(str).to_numpy() == root, dtype=bool)
            if hasattr(col, "notna"):
                mask &= np.asarray(col.notna().to_numpy(), dtype=bool)
        if not np.any(mask):
            raise ValueError(f"root={root!r} matched 0 cells in adata.obs[{root_cluster_key!r}].")
        root_arg = mask
    elif isinstance(root, str):
        if root in ad.obs_names:
            loc = ad.obs_names.get_loc(root)
            if isinstance(loc, (int, np.integer)) and not isinstance(loc, (bool, np.bool_)):
                root_arg = int(loc)
            else:
                root_arg = np.asarray(ad.obs_names == root, dtype=bool)
        else:
            raise ValueError(f"root={root!r} not found in obs_names and root_cluster_key not provided.")

    # Prefer declared raw counts provenance: explicit counts_layer -> layers['counts'] -> raw.X
    # -> adata.X paired with a declared obs total-count column (never silently sniffing undeclared adata.X).
    counts = None
    counts_source = None
    if counts_layer is not None:
        if counts_layer not in ad.layers:
            raise ValueError(f"counts_layer={counts_layer!r} not found in adata.layers.")
        counts = ad.layers[counts_layer]
        counts_source = f"layers[{counts_layer!r}]"
    elif "counts" in ad.layers:
        counts = ad.layers["counts"]
        counts_source = "layers['counts']"
    elif getattr(ad, "raw", None) is not None and ad.raw.X is not None and ad.raw.X.shape[0] == ad.n_obs:
        counts = ad.raw.X
        counts_source = "raw.X"
    else:
        for _ck in _OBS_TOTAL_COUNT_KEYS:
            if _ck in ad.obs:
                _col = ad.obs[_ck]
                if _is_numeric_obs_column(_col):
                    counts = _DeclaredTotalCounts(ad.X, _obs_to_float64(_col), key=_ck)
                    counts_source = f"X+obs[{_ck!r}]"
                    break

    model = Rheon(device=device, random_state=random_state).fit(
        X,
        time_labels=time_labels,
        velocity_prior=velocity_prior,
        potency_prior=potency_prior,
        counts=counts,
        root=root_arg,
    )

    if getattr(ad, "isbacked", False) and getattr(ad.file, "_filemode", "r") == "r":
        return ad, model

    ad.obs["rheon_pseudotime"] = model.pseudotime_
    if model.root_distance_ is not None:
        ad.obs["rheon_root_distance"] = model.root_distance_
    ad.obs["rheon_cyclic_phase"] = model.cyclic_phase_
    ad.obs["rheon_fate_entropy"] = model.fate_entropy_
    ad.obs["rheon_growth_rate"] = model.growth_rate_
    ad.obs["rheon_branch"] = model.branch_labels_.astype(int)
    ad.obs["rheon_is_static"] = model.is_static_.astype(bool)
    ad.obsm["rheon_fate_probs"] = model.fate_probs_
    ad.obsm["rheon_velocity"] = model.velocity_

    if embedding_key is not None and embedding_key in ad.obsm:
        emb_suffix = embedding_key.removeprefix("X_")
        ad.obsm[f"rheon_velocity_{emb_suffix}"] = project_velocity_to_embedding(model, ad.obsm[embedding_key])

    ad.uns["rheon"] = {
        "summary": model.summary(),
        "roots": model.roots_,
        "terminals": model.terminals_,
        "branchpoints": model.branchpoints_,
        "branch_graph": model.branch_graph_,
        "count_mode": model.count_mode_,
        "counts_source": counts_source,
    }
    return ad, model


fit_anndata = embed_anndata
