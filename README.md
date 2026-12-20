# Rheon (v0.8.0)

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](paper/RHEON.pdf)

**Zero-tuning-knob, splicing-free manifold flow, persistent-cohomology cycle detection, and non-equilibrium cell-fate inference at million-cell scale.**

https://github.com/user-attachments/assets/872b87db-5e7b-4820-9efb-927b95f4ef9e

*Rheon — A cell at a fork (4:37 explainer; [full 1080p60 master MP4](https://github.com/openevidence/rheon/releases/download/v0.3.0/RHEON_explainer_1080p60.mp4)).*

Rheon (Greek *rheo*, "to flow") infers pseudotime, cell-cycle phase, fate probabilities and velocity directly from any embedding, such as PCA, with no splicing data. One operator framework covers snapshots, multi-timepoint experiments with proliferation and apoptosis, and optional directional priors.


## Known issues (0.8.0)

- **Seed dependence:** Fixed-seed row and column shuffle invariance is tight (7.8e-15 / 8.9e-15), but changing only `random_state` across 0, 1, 2, 7, and 42 on rooted `marques2016_oligodendrocyte` (5,069 cells) swings signed Spearman from +0.0232 to +0.7791 (SD 0.2906, max swing 0.7559; identical in 0.7.0 and 0.8.0; `dyn_gold_mesoderm_loh` SD is 0.0225). A fix for the seed dependence is in progress.
- **Count nulls under Pearson-residual PCA:** On the independent null suite, 0.8.0 gives 0 of 35 false trajectories on synthetic static nulls and 0 of 16 on log1p nulls (0 of 10 Poisson redraws, 0 of 6 binomial thinning), but still triggers false trajectories with Pearson-residual PCA on 3 of 5 depth-preserving Poisson redraws and 5 of 6 real-cell binomial thinning nulls (4 of 4 linear/block, 1 of 2 30%-minority 5x blocks), plus 1 of 4 pure FACS controls (`pure_jurkat`; CD19 B, CD56 NK, and CD14 mono abstain).
- **Cycles:** Misses the real `dyn_gold_cellcycle_buettner` cell cycle (0 cycles rooted and unrooted; finds synthetic `dyntoy_cyclic_1` at 0.701 and `dyntoy_cyclic_2` at 0.894). Conversely, rooted Rheon reports false cycles on 3 non-cyclic datasets (`dyn_syn_splatter_bifurc_1`: 2, `dyn_syn_splatter_multifurc_1`: 2, `dyn_syn_dyntoy_disconn_1`: 1) in both 0.7.0 and 0.8.0.
- **Fate coverage and unrooted orientation:** Across 38 independent open trajectories, multi-fate coverage is 14 of 38 (below Slingshot 2.18.0 at 27 of 38 and CellRank2 at 25 of 38; paired fate-branch AUROC 0.8172 vs. 0.8479 for CellRank2 over n = 10, 2 wins / 1 tie / 7 losses). Unrooted mean signed Spearman is +0.0849 (cor_dist 0.3468) vs. +0.6707 rooted (8 inverted sets with signed Spearman <= -0.28, 5 abstentions, 4 all-NaN cycle/disconnected sets).
- **Conformal OOD rejection:** On a symmetric 50/50 split of `pure_jurkat`, leave-self-out conformal scoring rejects 188 of 1,629 (11.54%) and 192 of 1,629 (11.79%) against nominal 5%.

## Highlights

- **Abstains on tested static and log1p count nulls.** Rheon abstains on Gaussian, ellipsoid, separated-cluster, uniform solid (disk, square, cube, 5-D ball), and isotropic overlapping-cluster nulls (0/280 blind Gaussian FPs, 0/35 independent synthetic static nulls, 0/16 log1p count nulls, 11/11 solids, 9/9 bimodals, 32/40 5-cluster clouds). See Known issues (0.8.0) for Pearson-residual count nulls and `pure_jurkat`.
- **Finds clean synthetic cycles.** Pure-cycle phase alignment 0.983 (vs 0.468 for DPT and 0.439 for Palantir), and 0.701 / 0.894 on `dyntoy_cyclic_1/2`. See Known issues (0.8.0) for the missed real cell cycle and 3 false-cycle datasets.
- **Unrooted orientation on select atlases.** Whole-animal Hydra (22.7k cells) reaches +0.790 unrooted (vs +0.377 for DPT given a root), and held-out mouse gastrulation E7.5 reaches +0.843 unrooted (vs +0.831 for rooted DPT). Across 38 independent trajectories, unrooted mean signed Spearman is +0.0849 vs +0.6707 rooted; pass `root=` or `time_labels=` when available.
- **Million-cell scale.** 2M cells fit in 5.17 s on an H100 at 0.160 GB peak allocated VRAM (1M in 3.69 s), and new cells are placed with zero drift.

## How it works

1. **Mesoscopic geometry.** Scale-, shift- and rotation-invariant denoising picks the signal subspace and intrinsic dimension, then builds a landmark diffusion operator in O(NM) time.
2. **One calibrated abstention test.** Components with no cycle, flux, velocity or root are tested against Gaussianity and local John sphericity (Kantorovich-orthant ceiling); locally isotropic static clouds abstain.
3. **Cycles.** Persistent H¹ cohomology, checked against matched Gaussian null draws, detects loops and separates true cycles from convergent branches.
4. **Fates and time.** Unbalanced optimal transport links timepoints, multi-scale Morse persistence finds tips, and screened (killed-walk) Feynman–Kac committors with Doob h-transform normalization (finite-time on time courses) give fate probabilities and fate entropy.
5. **Drivers and transfer.** Switch genes are ranked near each branch point, and `transform()` places unseen cells without refitting.

## What's new in v0.8.0

- **Universal non-Gaussian static-null abstention:** Leave-one-out local John sphericity against the Kantorovich-orthant ceiling `1 / (pi * (pi - 2))` abstains on 11/11 solids (0 false cycles), 9/9 bimodals, 32/40 5-cluster clouds, and 10/10 internal Pearson-Poisson nulls (down from 9/10 in v0.7.0; see Known issues for 3/5 false trajectories on the independent Pearson-residual suite).
- **Symmetric-star fix with bit-identical atlases:** Recovers 5-arm (1/5 → 5/5) and 7-arm (0/5 → 5/5) stars that v0.7.0 missed, keeps noisy arcs (σ = 0.20) and Y-trees (σ = 0.12) active 5/5, and leaves all real developmental atlases bit-identical to v0.7.0 (0.0 max diff).
- **Pre-smoothed velocity-noise immunity:** Combines SNR shrinkage, an ambient-subspace F-test, and continuous quadratic Stein shrinkage over the Bonferroni-combined Haar-O(r) Dirichlet + potential-variance Hodge test (5% FWER). Rejects 40/40 ambient kNN-smoothed priors and 16/16 heavily smoothed Gaussians.
- **Standing nulls and unchanged GPU scaling:** 0/10 internal Pearson-Poisson false trajectories and orientations (independent suite: 3/5), 0/10 20× depth-ramp false orientations, row+column shuffle parity 8.15e-13, Bone Marrow CPU/CUDA parity 2.00e-15, and unchanged H100 scaling (2M cells in 5.17 s vs 5.34 s at 0.160 GB VRAM). Details in [CHANGELOG.md](CHANGELOG.md).

| Benchmark | Metric | v0.7.0 | v0.8.0 |
|---|---|---:|---:|
| Gaussian / ellipsoid / separated nulls (fast / fresh blind) | False trajectories | 0 / 30 · 0 / 280 | 0 / 30 · 0 / 280 |
| Uniform convex solids (disk, square, cube, 5-D ball) | Abstained (false cycles) | 0 / 11 (0) | 11 / 11 (0) |
| Overlapping bimodal Gaussians (sep 2.2–3.5) | Abstained | 0 / 9 | 9 / 9 |
| Synthetic 5-cluster mature tissue (3-seed / 40-seed) | Abstained | 0 / 3 · 0 / 40 | 3 / 3 · 32 / 40 |
| Symmetric 5-arm / 7-arm stars (5 seeds each) | Active trajectories | 1 / 5 · 0 / 5 | 5 / 5 · 5 / 5 |
| Noisy filaments (arc σ = 0.20 / 0.25 · Y σ = 0.12 / 0.15) | Active trajectories | 5 / 5 · 5 / 5 · 5 / 5 · 5 / 5 | 5 / 5 · 0 / 5 · 5 / 5 · 1 / 5 |
| Ambient kNN-smoothed noise velocity (k = 15–100) | False positives | 40 / 40 | 0 / 40 |
| Smoothed-noise velocity suite (k = 15, 30) | False orient / Gauss abstained | 4 / 4 · 1 / 4 | 0 / 4 · 4 / 4 |
| Heavily smoothed Gaussians (k = N/2, 3N/4 · exact k = N) | False positives | 16 / 16 · 12 / 12 | 0 / 16 · 0 / 12 |
| True velocity controls (arc ±V / CW & CCW cycles / diamond) | ρ / align / cycles | ±0.9995 / pass / 0 | ±0.9995 / pass / 0 |
| Thick-band uniform drift along the longest axis (ε = 0–0.20) | Calibration weight w | 0.975–1.000 | 0.960–1.000 |
| Curved 2-D sheet (r = 3) / Paul15 lineage gradient (k = 15–60) | Calibration weight w | 1.000 / 0.887–0.958 | 0.863–0.866 / 0.702–0.791 |
| Two-way 1-D rod velocity (splits 0.5–0.9) | Calibration weight w | 0.994–0.995 | 0.994–0.995 |
| Internal depth-preserving Pearson-Poisson null (10 seeds; indep. 3/5) | False traj / false orient | 9 / 10 · 0 / 10 | 0 / 10 · 0 / 10 |
| 20×-depth log1p PCA null / 20× depth-ramp on active arc | False traj / false orient | 10 / 10 · 0 / 10 · 0 / 10 | 10 / 10 · 0 / 10 · 0 / 10 |
| 5 dev bio atlases (rooted & unrooted) | Max diff vs v0.7.0 | baseline | 0.0 (bit-identical) |
| Simultaneous row + column shuffle | Max pseudotime / w diff | 8.15e-13 / 0.0 | 8.15e-13 / 4.84e-14 |
| Bone Marrow CPU vs CUDA parity | Max pseudotime / fate diff | 1.55e-15 | 2.00e-15 / 1.20e-13 |
| H100 scale (200k / 1M / 2M cells, same session) | Runtime (0.16–0.18 GB VRAM) | 2.43 / 3.65 / 5.34 s | 2.32 / 3.69 / 5.17 s |

<details><summary>Additional v0.8.0 notes and honest tradeoffs</summary>

- **Real adult PBMC (`pbmc68k_reduced`) and 5-cluster mixtures:** Real adult PBMC stays active (0 false cycles) because blood lineages form anisotropic sub-manifolds. Across 40 seeds of synthetic 5-cluster clouds, 32/40 abstain (5/40 sit slightly above 1.0, 3/40 trigger false H1 cycles).
- **Noisy-filament and rare-bridge limits:** The 15-D arc abstains 5/5 at σ = 0.25 (5/5 active at 0.20) and the 20-D Y-tree abstains 4/5 at σ = 0.15 (5/5 active at 0.12), while rooted fits recover ρ = 0.95–0.96; bridges holding <= 12% of cells between static blobs also abstain.
- **Velocity calibration bounds:** Ambient kNN-smoothed noise is rejected 0/40, whereas 1-D (r = 1) in-axis smoothed noise (k >= 30) stays accepted as in v0.7.0. Full-rank Gaussians carry the nominal ~5% Type-I rate; planar 4-arm radial fields, 4×2×1 slab drifts, thick-band flows > 5° off the long axis, and literal 1-D priors without `time_labels` are conservatively rejected.
- **Unrooted orientation:** Unchanged from v0.7.0 (`diffusion_tensor_origin`, bit-identical across all dev atlases and holdouts).

</details>

## Installation

```bash
pip install rheon-sc
# Or from source with optional GPU & AnnData support:
pip install -e ".[gpu,anndata,dev]"

pytest -v
```

## Quick start

```python
import numpy as np
from rheon import Rheon, embed_anndata

model = Rheon(device="auto")  # auto-uses CUDA GPU when available, else vectorized CPU
model.fit(X_pca)              # unrooted discovery, or pass root=root_idx / time_labels=t

pseudotime = model.pseudotime_
phase = model.cyclic_phase_
fates = model.fate_probs_
entropy = model.fate_entropy_
velocity = model.velocity_
is_static = model.is_static_

pred = model.transform(X_unseen)  # zero-drift out-of-sample inference + conformal p_id
drivers = model.driver_genes(expr_matrix, gene_names=var_names, top_n=20)

# Drop-in AnnData API
adata, model = embed_anndata(adata, use_rep="X_pca", embedding_key="X_umap")  # pass counts_layer="counts" to use raw-count entropy
```

## Benchmarks

The archival tables and figure plates below were generated with `rheon-sc` v0.4.0 and not regenerated here; the comparison table above holds the fresh v0.7.0 → v0.8.0 measurements.

![Universal Topologies and Fates](docs/figures/fig1_topology_and_fates.png)

*Topologies, fates and switch drivers.*


### Independent 38-dataset open benchmark (v0.8.0, audited)

On 38 independent open trajectories (strictly paired comparisons, tie tolerance 0.02, 95% bootstrap CI), rooted Rheon 0.8.0 has the highest point mean signed Spearman (+0.6707; cor_dist 0.4999; 0.7.0 was +0.6675 / 0.4991), with all 95% confidence intervals against compared tools crossing zero:

- **vs. DPT (n = 38):** delta +0.0558, 95% CI -0.0282 to 0.1533 (16 wins, 9 ties, 13 losses).
- **vs. Palantir (n = 36):** delta +0.0303, 95% CI -0.0544 to 0.1183 (12 wins, 13 ties, 11 losses). On paired cor_dist (n = 33), Palantir leads (0.5092 vs. 0.4935; 13 wins, 8 ties, 12 losses).
- **vs. Slingshot 2.18.0 (n = 37):** delta +0.0474, 95% CI -0.0442 to 0.1426 (15 wins, 12 ties, 10 losses). On paired cor_dist (n = 34), 0.4999 vs. 0.4947 (16 wins, 3 ties, 15 losses).
- **Multi-fate coverage & AUROC:** 14 of 38 datasets (vs. Slingshot 27 of 38, CellRank2 25 of 38); paired fate-branch AUROC vs. CellRank2 (n = 10): 0.8172 vs. 0.8479 (2 wins, 1 tie, 7 losses).
- **Unrooted:** mean signed Spearman +0.0849 (cor_dist 0.3468); pass `root=` or `time_labels=` when available.

### Static-null calibration

| Negative control | Scanpy DPT | Palantir | **Rheon** |
|---|---|---|---|
| Isotropic 50D Gaussian | trajectory | trajectory | **abstains** |
| 10:1 stretched 50D ellipsoid | trajectory | trajectory | **abstains** |
| 5 separated Gaussian clusters | trajectory | crash (inf) | **abstains** |
| Static cluster beside a real trajectory | orders static cells | orders static cells | **static part flagged** (TPR 1.000, FPR 0.000) |
| Flat 2-D disk / square / 3-D cube / 5-D ball | trajectory | trajectory | **abstains** (11/11, 0 false cycles) |
| Overlapping bimodal Gaussians & synthetic 5-cluster clouds | trajectory | trajectory | **abstains** (9/9 & 32/40, 0–3 false cycles) |
| Adult PBMC (`pbmc3k`, `pbmc68k`) | trajectory | trajectory | trajectory (0 false cycles) |

### Synthetic stress suite

<details><summary>15 synthetic scenarios: Rheon vs Scanpy DPT and Palantir</summary>

| Scenario (metric) | Rheon input | Scanpy DPT | Palantir | **Rheon** |
|---|---|---:|---:|---:|
| Y-bifurcation (Spearman / fate corr) | given root | 0.992 / — | 0.998 / 0.000 | **0.997 / 0.910** |
| 5:1 asymmetric Y (Spearman / trunk bias) | given root | 0.445 / — | 0.999 / 0.338 | **0.999 / 0.070** |
| Convergent Y, two roots (Spearman) | potency prior | 0.184 | 0.272 | **0.998** |
| Convergent diamond (Spearman / cycles) | time labels | 0.972 / 0 | 0.996 / 0 | **0.997 / 0** |
| Pure cycle (phase alignment) | unsupervised | 0.468 | 0.439 | **0.983** |
| 4:1 elliptical cycle (phase alignment) | unsupervised | 0.664 | 0.411 | **0.953** |
| Cycle-to-Y-branch (Spearman / phase / fate) | unsupervised | -0.332 / 0.589 | 0.972 / 0.556 / 0.000 | **0.950 / 0.982 / 0.890** |
| 2-D sheet with sparse dip (Spearman / cycles) | given root | 0.973 / 0 | 0.963 / 0 | **0.980 / 0** |
| Annulus + 6 outlier bridge cells (phase / cycles) | unsupervised | 0.640 / 0 | 0.427 / 0 | **0.995 / 1** |
| Unbalanced 10× proliferation/apoptosis (ρ / fate / g) | time labels | 0.904 / — / — | 0.978 / NaN / — | **0.988 / 0.903 / +0.722** |
| Disjoint-support leap (Spearman / fate) | time labels | 0.225 / — | 0.345 / 0.224 | **0.937 / 0.991** |
| Disconnected mixed + static (TPR / FPR / ρ) | potency prior | 0% / 0% / 0.992 | 0% / 0% / 0.460 | **100% / 0% / 0.929** |
| Inverted velocity prior (Spearman / weight) | time + velocity | 0.993 (ignores) | 0.999 (ignores) | **0.999 / 0.000** |
| Rare stem, 0.1% of 20k (ρ / OOD AUROC) | given root | — | — | **0.997 / 1.000** |
| Switch driver genes (AUROC / AP) | given root | N/A | N/A | **1.000 / 1.000** |

A single root cell cannot specify several disconnected or convergent origins, so those two scenarios use `potency_prior`.

</details>

### Real biological atlases (Spearman with reference time)

![Real Biological Atlases](docs/figures/fig2_biological_atlases.png)

| Dataset | Split | DPT (root) | Palantir (root) | scVelo | **Rheon, no root** | **Rheon, root** | **Rheon, time labels** |
|---|---|---:|---:|---:|---:|---:|---:|
| Pancreas (3.7k) | Dev | 0.930 | 0.951 | 0.945 | -0.807 | **+0.943** | — |
| Paul15 hematopoiesis (2.7k) | Dev | 0.577 | 0.512 | N/A | **+0.570** | +0.507 | — |
| Human bone marrow (5.8k) | Dev | 0.851 | 0.865 | 0.233 | +0.736 | **+0.823** | — |
| Hydra whole-animal (22.7k) | Dev | 0.283 | 0.209 | N/A | **+0.768** | +0.765 | — |
| Gastrulation erythroid (9.8k) | Dev | 0.949 | 0.954 | 0.928 | +0.346 | +0.961 | **+0.963** |
| Dentate gyrus (2.9k) | Dev | 0.767 | 0.649 | -0.383 | -0.666 | **+0.731** | +0.604 |
| Mouse gastrulation E7.5 (7.2k) | Holdout | 0.504 | 0.529 | — | **+0.473** | +0.451 | — |
| Mouse gastrulation full (89.3k) | Holdout | 0.528 | not run | — | -0.131 | **+0.578** | — |
| Moignard15 (3.9k, 42 genes) | Holdout | 0.010 | 0.065 | N/A | **+0.122** | +0.110 | — |

Unrooted Paul15, bone marrow and Hydra are stable across 6/6 seeds (archival v0.4.0); see Known issues (0.8.0) for seed dependence on `marques2016_oligodendrocyte`. Negative unrooted values mean the wrong end was chosen as origin.

### Scale (D = 50, single root)

![Scaling and Calibration](docs/figures/fig3_scaling_and_abstention.png)

| Cells | H100 `fit()` | H100 `transform(10k)` | CPU `fit()` | CPU `transform(10k)` | Spearman (GPU / CPU) | OOD AUROC |
|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | 1.03 s | 12.4 ms | 1.06 s | 134.8 ms | 0.9983 / 0.9985 | 1.0000 |
| 50,000 | 0.58 s | 8.3 ms | 3.72 s | 152.4 ms | 0.9985 / 0.9984 | 1.0000 |
| 200,000 | 0.69 s | 10.0 ms | 12.55 s | 145.4 ms | 0.9985 / 0.9984 | 1.0000 |
| **1,000,000** | **1.29 s** | **11.1 ms** | **65.43 s** | **150.7 ms** | **0.9984 / 0.9984** | **1.0000** |

All runs use 496 landmarks; peak VRAM at 1M cells is 5.16 GB.

## Limitations

- **Locally isotropic static null.** Uniform solids, heavy-tailed clouds, and isotropic mixtures abstain cleanly, while anisotropic multi-cluster tissues (adult PBMC), literal 1-D bimodals, and unstabilized 20×-depth log1p PCA bananas remain active (0 false cycles).
- **Unrooted orientation is heuristic.** Pancreas, dentate gyrus and full gastrulation still need a root or `time_labels`. Ambient kNN-smoothed velocity noise is rejected (0/40), whereas strictly 1-D in-axis noise and globally sign-inverted smooth fields without `time_labels` remain indistinguishable from forward flow.
- **Arcs and noisy cell cycles.** Nearly closed 330°–345° arcs can register as cycles at higher noise, while noisy biological cell cycles in PCA-50 may need cell-cycle gene selection or supervision.
- **Denoising needs a noise tail.** Pre-truncated all-signal embeddings (for example 8–10D) cannot separate signal from a missing noise bulk.
- **Seed and gene sensitivity.** On rooted `marques2016_oligodendrocyte` (5,069 cells), varying only `random_state` across 0, 1, 2, 7, and 42 swings signed Spearman from +0.0232 to +0.7791 (SD 0.2906; fix in progress). On one seed, the finer pilot splits the 4:1 ellipse into two arcs, and `counts=` orientation can hinge on a single extreme gene such as `MALAT1` or `HBB`.

<details><summary>Fixed internal constants</summary>

**Mathematical invariants**

| Mechanism | Rule | Basis |
|---|---|---|
| Scale and shift | float64 centering + RMS normalization | Exact invariance to X → cX + b |
| Signal subspace | Self-consistent Kritchman–Nadler / Gavish–Donoho with Marchenko–Pastur edge check | Random-matrix noise bulk |
| Intrinsic dimension | TWO-NN Pareto MLE | Nearest-neighbor ratio law |
| Local bandwidth | Berry–Harlim plateau interpolation (α = d/(d+2), ≥ 0.75 d_max, d ≥ 0.5) | Minimax rate R^{4/(d+2)} n^{-2/(d+2)} |
| Local tangent ball | r² = 2(d + √(2d))ε | χ² mean + 1 SD |
| Static-null test | Jarque–Bera + radial χ² + 4th-order spherical U-statistic + local John sphericity (Kantorovich ceiling 1/(π(π−2)), quadrature h², √(2 ln n_v), q = 0.90) | Unimodal Gaussian & locally isotropic non-Gaussian null |
| Velocity calibration | Within-landmark SNR × Satterthwaite ambient-F × Bonferroni Haar-O(r) Dirichlet + potential-variance Stein shrinkage (alpha = 0.05/K) | Isotropic smoothed-noise null V = S xi |
| Persistent H¹ | Self-scaled 5-NN DTM Rips vs 2-D Gaussian null, B = 20K − 1, FWER ≤ 0.05 | Maximal H¹ noise bound |
| Cycle vs gradient | Core-restricted weighted Hodge energy comparison + signed circulation flip | Weighted Hodge decomposition |
| Transport scale | Liero–Mielke–Savaré δ = (1/π)√(2d/μ₁) | Transport-vs-growth length |
| Time smoothing | Spectral resolvent (I + L/μ₁)⁻¹ | Harmonic interpolation |
| Unrooted origin | Dyadic diffusion-tensor rank up to 1/(1−λ₂) (s_max ≤ 10, gap floor 1e-4) | Multi-scale developmental dimensionality |
| Tips | Integrated band-pass heat kernel [1/μ_{k_eff}, 1/μ₁] + 0-D Morse persistence; half-height (0.5) minimax root exclusion | Elder rule + minimax saddle convention |
| Forward committors | Snapshot: screened (killed-walk) Feynman–Kac Robin (γ = 1−λ₁) + Doob h-transform; time course: finite-time Chapman–Kolmogorov | Soft-absorbing killed-walk + exact finite-time TPT |
| Driver smoothing | Per-fate Silverman bandwidth h = 1.06 σ n^(-1/5), decision-zone weight that vanishes at a 50% top-2 fate gap | Kernel trend subtraction |
| OOD scoring | Leave-self-out conformal p-value | Exchangeability |
| Orientation test | Welch z-test + Spearman trend, Bonferroni over fates and tip splits | Calibrated trend, post-selection corrected |
| Diversity | Unbiased Rényi-2 collision entropy | No depth bias |

**Runtime and memory caps**

- Subsample caps: 16,384 for SVD / TWO-NN / static test; 1,024 reference × 256 center points for local John sphericity; 512 for the spherical U-statistic; exact all-landmark path for N ≤ 256.
- Landmarks: block-16 RPCholesky, 1,200 single-manifold cap; above 50,000 cells a 16,384-cell pool plus one residual enrichment pass, total cap 2,048 before per-component refinement.
- Time labels: continuous labels auto-binned to max(20, min(64, M // 6)).
- Spectra: sparse `eigsh` above 400 landmarks, dense `eigh` fallback; `ripser` cover capped at 300 landmarks.
- Bandwidth: asymmetric 512 × 4,096 pilot on a 96-point log grid (relative prominence 0.25), then a per-landmark 48-point log grid.
- Numerical guardrails: Tracy–Widom TW₁ 99% lower-edge quantile 2.0234; DTM k = 5; up to 3 cycles; Morse relative prominence 0.25; secondary peak span floor 0.05 (time-course and velocity potential); time-course smoothing steps 2 (canonical graph) or 4 (standalone); Anderson TI-Sinkhorn tolerance 1e-10 (max_iter 1,000, history 6, active support > 1e-12·max, TI gauge γ > 1e-10); stationary power iteration max_iter 5,000; dyadic origin horizon cap s_max = 10 (gap floor 1e-4).

</details>

## Citation

See [`CITATION.cff`](CITATION.cff), or use:

```bibtex
@software{tarashansky2026rheon,
  author  = {Tarashansky, Alexander},
  title   = {Rheon: Splicing-Free Manifold Flow, Pseudotime, and Cell-Fate Inference},
  version = {0.8.0},
  year    = {2026},
  url     = {https://github.com/openevidence/rheon}
}
```

## License

MIT License. Copyright (c) 2026 Alexander Tarashansky, OpenEvidence.
