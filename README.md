# Rheon (v0.7.0)

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](paper/RHEON.pdf)

**Zero-tuning-knob, splicing-free manifold flow, persistent-cohomology cycle detection, and non-equilibrium cell-fate inference at million-cell scale.**

https://github.com/user-attachments/assets/872b87db-5e7b-4820-9efb-927b95f4ef9e

*Rheon — A cell at a fork (4:37 explainer; [full 1080p60 master MP4](https://github.com/openevidence/rheon/releases/download/v0.3.0/RHEON_explainer_1080p60.mp4)).*

Rheon (Greek *rheo*, "to flow") infers pseudotime, cell-cycle phase, fate probabilities and velocity directly from any embedding, such as PCA, with no splicing data. One operator framework covers snapshots, multi-timepoint experiments with proliferation and apoptosis, and optional directional priors.

## Highlights

- **Knows when there is no trajectory.** On Gaussian, stretched-ellipsoid and separated-cluster nulls, Rheon abstains (0/852 false trajectories, plus 0/200 fresh-seed nulls); Scanpy DPT and Palantir report trajectories.
- **Finds cycles.** Pure-cycle phase alignment 0.983, vs 0.468 for DPT and 0.439 for Palantir.
- **Orients atlases without a root.** Whole-animal Hydra (22.7k cells) reaches +0.790 unrooted (vs +0.377 for DPT given a root), and held-out mouse gastrulation E7.5 reaches +0.843 unrooted (vs +0.831 for rooted DPT).
- **Million-cell scale.** 2M cells fit in 6.88 s on an H100 at 0.84 GB peak allocated VRAM (1M in 5.19 s), and new cells are placed with zero drift.

## How it works

1. **Mesoscopic geometry.** Scale-, shift- and rotation-invariant denoising picks the signal subspace and intrinsic dimension, then builds a landmark diffusion operator in O(NM) time.
2. **One calibrated abstention test.** Components with no cycle, flux, velocity or root are tested against a Gaussian null; if they pass, Rheon reports them as static.
3. **Cycles.** Persistent H¹ cohomology, checked against matched Gaussian null draws, detects loops and separates true cycles from convergent branches.
4. **Fates and time.** Unbalanced optimal transport links timepoints, multi-scale Morse persistence finds tips, and screened (killed-walk) Feynman–Kac committors with Doob h-transform normalization (finite-time on time courses) give fate probabilities and fate entropy.
5. **Drivers and transfer.** Switch genes are ranked near each branch point, and `transform()` places unseen cells without refitting.

## What's new in v0.7.0

- **Stable local bandwidths:** Berry–Harlim plateau interpolation removes microscopic jitter, lifting pure-circle recovery from 3/5 to 5/5 (20/24 on fresh circles vs 17/24) and cutting Gaussian static-null false positives from 2/852 to 0/852.
- **Multi-lineage fates without collapse:** Multi-scale heat-kernel tips and screened (killed-walk) Feynman–Kac committors raise bone marrow lineage recovery from 2 to 4 (CLP, DCs, Ery, Mono; monocyte AUROC 0.733 → 0.995) and mean terminal fate confidence from 0.540 to 0.775.
- **Sharper rooted ordering:** Fermat-2 Crane–Hodge pseudotime lifts six-atlas mean rooted Spearman from +0.778 to +0.800 (dentate gyrus +0.685 → +0.787; bone marrow +0.801 → +0.836).
- **Oriented cycles and convergent transport:** Core-restricted weighted Hodge aligns both CW and CCW directed cycles and rejects velocity-supervised convergent diamonds, while Anderson-accelerated TI-Sinkhorn converges on 4/4 longitudinal suites (up from 0/4) with scale-invariant velocity priors.
- **Tradeoffs:** Multi-scale unrooted origin picks the fork on a symmetric Y-tree (|ρ| 0.997 → 0.636), lowers bone marrow unrooted ρ (+0.794 → +0.731), and shifts dentate gyrus unrooted ρ (−0.678 → −0.038). Full details in [CHANGELOG.md](CHANGELOG.md).

| Benchmark | Metric | v0.6.1 | v0.7.0 |
|---|---|---:|---:|
| Gaussian static nulls (D = 1–50 / fresh blind) | False trajectories | 2 / 852 · 0 / 200 | 0 / 852 · 0 / 200 |
| Orientation nulls (potency + time) | False identifiable | 0 / 120 | 0 / 120 |
| Pure cycle across densities (N = 400–1,800) | Intact cycles | 3 / 5 | 5 / 5 |
| Directed cycle (CW & CCW velocity) | Mean alignment dot | −0.885 / +0.885 | +0.880 / +0.893 |
| Convergent diamond (velocity only) | Cycles / Spearman ρ | 1 / NaN | 0 / +0.998 |
| Velocity + time labels | Weight / scale Δg | 0.071 / 2.3e-4 | 0.991 / 6.8e-14 |
| Velocity-only curved arc (+V / −V) | Spearman ρ | +0.890 / −0.804 | +1.000 / −1.000 |
| Longitudinal Sinkhorn convergence | Converged suites | 0 / 4 | 4 / 4 |
| Bone marrow (5.8k, rooted) | Spearman ρ / lineages / tip p | +0.801 / 2 / 0.540 | +0.836 / 4 / 0.775 |
| Bone marrow (5.8k, rooted) | Monocyte AUROC | 0.733 | 0.995 |
| Paul15 (2.7k, rooted / unrooted) | Lineages / tip p / ur ρ | 2 / 0.532 / +0.568 | 3 / 0.767 / +0.619 |
| Dentate gyrus (2.9k, rooted / time) | Spearman ρ | +0.685 / +0.672 | +0.787 / +0.693 |
| Gastrulation erythroid (9.8k, unrooted) | 3-seed mean Spearman ρ | +0.287 | +0.959 |
| Pancreas (3.7k, rooted) | Spearman ρ | +0.938 | +0.945 |
| Hydra (22.7k, unrooted / rooted) | Spearman ρ | +0.801 / +0.810 | +0.790 / +0.792 |
| Gastrulation E7.5 (7.2k, holdout) | Unrooted / rooted ρ | +0.816 / +0.817 | +0.843 / +0.840 |
| Gastrulation full (89.3k, holdout) | Rooted / time ρ (LOTO) | +0.532 / +0.643 (pass) | +0.538 / +0.648 (pass) |

<details><summary>Additional v0.7.0 notes, synthetic rows and tradeoffs</summary>

- **Holdout datasets (evaluated once):** Moignard15 rooted ρ moves +0.134 → +0.116 (unrooted 3-seed mean +0.062 → +0.029; Scanpy DPT rooted +0.015). Unselected 2,000-HVG PCA-50 U2OS-FUCCI and H1-FUCCI datasets remain at 0 detected cycles (max H¹ ratio 1.26–1.31) in both versions; PBMC68k and Svensson controls report 0 false cycles.
- **Unrooted tradeoffs:** Multi-scale dyadic origin puts the root at the 3-way junction of a symmetric Y-tree (|ρ| 0.997 → 0.636), lifts a 5-arm asymmetric star (+0.140 → +0.994), keeps gastrulation erythroid at Blood progenitors 1 (+0.959 across 3 seeds), and shifts dentate gyrus unrooted ρ from −0.678 to −0.038 (and bone marrow unrooted from +0.794 to +0.731, picking Precursors instead of HSC_1).
- **Synthetic and cycle details:** Y-bifurcation fate correlation rises 0.821 → 0.898 (tip p 0.869 → 0.965); 5:1 asymmetric Y trunk bias is 0.0001; hierarchical 3-fate switch-gene AUROC stays 1.000 with uniform 1/3 root fates (by Doob h-transform); cycle-to-Y Spearman moves 0.961 → 0.963; separated 30-lineage component count moves 32 → 30; annulus-bridge and pure-cycle Jammalamadaka–Sarma circular correlations move 0.950 → 0.894 and 0.981 → 0.940; 310° arc false cycles remain 3/10.
- **Longitudinal and velocity details:** Degree-0 isolated `t_0` roots are preserved; gastrulation erythroid time-course terminals collapse from 4 duplicates to 1 (`Erythroid3`); `T = 16` and `T = 32` uneven-step chains converge cleanly. On a 1,200-landmark 3-timepoint chain, plan L1 error drops from 1.99–2.00 (44.9 s) to 4e-10–2.9e-7 (6.3 s). Velocity-prior calibration is invariant from 1e-200× to 1e200× scaling and returns 0.0 on inverted or i.i.d. random velocity.
- **Runtime and scale (H100 80 GB):** 200k / 1M / 2M cells fit in 3.34 s / 5.19 s / 6.88 s at 0.56 / 0.76 / 0.84 GB peak allocated VRAM (CPU/CUDA parity 1.55e-15 on bone marrow). Full gastrulation (89.3k) unrooted fit runs in 6.97 s (down from 7.96 s).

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

The archival tables and figure plates below were generated with `rheon-sc` v0.4.0 and not regenerated here; the comparison table above holds the fresh v0.6.1 → v0.7.0 measurements.

![Universal Topologies and Fates](docs/figures/fig1_topology_and_fates.png)

*Topologies, fates and switch drivers.*

### Static-null calibration

| Negative control | Scanpy DPT | Palantir | **Rheon** |
|---|---|---|---|
| Isotropic 50D Gaussian | trajectory | trajectory | **abstains** |
| 10:1 stretched 50D ellipsoid | trajectory | trajectory | **abstains** |
| 5 separated Gaussian clusters | trajectory | crash (inf) | **abstains** |
| Static cluster beside a real trajectory | orders static cells | orders static cells | **static part flagged** (TPR 1.000, FPR 0.000) |
| Flat 2-D disk / square / 3-D cube (non-Gaussian) | trajectory | trajectory | trajectory (0 false cycles) |
| Two overlapping Gaussians (bimodal) | trajectory | trajectory | trajectory (0 false cycles) |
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

Unrooted Paul15, bone marrow and Hydra are stable across 6/6 seeds. Negative unrooted values mean the wrong end was chosen as origin; see Limitations.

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

- **One Gaussian null for abstention.** Uniform solids (disk, square, cube), overlapping Gaussians and multi-cluster tissues such as PBMC are reported as trajectories, not abstained.
- **Unrooted orientation is heuristic.** Pancreas, dentate gyrus and full gastrulation need a root or `time_labels`. Without `time_labels`, a globally sign-inverted or pre-smoothed (e.g., kNN-averaged) noise velocity field appears locally coherent and can be certified as oriented.
- **Arcs and noisy cell cycles.** Nearly closed 330°–345° arcs can register as cycles at higher noise, while noisy biological cell cycles in PCA-50 may need cell-cycle gene selection or supervision.
- **Denoising needs a noise tail.** Pre-truncated all-signal embeddings (for example 8–10D) cannot separate signal from a missing noise bulk.
- **Seed and gene sensitivity.** On one seed, the finer pilot splits the 4:1 ellipse into two arcs, and `counts=` orientation can hinge on a single extreme gene such as `MALAT1` or `HBB`.

<details><summary>Fixed internal constants</summary>

**Mathematical invariants**

| Mechanism | Rule | Basis |
|---|---|---|
| Scale and shift | float64 centering + RMS normalization | Exact invariance to X → cX + b |
| Signal subspace | Self-consistent Kritchman–Nadler / Gavish–Donoho with Marchenko–Pastur edge check | Random-matrix noise bulk |
| Intrinsic dimension | TWO-NN Pareto MLE | Nearest-neighbor ratio law |
| Local bandwidth | Berry–Harlim plateau interpolation (α = d/(d+2), ≥ 0.75 d_max, d ≥ 0.5) | Minimax rate R^{4/(d+2)} n^{-2/(d+2)} |
| Local tangent ball | r² = 2(d + √(2d))ε | χ² mean + 1 SD |
| Static-null test | Jarque–Bera + radial χ² + 4th-order spherical U-statistic, Schwarz BIC | Unimodal Gaussian null |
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

- Subsample caps: 16,384 for SVD / TWO-NN / static test; 512 for the spherical U-statistic; exact all-landmark path for N ≤ 256.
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
  version = {0.7.0},
  year    = {2026},
  url     = {https://github.com/openevidence/rheon}
}
```

## License

MIT License. Copyright (c) 2026 Alexander Tarashansky, OpenEvidence.
