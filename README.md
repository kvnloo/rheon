# Rheon (v0.6.0)

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](paper/RHEON.pdf)

**Zero-tuning-knob, splicing-free manifold flow, persistent-cohomology cycle detection, and non-equilibrium cell-fate inference at million-cell scale.**

https://github.com/user-attachments/assets/872b87db-5e7b-4820-9efb-927b95f4ef9e

*Rheon — A cell at a fork (4:37 explainer; [full 1080p60 master MP4](https://github.com/openevidence/rheon/releases/download/v0.3.0/RHEON_explainer_1080p60.mp4)).*

Rheon (Greek *rheo*, "to flow") infers pseudotime, cell-cycle phase, fate probabilities and velocity directly from any embedding, such as PCA, with no splicing data. One operator framework covers snapshots, multi-timepoint experiments with proliferation and apoptosis, and optional directional priors.

## Highlights

- **Knows when there is no trajectory.** On Gaussian, stretched-ellipsoid and separated-cluster nulls, Rheon abstains (0/852 false trajectories); Scanpy DPT and Palantir report trajectories.
- **Finds cycles.** Pure-cycle phase alignment 0.983, vs 0.468 for DPT and 0.439 for Palantir.
- **Orients atlases without a root.** Whole-animal Hydra (22.7k cells) reaches +0.800..+0.807 unrooted, vs 0.283 for DPT given a root.
- **Million-cell scale.** 2M cells fit in 5.11 s on an H100 at 0.149 GB peak allocated VRAM, and new cells are placed with zero drift.

## How it works

1. **Mesoscopic geometry.** Scale-, shift- and rotation-invariant denoising picks the signal subspace and intrinsic dimension, then builds a landmark diffusion operator in O(NM) time.
2. **One calibrated abstention test.** Components with no cycle, flux, velocity or root are tested against a Gaussian null; if they pass, Rheon reports them as static.
3. **Cycles.** Persistent H¹ cohomology, checked against matched Gaussian null draws, detects loops and separates true cycles from convergent branches.
4. **Fates and time.** Unbalanced optimal transport links timepoints, Morse persistence finds tips, and Doob h-transform committors (finite-time on time courses) give fate probabilities and fate entropy.
5. **Drivers and transfer.** Switch genes are ranked near each branch point, and `transform()` places unseen cells without refitting.

## What's new in v0.6.0

- **Multi-lineage bandwidth:** on separated 1-D lineages in 50D, pilot bandwidth inflation drops from 473.3× and 862.5× to 0.17× and 0.26×.
- **Unbiased fate probabilities:** Doob h-transform committors replace clamped cores; on a hierarchical 3-fate tree, switch-gene AUROC rises from 0.0123 to 1.0000.
- **Exact finite-time transition paths** on longitudinal data, with continuous velocity-prior tilting.
- **Continuous Hodge pseudotime:** Dentate gyrus with time labels rises from +0.367 to +0.670, and Paul15 unrooted from +0.166..+0.180 to +0.572..+0.586.
- **Tradeoffs:** fate correlation against binary labels drops on some synthetic trees (Y-bifurcation 0.906 → 0.848), and small-atlas CPU fits slow down (bone marrow 1.19 → 5.97 s). Full notes in [CHANGELOG.md](CHANGELOG.md).

| Benchmark | Metric | v0.5.0 | v0.6.0 |
|---|---|---:|---:|
| Separated lineages in 50D (K = 50 / 200) | Pilot / local scale ratio | 473.3×, 862.5× / 487.5×, 417.2× | 0.17×, 0.26× / 0.40×, 0.47× |
| Hierarchical 3-fate tree (A, (B, C)) | Arm A clamped / switch AUROC | 98.0% / 0.0123 | 2.0% / 1.0000 |
| Hierarchical 3-fate tree root (by construction) | Root fate probabilities | [0.9529, 0.0235, 0.0235] | [0.3333, 0.3333, 0.3333] |
| 5:1 asymmetric Y-tree (2-terminal seeds) | Mean / max trunk bias | 0.0311 / 0.0701 (17/20) | 0.0002 / 0.0005 (18/20) |
| Synthetic switch-gene benchmark | AUROC / FP at q ≤ 0.05 | 1.0000 / 1 of 190 | 1.0000 / 0 of 190 |
| Gaussian static nulls (D = 1–50) | False trajectories | 0 / 852 | 0 / 852 |
| Aligned velocity + time labels (w = 0.000832) | Max growth-rate diff | 0.0 (ignored) | 5.73e-4 |
| Scale/permutation (N = 20,000, 1e-5×) | Scale diff / perm Spearman | 0.252 / 0.308 | 6.73e-14 / 0.999973 |
| Spiked Wishart (50 seeds, D = 20, r = 12) | Exact rank recovery | 37 / 50 | 48 / 50 |
| Dentate Gyrus (P12/P35, time labels) | Spearman ρ | +0.367 | +0.670 |
| Hydra 22.7k (3 seeds unrooted / rooted) | Spearman ρ | +0.758..+0.786 / +0.773 | +0.800..+0.807 / +0.805 |
| Paul15 (3 seeds unrooted / rooted) | Spearman ρ | +0.166..+0.180 / +0.469 | +0.572..+0.586 / +0.476 |
| Zebrafish 36.7k (5 seeds potency / rooted) | Spearman ρ | +0.857..+0.902 / +0.857 | +0.882..+0.910 / +0.910 |

<details><summary>Full v0.6.0 atlas rows, synthetic tradeoffs and runtime notes</summary>

- **Remaining biological atlases (CPU, 0 false cycles across all 7/7 atlases):** Dentate Gyrus rooted +0.712 → +0.600; Gastrulation Erythroid rooted +0.962 → +0.963, time +0.962 → +0.962, potency +0.960 → +0.961, unrooted ρ drops from +0.960 to -0.051..+0.134 (|ρ| ≤ 0.134 without supervision); Bone Marrow unrooted +0.759/+0.785/+0.695 → +0.779/+0.826/+0.532, rooted +0.813 → +0.796, potency +0.237 → +0.215 (certified true); Pancreas rooted +0.946 → +0.946, potency +0.954 → +0.951; Paul15 potency -0.131 → -0.573 (certified true); Zebrafish seed 4 splits into 2 components / 4 roots.
- **Synthetic tradeoffs:** Removing hard-clamped Gromov cores lowers linear Pearson fate correlation against binary ground-truth labels on Y-bifurcation (0.906 → 0.848), 5:1 Y (0.932 → 0.837), cycle-to-Y (0.892 → 0.850), switch-gene tree (0.918 → 0.869), and unbalanced rooted Y (0.930 → 0.871). The 4:1 ellipse benchmark splits into two acyclic arcs on seed 0 (Limitation 6); unrooted ρ shifts on 5:1 Y (0.999 → 0.901), switch-gene tree (0.997 → 0.910), rare-stem (-0.176 → 0.997), and sparse-dip (-0.863 → 0.977); disjoint-leap rooted fate correlation moves from 0.366 to 0.019 (time mode: ρ = 0.948, fate = 0.992, 2 roots / 3 terminals).
- **Longitudinal and funnel details:** On T = 12, 16, 32 chains both versions reach ρ = 0.9996–0.9999 (with Sinkhorn stopping before tolerance at 500 iterations in both versions); uneven time steps move from 0.9980 to 0.9982; aligned velocity changes pseudotime by 3.01e-6 while zero-velocity input gives 0.0 difference and inverted velocity stays w = 0.0. On the embedded 8-D-to-1-D funnel, Crane projection changes slope8/slope1 from 0.956/1.115 (ratio 0.857) to 0.527/0.614 (ratio 0.858). On the 1,512-case MP rank grid, mismatches change from 792 to 789.
- **Runtime and memory:** The 512 × 4,096 pilot increases CPU fit time on small/medium atlases (Bone Marrow 1.19 → 5.97 s, Dentate Gyrus 0.92 → 3.41 s, Erythroid 3.58 → 9.47 s, Zebrafish 8.54 → 16.63 s). On an H100 GPU, fitting 200k / 1M / 2M cells takes 3.23 s / 3.06 s / 5.11 s at 0.149 GB peak allocated VRAM (0.17 GB reserved).
- **Retained v0.5.0 defaults:** Rényi-2 collision entropy is retained for UMI counts (Chao–Wang–Jost showed depth Spearman correlations up to +0.476 across 12 regimes vs. |ρ| ≤ 0.167 for Rényi-2); persistent cohomology remains on ambient Euclidean distances (diffusion-distance Rips triggered false cycles on 6/96 anisotropic N = 400 Gaussians under the flat 2-D Euclidean null); non-stationary Pacorek–Schervish RPCholesky is deferred to keep O(1)-VRAM streaming without full-dataset k-NN.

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

The tables and figure plates below were generated with `rheon-sc` v0.4.0 and not regenerated for v0.6.0; the comparison table above holds the fresh v0.5.0 → v0.6.0 measurements.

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
- **Unrooted orientation is heuristic.** Pancreas, dentate gyrus and full gastrulation need a root or `time_labels`; without `time_labels`, a globally sign-inverted velocity field is not detected.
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
| Local bandwidth | Berry–Harlim scaling-dimension extremum | Gaussian scaling E[d²] = 2dε |
| Local tangent ball | r² = 2(d + √(2d))ε | χ² mean + 1 SD |
| Static-null test | Jarque–Bera + radial χ² + 4th-order spherical U-statistic, Schwarz BIC | Unimodal Gaussian null |
| Persistent H¹ | Self-scaled 5-NN DTM Rips vs 2-D Gaussian null, B = 20K − 1, FWER ≤ 0.05 | Maximal H¹ noise bound |
| Cycle vs gradient | Hodge energy comparison | Orthogonal Hodge decomposition |
| Transport scale | Liero–Mielke–Savaré δ = (1/π)√(2d/μ₁) | Transport-vs-growth length |
| Time smoothing | Spectral resolvent (I + L/μ₁)⁻¹ | Harmonic interpolation |
| Unrooted origin | Smoothed diffusion-tensor rank | Local developmental dimensionality |
| Tips | Heat kernel + 0-D Morse persistence | Elder rule |
| Forward committors | Snapshot: singleton tips + Doob h-transform; time course: finite-time Chapman–Kolmogorov | Exact finite-time transition-path theory |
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
- Numerical guardrails: Tracy–Widom TW₁ 99% lower-edge quantile 2.0234; DTM k = 5; up to 3 cycles; Morse relative prominence 0.25; Sinkhorn tolerance 1e-5 with log-domain fallback.

</details>

## Citation

See [`CITATION.cff`](CITATION.cff), or use:

```bibtex
@software{tarashansky2026rheon,
  author  = {Tarashansky, Alexander},
  title   = {Rheon: Splicing-Free Manifold Flow, Pseudotime, and Cell-Fate Inference},
  version = {0.6.0},
  year    = {2026},
  url     = {https://github.com/openevidence/rheon}
}
```

## License

MIT License. Copyright (c) 2026 Alexander Tarashansky, OpenEvidence.
