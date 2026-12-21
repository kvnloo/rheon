# Rheon (v0.9.0)

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](paper/RHEON.pdf)

**Zero-tuning-knob, splicing-free manifold flow, persistent-cohomology cycle detection, and non-equilibrium cell-fate inference at million-cell scale.**

https://github.com/user-attachments/assets/872b87db-5e7b-4820-9efb-927b95f4ef9e

*Rheon — A cell at a fork (4:37 explainer; [full 1080p60 master MP4](https://github.com/openevidence/rheon/releases/download/v0.3.0/RHEON_explainer_1080p60.mp4)).*

Rheon (Greek *rheo*, "to flow") infers pseudotime, cell-cycle phase, fate probabilities, and velocity directly from any embedding, such as PCA, with no splicing data. One operator framework covers snapshots, multi-timepoint experiments with proliferation and apoptosis, and optional directional priors.

## Two-output rooted contract (`root_distance_` vs. `pseudotime_`)

With identical unit spherical Gaussian noise and the exact earliest cell supplied, no test at 1% FPR separates a continuous 10-SD progression (oracle Spearman 0.949) from five overlapping ordered stages above 12% power at 500 cells (28% equal weights, 6%–8% at 60–250 cells).

Rheon therefore separates uncertified `root_distance_` from certified `pseudotime_`.

- **`root_distance_` (always returned when `root=` is given):** Crane–Varadhan manifold distance from the root, normalized to 0–1 on landmarks (Nyström-lifted cell values lie in 0–1; `None` when unrooted). It orders any rooted input with no claim of a continuous trajectory.
- **`pseudotime_` (certified process claim):** Returned only when Rheon's root-independent static-null test certifies non-isotropic manifold structure, and strictly `NaN` with a `UserWarning` pointing to `root_distance_` when it abstains.
- **`orientation_identifiable_`:** Model-level boolean indicating whether any component's directional orientation (`root=`, `time_labels=`, `velocity_prior=`, or verified raw `counts=`) passed calibration.

## Known issues (0.9.0)

- **Small-N discrete stage benchmarks:** Across the 10 small real open datasets (60–493 cells), truth has only 2–5 distinct stage labels and 9/10 are PCR-amplified Smart-seq2 counts. Six open sets abstain on `pseudotime_` (up from 5 in 0.8.1: `dyn_gold_dc_schlitzer`, 238 cells, moves 0.8957 → 0.0000 certified while keeping `root_distance_` 0.8917).
- **Collinear multi-cluster resolution:** At 500 cells (20-D mixtures), Rheon abstains on up to 3 round clusters in a row up to 7 noise SDs apart (at most 1/50). It currently certifies 5 clusters in a row at 3–7 noise SDs (21/50 round, 17/50 stretched at 3 SDs) and 3 stretched clusters at 5–7 SDs because the single-component test uses one 2-way split.
- **Cycles & small-N discs:** The cycle-closure test vetoes the true cycle `dyn_syn_dyntoy_cyclic_1` (cycles 1 → 0, rooted Spearman 0.9772 → 0.8641), while `dyntoy_cyclic_2` rises 0.8940 → 0.9042. Two Splatter sets still emit 1–2 false cycles (10-seed mean 2.80 ± 0.75), and noiseless 2-D uniform discs at N = 120 trigger 4/20 false cycles (down from 13/20 in 0.8.1; Gaussians 0/20).
- **Strict counts & Pearson positives:** `shannon_transcriptional_entropy` warns and returns `NaN` on binary or unrecoverable matrices; `embed_anndata` auto-discovers `layers['counts']`, `raw.X`, or `X` + `obs` totals without blind rounding. Under Pearson residuals, 11/12 real trajectories stay active while 2-stage `dyn_gold_nkt_engel` abstains (active under log1p).

## Highlights

- **Zero false trajectories on large-N nulls.** Gives 0/35 on static nulls, 0/4 on pure FACS (log1p, scaled, Pearson), 0/12 (0/60 across 5 seeds) on thinning, 0/15 on Poisson redraws, 0/10 on 20x rising-depth log1p (raw, float32 norm+log1p, or no counts), 0/5 on Petropoulos column shuffles, and 0/24 across 2k–300k structureless inputs.
- **Stronger open-suite ordering and fate coverage.** On the 38-dataset open suite, `root_distance_` reaches 0.7637 (cor_dist 0.5419; identical ranking to `pseudotime_` on all 32 certified sets), certified `pseudotime_` rises 0.6448 → 0.6747 (cor_dist 0.4786 → 0.5007), and multi-fate coverage jumps 13 → 21 of 38 (fate AUROC 0.7980 → 0.8366).
- **Calibrated conformal OOD and empty-latent safety.** Leave-self-out conformal `p_id` stays calibrated near nominal 5% (4.55% FPR and 0.9688 AUROC on Bone Marrow 1.5x OOD; 4.45% FPR and 0.6858 AUROC on 24 held-out cell classes). Zero-column `(N, 0)` latents return a cleanly abstained fit with a clear warning.
- **Million-cell scale.** 1M cells fit in 3.68 s and 2M cells in 5.57 s on an H100 at 0.2024 GB peak allocated VRAM; CPU 50k cells fit in 3.78 s; Bone Marrow CPU/CUDA parity is 5.82e-14.

## How it works

1. **Mesoscopic geometry.** Inverse truncated-Marchenko–Pastur denoising estimates the signal subspace and entrywise noise, builds a deterministic O(NM) uncovered-mass pivoted Cholesky landmark graph, and merges overlapping Čech tangent balls.
2. **Calibrated static-null abstention.** Components without a certified cycle, time-course flux, or calibrated velocity are tested via Gaussian BIC, spherical Student-t ECME (infimum `nu_min = 4.0` of the finite-fourth-moment regime nu > 4), Benjamini–Hochberg local John sphericity (Chacón–Duong–Wand bandwidth), and a streaming Poisson depth-null check.
3. **Cycles.** Persistent H¹ cohomology against matched Gaussian nulls (1% FWER) is verified by a quasi-Poisson cycle-closure likelihood ratio test to separate closed cycles from open arcs and convergent branches.
4. **Fates and time.** Unbalanced optimal transport links timepoints, variance-stabilized `sqrt` Nyquist Morse persistence finds tips, screened Feynman–Kac committors give fate probabilities, and Crane–Varadhan resolvent Hodge integration produces unit-speed `root_distance_` and certified `pseudotime_`.
5. **Drivers and transfer.** Switch genes are ranked near each branch point, verified raw or inverted integer counts calibrate outlier-immune Gini–Simpson potency, and `transform()` places unseen cells with zero drift.

## What's new in v0.9.0

- **Two-output contract, multi-landmark root masks, and `(N, 0)` safety:** Always returns `root_distance_` when `root=` is given while keeping abstained `pseudotime_` strictly `NaN` with a warning; fixes boolean-mask `root=` to use all covered landmarks canonically; exposes `orientation_identifiable_`; handles empty `(N, 0)` latents cleanly.
- **Canonical static null, Student-t ECME & exact counts:** Closes 3 of 4 prior fixed thresholds (q = 0.90, Wand–Jones 1.0, Morse 0.25; 2 open rows remain for v0.9.1: `n_ref = 2048` and half-max `d_thr = 0.5`), removes `counts=` sniffing via algebraic inversion, and zeros thinning, Pearson FACS, rising-depth, and column-shuffle nulls ([CHANGELOG.md](CHANGELOG.md)).

| Benchmark | Metric | v0.8.1 | Rheon v0.9.0 |
|---|---|---:|---:|
| Open suite 38 datasets: root distance (v0.8.1: certified pseudotime) | Mean Spearman / cor dist | 0.6448 / 0.4786 | 0.7637 / 0.5419 |
| Open suite 38 datasets: certified pseudotime (rooted / unrooted) | Mean signed Spearman | 0.6448 / 0.1213 | 0.6747 / 0.1601 |
| Open suite certified cor dist / fate AUROC / multi-fate count | Score / score / count | 0.4786 / 0.7980 / 13 | 0.5007 / 0.8366 / 21 |
| Open suite rooted abstentions & dc schlitzer certified Spearman | Count / Spearman | 5 / 0.8957 | 6 / 0.0000 |
| Synthetic cycles dyntoy cyclic 1 (cycles / sp) & cyclic 2 (circ corr) | Cyc / sp / circ corr | 1 / 0.9772 / 0.8940 | 0 / 0.8641 / 0.9042 |
| Open nulls: static / kNN-vel / Poisson (rs=s, rs=0) / FACS log1p | False trajectories | 0 / 0 / 0, 0 / 1 | 0 / 0 / 0, 0 / 0 |
| Pure FACS controls: scaled / Pearson-residual PCA | False trajectories (of 4) | 2 / 4 | 0 / 0 |
| Real-cell thinning (12 trials / 5-seed 60 trials) | False trajectories | 6 / 30 | 0 / 0 |
| Rising-depth 20x log1p (raw / norm-log1p f32 / no counts) & Pearson | False traj (of 10 each) | 10 / 10 / 10 / 0 | 0 / 0 / 0 / 0 |
| Shuffled time (10) / Petropoulos column-shuffled (5) / 20x depth-ramp | False calls | 0 / 5 / 0 | 0 / 0 / 0 |
| Structureless nulls N=120 (of 40) & 2k / 50k / 80k / 300k (of 6, rooted) | False trajectories | 13 / 0 / 0 / 0 / 0 | 4 / 0 / 0 / 0 / 0 |
| Structureless nulls N=120 (of 40) & 2k / 50k / 80k / 300k (of 6, unrooted) | False trajectories | 13 / 0 / 0 / 0 / 0 | 4 / 0 / 0 / 0 / 0 |
| Seed stability: 20 real sets (5 seeds) / 38 binary cycles (10 seeds) | Call-flip share | 0.0000 / 0.0263 | 0.0000 / 0.0000 |
| Marques oligodendrocyte (10 seeds) & non-cyclic cycles (10-seed mean) | Mean / max Δ / cycles | 0.8386 / 0.0000 / 5.60 | 0.8034 / 0.0000 / 2.80 |
| Role-swap pure Jurkat (A→B / B→A, nominal 5%) & root exchange (38) | Rej rate / mismatches | 0.0473 / 0.0411 / — | 0.0473 / 0.0399 / 0 |
| Bone Marrow 1.5x shifted OOD (4 splits: detect / FPR / AUROC) | Power / FPR / AUROC | 0.8409 / 0.0458 / 0.9656 | 0.8578 / 0.0455 / 0.9688 |
| 24 held-out cell classes (detect / @5% FPR / FPR / AUROC) | Power / @5% / FPR / AUROC | 0.1745 / 0.1877 / 0.0458 / 0.6753 | 0.1907 / 0.2096 / 0.0445 / 0.6858 |
| 5 dev bio atlases (rooted / unrooted) & Bone Marrow rooted | Mean / mean / BM | 0.8160 / -0.0191 / 0.8810 | 0.8380 / 0.1959 / 0.8304 |
| Open suite full eval wall time / VmHWM peak RSS | Seconds / MB | 280.5 / 3265.9 | 301.3 / 3235.0 |
| CPU 50-D arc scale (20k / 50k cells, 3-run mean) | Runtime (s) | 3.27 / 3.81 | 2.79 / 3.78 |
| H100 scale 200k / 1M / 2M (3-run mean; peak VRAM 0.2024 GB all) | Runtime (s) | 2.45 / 3.90 / 5.30 | 2.68 / 3.68 / 5.57 |

<details><summary>Collinear multi-cluster diagnostic grid (20-D mixtures, n = 60 to 500, 50 draws per cell)</summary>

*Diagnostic single-version sweep of collinear Gaussian clusters along 1 axis (measured in the 19,766-row Loop-1 sweep and verified across 19 cells on v0.9.0; counts are certified trajectories out of 50 draws).*

| Geometry (20-D collinear groups) | n = 60 (s = 1..7) | n = 500 (s <= 2) | n = 500 (s = 3) | n = 500 (s = 4) | n = 500 (s = 5) | n = 500 (s = 6) | n = 500 (s = 7) |
|---|---|---|---|---|---|---|---|
| Round k = 1, 2 | 0/50 | 0/50 | 0/50 | 0/50 | 0/50 | 0/50 | 0/50 |
| Round k = 3 | 0/50 | 0/50 | 0/50 | 0/50 | 1/50 | 0/50 | 0/50 |
| Round k = 5 | 0/50 | 0/50 | 21/50 | 50/50 | 50/50 | 50/50 | 50/50 |
| Stretched k = 2 | 0/50 | 0/50 | 0/50 | 0/50 | 0/50 | 0/50 | 16/50 |
| Stretched k = 3 | 0/50 | 0/50 | 0/50 | 0/50 | 12/50 | 48/50 | 50/50 |
| Stretched k = 5 | 0/50 | 0/50 | 17/50 | 50/50 | 50/50 | 50/50 | 50/50 |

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

pseudotime = model.pseudotime_   # certified (NaN if abstained)
root_dist  = model.root_distance_ # always returned when root= is given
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

The archival tables and figure plates below were generated with `rheon-sc` v0.4.0 and not regenerated here; the comparison table above holds the fresh v0.8.1 → v0.9.0 measurements.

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
| Overlapping bimodal Gaussians & synthetic 5-cluster clouds | trajectory | trajectory | **abstains** (9/9 & 40/40, 0 false cycles) |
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

Unrooted Paul15, bone marrow and Hydra are stable across 6/6 seeds (archival v0.4.0); v0.9.0 keeps exact landmark seed invariance (0/20 real-dataset flips across 5 seeds) and 0/38 binary cycle seed flips. Negative unrooted values mean the wrong end was chosen as origin.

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

- **Locally isotropic static null & collinear multi-clusters.** Uniform solids, heavy-tailed Pearson clouds, pure FACS controls, and 40/40 5-cluster spheres abstain cleanly, while anisotropic tissues (adult PBMC) and 5 collinear clusters at 3–7 noise SDs (500 cells; single-cut test) remain active.
- **Unrooted orientation is heuristic.** Pancreas, dentate gyrus, and full gastrulation still benefit from a root or `time_labels`. Ambient kNN-smoothed velocity noise is rejected (0/40), whereas strictly 1-D in-axis noise and globally sign-inverted smooth fields without `time_labels` remain indistinguishable from forward flow.
- **Cycles & small-N discs.** Open arcs up to 345° are rejected (0/20), while `dyn_syn_dyntoy_cyclic_1` is vetoed by the closure test, 2 bursty Splatter sets still emit 1–2 false cycles, and noiseless 2-D discs at N = 120 trigger 4/20 false cycles.
- **Denoising needs a noise tail & per-component scale.** Pre-truncated all-signal embeddings (e.g. 8–10D) lack a noise bulk, and stacking a small trajectory beside a 10x larger component with 7x larger noise can collapse global SVD rank (2 open fixed thresholds, `n_ref = 2048` and bandwidth half-max `d_thr = 0.5`, are targeted for v0.9.1 alongside per-component denoising).

<details><summary>Fixed internal constants</summary>

**Mathematical invariants**

| Mechanism | Rule | Basis |
|---|---|---|
| Scale and shift | float64 centering + RMS normalization | Exact invariance to X → cX + b |
| Signal subspace | Inverse truncated-Marchenko–Pastur / Gavish–Donoho denoising with entrywise `sigma_entry2` | Random-matrix noise bulk |
| Intrinsic dimension | TWO-NN Pareto MLE | Nearest-neighbor ratio law |
| Local bandwidth | Berry–Harlim smallest-scale plateau interpolation (`alpha = d/(d+2)`, half-max `d_thr = 0.5` — open row #2 for v0.9.1) + Čech ball-overlap merge | Minimax rate R^{4/(d+2)} n^{-2/(d+2)} |
| Local tangent ball | r² = 2(d + √(2d))ε | χ² mean + 1 SD |
| Static-null test | Jarque–Bera + radial χ² + 4th-order spherical U-statistic + nested spherical Student-t ECME (`nu_min = 4.0`, infimum of finite-fourth-moment regime nu > 4) + Benjamini–Hochberg (FDR <= 0.01) Chacón–Duong–Wand local John sphericity + streaming Poisson MP depth null | Unimodal Gaussian, heavy-tailed scale-mixture & depth-only compositional null |
| Velocity calibration | Within-landmark SNR × Satterthwaite ambient-F × Bonferroni Haar-O(r) Dirichlet + potential-variance Stein shrinkage (alpha = 0.05/K) | Isotropic smoothed-noise null V = S xi |
| Persistent H¹ | Self-scaled 5-NN DTM Rips vs 2-D Gaussian null (1% FWER, 100K − 1 draws) + quasi-Poisson cycle-closure GLRT | Maximal H¹ noise bound + closed-density continuity |
| Cycle vs gradient | Core-restricted weighted Hodge energy comparison + signed circulation flip | Weighted Hodge decomposition |
| Transport scale | Liero–Mielke–Savaré δ = (1/π)√(2d/μ₁) | Transport-vs-growth length |
| Time smoothing | Spectral resolvent (I + L/μ₁)⁻¹ | Harmonic interpolation |
| Unrooted origin | Switch-free Rayleigh diffusion origin | Multi-scale spectral centrality |
| Tips | Integrated band-pass heat kernel + variance-stabilized `sqrt` Nyquist excess-mass 0-D Morse persistence; half-height (0.5) minimax root exclusion | Elder rule + Nyquist noise floor |
| Pseudotime & root_distance_ | Crane–Weischedel–Wardetzky Varadhan resolvent at `t_gap = 1/(1−λ₁)` + Hodge arc-length integration | Laziness-invariant multi-path geodesic |
| Forward committors | Snapshot: screened Feynman–Kac Robin (`gamma = 1−λ₁`) + Doob h-transform; time course: finite-time Chapman–Kolmogorov | Soft-absorbing killed-walk + exact finite-time TPT |
| Driver smoothing | Per-fate Silverman bandwidth h = 1.06 σ n^(-1/5), decision-zone weight vanishing at a 50% top-2 fate gap | Kernel trend subtraction |
| OOD scoring | Leave-self-out conformal p-value (`max(z_cell - 1, 0)` on landmarks) | Exchangeability |
| Counts & diversity | Exact raw integer / verified algebraic `log1p` & library-size inversion (`16 * eps_dtype`) + equal-collision Gini–Simpson diversity | Outlier-immune, zero depth bias |

**Runtime and memory caps**

- Subsample caps: 16,384 for SVD / TWO-NN / static test; 1,024 reference × 256 center points for local John sphericity; 512 for the spherical U-statistic; exact all-landmark path for N ≤ 256.
- Landmarks: deterministic uncovered-mass pivoted Cholesky (2,048-point canonical reference grid — open row #1 for v0.9.1), 1,200 single-manifold cap; above 50,000 cells a 16,384-cell pool plus one residual enrichment pass, total cap 2,048 before per-component refinement.
- Time labels: continuous labels auto-binned to max(20, min(64, M // 6)).
- Spectra: sparse `eigsh` above 400 landmarks, dense `eigh` fallback; `ripser` cover capped at 300 landmarks.
- Numerical guardrails: Tracy–Widom TW₁ 99% lower-edge quantile 2.0234; DTM k = 5; up to 3 cycles; Anderson TI-Sinkhorn tolerance 1e-10 (max_iter 1,000, history 6); stationary power iteration max_iter 5,000; nested ECME `max_iter = 200`, `max_outer = 20`, `tol = 1e-6`.

</details>

## Citation

See [`CITATION.cff`](CITATION.cff), or use:

```bibtex
@software{tarashansky2026rheon,
  author  = {Tarashansky, Alexander},
  title   = {Rheon: Splicing-Free Manifold Flow, Pseudotime, and Cell-Fate Inference},
  version = {0.9.0},
  year    = {2026},
  url     = {https://github.com/openevidence/rheon}
}
```

## License

MIT License. Copyright (c) 2026 Alexander Tarashansky, OpenEvidence.
