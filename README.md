# Rheon (v0.9.2)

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

## Known issues (0.9.2)

- **Small-N discrete stage benchmarks:** Across the 10 small real open datasets (60–493 cells), truth has only 2–5 distinct stage labels and 9/10 are PCR-amplified Smart-seq2 counts. Six open sets abstain on `pseudotime_` (including `dyn_gold_dc_schlitzer`, 238 cells, which keeps `root_distance_` 0.892).
- **Collinear multi-cluster reach & bridge cost:** At 500 cells (20-D), round `k = 5` drops to 0/50 at 5–7 SDs and 8/50 at 4 SDs (24/50 at 3 SDs), while stretched ellipsoids at 4–7 SDs and bent rows (>= 60°) stay active. Straight rows of five 6-SD clusters with <= 30% transitional bridge cells abstain at 900 cells (0–1/10).
- **Structured multi-type 3x-thinning & Pearson positives:** Separated 4-type synthetic Poisson mixtures abstain 5/5 under 3x Pearson thinning (3/4 isolated `zhengmix4eq` types abstain; `b.cells` activates), while all 4 real PBMC mixtures merge into 1 component. Under Pearson residuals, 11/12 real trajectories stay active (`dyn_gold_nkt_engel` abstains; active under log1p).
- **Small-N 2-D uniform discs:** On the N <= 256 all-landmark path, noiseless 2-D uniform discs at N = 120 trigger 4/20 false cycles (Gaussians 0/20 at N = 120 and 0/24 across 2k–300k).
- **Counts provenance & finite-depth ratio bias:** Without `total_counts`, normalized inversion recovers counts up to per-cell GCD (within `16 * eps_dtype`). Weighted Gini–Simpson is a ratio of unbiased pair sums (exact at equal weights) with finite-depth bias on very low/skewed libraries (1/10 at L = 50–1,000, 50% dominance; 10/10 at L = 2–40, 87.5%).
- **Binarized PCA without `counts=`:** Binarized 0/1 rising-depth PCA without `counts=` curves on deep libraries (`pure_jurkat`, 11.8x deeper baseline UMI than `pure_cd19_b`); passing `counts=` warns and skips orientation.

## Highlights

- **Up to 3.1x faster with 0-bit pilot parity.** Certified pure-NumPy dyadic heat moments speed up H100 200k/1M/2M fits to 1.00 / 2.45 / 4.35 s (flat 0.1495 GB VRAM), CPU 20k/50k to 1.49 / 2.61 s, and full 38-dataset eval 420.1 → 333.4 s.
- **Stronger open & dev accuracy (cliffs cut 3 → 2).** Open-suite `root_distance_` rises 0.7637 → 0.7672 (cor dist 0.5419 → 0.5522; medoid 0.7551 → 0.7641), `pseudotime_` 0.6747 → 0.6787, `cyclic_2` JS 0.6738 → 0.7996, and `dev_bio_5` 0.8380 → 0.8397. Signed unrooted moves 0.2086 → 0.1760 from one arbitrary sign flip on `splatter_bifurc_1` (+0.9076 → -0.8366; other 37 sets +0.0133).
- **Zero false cycles, zero phase flips, zero large-N nulls.** Keeps 0.00 ± 0.00 non-cyclic false cycles over 10 seeds, cuts row-permutation `cyclic_phase_` sign reversals 9/24 → 0/24, and holds 0/35 static, 0/12 FACS, 0/90 crossed thinning, 0/15 Poisson, 0/10 rising-depth, 0/5 col-shuffle, and 0/24 2k–300k nulls.
- **Calibrated OOD & exact hardware parity.** Conformal `p_id` stays near nominal 5% (Bone Marrow 1.5x OOD 0.9676 AUROC, 4.35% FPR; 24 held-out cell classes 0.1963 detect / 0.2132 at 5% FPR, 4.46% FPR). Bone Marrow CPU/CUDA parity tightens to 2.20e-14.

## How it works

1. **Mesoscopic geometry.** Inverse truncated-Marchenko–Pastur denoising estimates the signal subspace and entrywise noise, builds a deterministic O(NM) uncovered-mass pivoted Cholesky landmark graph with dyadic heat-moment pilot and plateau Wishart bandwidths, and merges overlapping Čech tangent balls.
2. **Calibrated static-null abstention.** Components without a certified cycle, time-course flux, or calibrated velocity are tested via zero-diameter check, Gaussian BIC, spherical Student-t ECME (infimum `nu_min = 4.0` of nu > 4), BH local John sphericity with Gaussian-deconvolved multi-cut valleys, and a streaming Poisson depth-null check.
3. **Cycles.** Persistent H¹ cohomology against matched Gaussian nulls (1% FWER) is pulled back onto the motion graph, separated from exiting branches via Tarjan biconnected cocycle support and log-space Schwarz BIC Saint-Venant bimodality with H¹ preservation, canonically sign-anchored, and verified by pure-Poisson closure.
4. **Fates and time.** Unbalanced optimal transport links timepoints, variance-stabilized `sqrt` Nyquist Morse persistence finds tips with simultaneous sparse-neighbor repair, screened Feynman–Kac committors give fate probabilities, and spherical-variance Wiener Hodge Varadhan integration produces `root_distance_` and certified `pseudotime_`.
5. **Drivers and transfer.** Switch genes are ranked near each branch point, verified raw or inverted integer counts calibrate weighted Gini–Simpson potency, and `transform()` places unseen cells with zero drift.

## What's new in v0.9.2

- **Bit-exact dyadic heat-moment pilot:** Pure-NumPy `_berry_harlim_pilot` (0.0 bit diff vs. native) speeds up H100 200k/1M/2M fits 3.15x/1.79x/1.48x, CPU 20k/50k 2.80x/1.83x, and full 38-dataset evaluation 1.26x.
- **Open cliffs cut 3 → 2:** Plateau Wishart nonsingularity (`median(n_eff) >= d_hat + 2`) closes the half-maximum factor `0.5 * da[pk]`; Tarjan/BIC Saint-Venant bimodality replaces `core_mask 0.10` (29% less thick-exit leakage, `looping_1` unrooted 0.794 → 0.886), while its variance floor `var0 / m` remains open.
- **Wiener Hodge & canonical cycle phase:** Zero-constant `V_a = 1 - c_a^2` Hodge lifts open/medoid/rand5/dev accuracy (`uneven_star5` 5/5); grounded Laplacian & canonical rank cut `cyclic_phase_` permutation flips 9/24 → 0/24; `is_zero_diam` fixes constant-blob NaNs ([CHANGELOG.md](CHANGELOG.md); 2 open cliffs remain: `n_ref = 2048` and `var0 / m`).

| Benchmark | Metric | v0.9.1 | Rheon v0.9.2 |
|---|---|---:|---:|
| Open suite 38 datasets: root distance (Spearman / cor dist) | Mean Spearman / cor dist | 0.7637 / 0.5419 | 0.7672 / 0.5522 |
| Open suite 38 datasets: medoid & rand5 root distance (Spearman) | Medoid / rand5 | 0.7551 / 0.7389 | 0.7641 / 0.7450 |
| Open suite 38 datasets: certified pseudotime (rooted / unrooted / abs unr) | Mean Spearman | 0.6747 / 0.2086 / 0.4915 | 0.6787 / 0.1760 / 0.4967 |
| Open suite 38 datasets: medoid & rand5 certified pseudotime | Medoid / rand5 | 0.6455 / 0.6399 | 0.6539 / 0.6458 |
| Open suite certified cor dist / fate AUROC / multi-fate count | Score / score / count | 0.5007 / 0.8335 / 22 | 0.5096 / 0.8303 / 22 |
| Open suite rooted abstentions & dc schlitzer certified Spearman | Count / Spearman | 6 / 0.0000 | 6 / 0.0000 |
| Synthetic cycle dyntoy cyclic 1 (cyc / 10s / sp / align / JS / unr) | Cyc / 10s / sp / al / JS / ur | 1 / 10 / 0.8641 / 0.9409 / 0.7026 / 0.0000 | 1 / 10 / 0.8697 / 0.9396 / 0.7138 / 0.0000 |
| Synthetic cycle dyntoy cyclic 2 (phase align / Fisher-Lee / JS corr) | Align / FL / JS corr | 0.9320 / 0.8697 / 0.6738 | 0.9201 / 0.8459 / 0.7996 |
| Open nulls: static / kNN-vel / Poisson (rs=s, rs=0) / FACS log1p | False trajectories | 0 / 0 / 0, 0 / 0 | 0 / 0 / 0, 0 / 0 |
| Pure FACS controls: scaled / Pearson-residual PCA | False trajectories (of 4) | 0 / 0 | 0 / 0 |
| Real-cell thinning (12 / 5-seed 60 / crossed 90 trials) | False trajectories | 0 / 0 / 0 | 0 / 0 / 0 |
| Rising-depth 20x log1p (raw / norm-log1p f32 / no counts) & Pearson | False traj (of 10 each) | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| Shuffled time (10) / Petropoulos col-shuf (5) / 20x ramp / phase flips (24) | False calls / flips | 0 / 0 / 0 / 9 | 0 / 0 / 0 / 0 |
| Structureless nulls N=120 (of 40) & 2k / 50k / 80k / 300k (of 6, rooted) | False trajectories | 4 / 0 / 0 / 0 / 0 | 4 / 0 / 0 / 0 / 0 |
| Structureless nulls N=120 (of 40) & 2k / 50k / 80k / 300k (of 6, unrooted) | False trajectories | 4 / 0 / 0 / 0 / 0 | 4 / 0 / 0 / 0 / 0 |
| Collinear 20-D round k=5 (n=500, s=3 / s=4 / s=5 / s=6 / s=7, of 50) | False trajectories | 24 / 8 / 0 / 0 / 0 | 24 / 8 / 0 / 0 / 0 |
| Seed stability: 20 real sets (5 seeds) / 38 binary cycles (10 seeds) | Call-flip share | 0.0000 / 0.0000 | 0.0000 / 0.0000 |
| Marques oligodendrocyte (10 seeds) & non-cyclic cycles (10-seed mean) | Mean / max Δ / cycles | 0.8034 / 0.0000 / 0.00 | 0.7990 / 0.0000 / 0.00 |
| Role-swap pure Jurkat (A→B / B→A, nominal 5%) & root exchange (38) | Rej rate / mismatches | 0.0473 / 0.0399 / 0 | 0.0497 / 0.0393 / 0 |
| Bone Marrow 1.5x shifted OOD (4 splits: detect / FPR / AUROC) | Power / FPR / AUROC | 0.8578 / 0.0455 / 0.9688 | 0.8506 / 0.0435 / 0.9676 |
| 24 held-out cell classes (detect / @5% FPR / FPR / AUROC) | Power / @5% / FPR / AUROC | 0.1907 / 0.2096 / 0.0445 / 0.6858 | 0.1963 / 0.2132 / 0.0446 / 0.6829 |
| 5 dev bio atlases (rooted / unrooted) & Bone Marrow rooted | Mean / mean / BM | 0.8380 / 0.1960 / 0.8304 | 0.8397 / 0.1814 / 0.8475 |
| Open suite full eval wall time / VmHWM peak RSS | Seconds / MB | 420.1 / 5495.3 | 333.4 / 5522.6 |
| CPU 50-D arc scale (20k / 50k cells, 3-run mean) | Runtime (s) | 4.18 / 4.78 | 1.49 / 2.61 |
| H100 scale 200k / 1M / 2M (3-run mean; peak VRAM 0.1495 GB all) | Runtime (s) | 3.15 / 4.38 / 6.42 | 1.00 / 2.45 / 4.35 |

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

The archival tables and figure plates below were generated with `rheon-sc` v0.4.0 and not regenerated here; the comparison table above holds the fresh v0.9.1 → v0.9.2 measurements.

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

Unrooted Paul15, bone marrow and Hydra are stable across 6/6 seeds (archival v0.4.0); v0.9.2 keeps exact landmark seed invariance (0/20 real-dataset flips across 5 seeds) and 0/38 binary cycle seed flips. Negative unrooted values mean the wrong end was chosen as origin.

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

- **Locally isotropic static null & stretched collinear clusters.** Uniform solids, heavy-tailed Pearson clouds, pure FACS controls, 40/40 5-cluster spheres, and round 20-D `k = 5` collinear clusters at 5–7 noise SDs abstain cleanly (0/50), while anisotropic tissues (adult PBMC) and stretched collinear ellipsoids (`v = 1 + (s/2)^2/3`) at 4–7 SDs remain active.
- **Unrooted orientation & skewed low-depth counts.** Pancreas, dentate gyrus, and full gastrulation still benefit from a root or `time_labels`. Ambient kNN-smoothed velocity noise is rejected (0/40); weighted Gini–Simpson can show finite-depth ratio bias on very low/skewed libraries (`L = 2–40` with 87.5% single-gene dominance).
- **Small-N 2-D uniform discs.** Open arcs up to 345° and all open-suite non-cyclic trajectories emit 0 false cycles across 10 seeds, while noiseless 2-D uniform discs on the N <= 256 all-landmark path trigger 4/20 false cycles at N = 120.
- **Denoising needs a noise tail & per-component scale.** Pre-truncated all-signal embeddings (e.g. 8–10D) lack a noise bulk, and stacking a small trajectory beside a 10x larger noisy component can collapse global SVD rank (2 open fixed thresholds remain for v0.9.3: `n_ref = 2048` and cycle-core mixture floor `var0 / m`, down from 3 after removing the half-maximum factor `0.5 * da[pk]`).

<details><summary>Fixed internal constants</summary>

**Mathematical invariants**

| Mechanism | Rule | Basis |
|---|---|---|
| Scale and shift | float64 centering + RMS normalization | Exact invariance to X → cX + b |
| Signal subspace | Inverse truncated-Marchenko–Pastur / Gavish–Donoho denoising with entrywise `sigma_entry2` | Random-matrix noise bulk |
| Intrinsic dimension | TWO-NN Pareto MLE | Nearest-neighbor ratio law |
| Local bandwidth | Berry–Harlim exact analytic moments (`d_a = E_p[U]`, `d_a' = 0.5*Var_p(U) - d_a`, grid floor `q01/(8 ln M)`, dyadic pilot tile 1 MiB) + Elder-Rule plateau Wishart nonsingularity (`da >= 0.5`, `median(n_eff) >= d_hat + 2`, prominence 0.25, `still_bad` capped at `hi_global`) + Čech ball-overlap merge | Minimax rate & Wishart finite E[S^{-1}] |
| Local tangent ball | r² = 2(d + √(2d))ε | χ² mean + 1 SD |
| Static-null test | Jarque–Bera + radial χ² + 4th-order spherical U-statistic + nested spherical Student-t ECME (`nu_min = 4.0`, infimum of nu > 4) + Benjamini–Hochberg (FDR <= 0.01) Chacón–Duong–Wand local John sphericity with Gaussian-deconvolved transverse-tube KDE multi-cut + streaming Poisson MP depth null | Unimodal Gaussian, heavy-tailed scale-mixture, multi-cluster & depth-only null |
| Velocity calibration | Within-landmark SNR × Satterthwaite ambient-F × Bonferroni Haar-O(r) Dirichlet + potential-variance Stein shrinkage (alpha = 0.05/K) | Isotropic smoothed-noise null V = S xi |
| Persistent H¹ | Self-scaled 5-NN DTM Rips vs 2-D Gaussian null (1% FWER, 100K − 1 draws) pulled back onto `sparse_local_graph` + Tarjan biconnected cocycle & log-space Schwarz BIC Saint-Venant bimodal core (variance floor `var0 / m` — open row #2 for v0.9.3; EM budget 40, valley grid 129, min weight 1.5, min points 6, rank tie 1e-11, sign anchor 1e-9) + pure-Poisson trough test | Maximal H¹ noise bound + closed-density continuity |
| Cycle vs gradient | Core-restricted 1-D Riemannian (`w_e = 1 / ell_e`) Hodge energy comparison + unwrapped harmonic velocity | Weighted Hodge decomposition |
| Transport scale | Liero–Mielke–Savaré δ = (1/π)√(2d/μ₁) | Transport-vs-growth length |
| Time smoothing | Spectral resolvent (I + L/μ₁)⁻¹ | Harmonic interpolation |
| Unrooted origin | Switch-free Rayleigh diffusion origin | Multi-scale spectral centrality |
| Tips | Integrated band-pass heat kernel + variance-stabilized `sqrt` Nyquist excess-mass 0-D Morse persistence with simultaneous sparse-neighbor repair; half-height (0.5) minimax root exclusion | Elder rule + Nyquist noise floor |
| Pseudotime & root_distance_ | Crane–Weischedel–Wardetzky Varadhan resolvent at `t_gap = 1/(1−λ₁)` + spherical-variance Wiener (`V_a = 1 - c_a^2`) Hodge integration | Laziness-invariant multi-path geodesic |
| Forward committors | Snapshot: screened Feynman–Kac Robin (`gamma = 1−λ₁`) + Doob h-transform; time course: finite-time Chapman–Kolmogorov | Soft-absorbing killed-walk + exact finite-time TPT |
| Driver smoothing | Per-fate Silverman bandwidth h = 1.06 σ n^(-1/5), decision-zone weight vanishing at a 50% top-2 fate gap | Kernel trend subtraction |
| OOD scoring | Leave-self-out conformal p-value (`max(z_cell - 1, 0)` on landmarks) | Exchangeability |
| Counts & diversity | Exact raw integer / verified algebraic `log1p` & library-size inversion (`16 * eps_dtype`, up to per-cell GCD without `total_counts`) + weighted Gini–Simpson pair-ratio diversity | Outlier-immune, exact at equal weights |

**Runtime and memory caps**

- Subsample caps: 16,384 for SVD / TWO-NN / static test; 1,024 reference × 256 center points for local John sphericity; 512 for the spherical U-statistic; exact all-landmark path for N ≤ 256.
- Landmarks: deterministic uncovered-mass pivoted Cholesky (2,048-point canonical reference grid — open row #1 for v0.9.3), 1,200 single-manifold cap; above 50,000 cells a 16,384-cell pool plus one residual enrichment pass, total cap 2,048 before per-component refinement.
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
  version = {0.9.2},
  year    = {2026},
  url     = {https://github.com/openevidence/rheon}
}
```

## License

MIT License. Copyright (c) 2026 Alexander Tarashansky, OpenEvidence.