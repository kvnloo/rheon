# Rheon (v0.9.5)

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
- **`orientation_identifiable_`, `rank_branch_`, and `static_exit`:** Model and component diagnostics reporting directional calibration status, which Marchenko–Pastur rank path ran, and which static-null exit fired (`summary()` and `adata.uns['rheon']`).

## Known issues (0.9.5)

- **Small-N discrete stage benchmarks:** Across the 10 small real open datasets (60–493 cells), truth has only 2–5 distinct stage labels and 9/10 are PCR-amplified Smart-seq2 counts. Six open sets abstain on `pseudotime_` (including `dyn_gold_dc_schlitzer`, 238 cells, which keeps `root_distance_` 0.892).
- **Collinear multi-cluster reach & bridge cost:** At 500 cells (20-D), round `k = 5` drops to 0/50 at 5–7 SDs and 8/50 at 4 SDs (24/50 at 3 SDs), while stretched ellipsoids at 4–7 SDs and bent rows (>= 60°) stay active. Straight rows of five 6-SD clusters with <= 30% transitional bridge cells abstain at 900 cells (0–1/10).
- **Structured multi-type 3x-thinning & Pearson positives:** Separated 4-type synthetic Poisson mixtures abstain 5/5 under 3x Pearson thinning (3/4 isolated `zhengmix4eq` types abstain; `b.cells` activates), while all 4 real PBMC mixtures merge into 1 component. Under Pearson residuals, 11/12 real trajectories stay active (`dyn_gold_nkt_engel` abstains; active under log1p).
- **Small-N 2-D discs & near-closed arcs:** Noiseless 2-D discs trigger false cycles at small N (6–32% across 100 fresh draws at N = 100–350, 5% at N = 400, 1% at N = 500; Gaussians 0/20 at N = 120, 0/24 at 2k–300k, 0/6 Gamma at 65k/200k). Near-closed 335° arcs also trigger at small N (12/20 at N = 120, 19/20 at N = 60; 0/20 at N = 1,000; 345° arcs 1/20 at N = 1,000).
- **Counts provenance & finite-depth ratio bias:** Without `total_counts`, normalized inversion recovers counts up to per-cell GCD (within `16 * eps_dtype`). Weighted Gini–Simpson is a ratio of unbiased pair sums (exact at equal weights) with finite-depth bias on very low/skewed libraries (1/10 at L = 50–1,000, 50% dominance; 10/10 at L = 2–40, 87.5%).
- **Binarized PCA without `counts=` & far-field softmax:** Binarized 0/1 rising-depth PCA without `counts=` curves on deep libraries (`pure_jurkat`, 11.8x deeper than `pure_cd19_b`). Log-stabilized Nyström lifting maps remote points (`z_cell == 0`, 0/173,484 real cells) to their nearest in-component landmark while flagging them via `p_id`.

## Highlights

- **Same-component conditional Nyström lift.** Post-WFR component-conditional lifting eliminates static-root/finite-pseudotime contradictions across `fit()`, `transform()`, and `project_velocity_to_embedding()` on CPU and CUDA with zero single-component overhead while keeping `z_cell`/`p_id` and `argmax_lm` unmasked.
- **Lossless `write_h5ad`, NaN-safe drivers & single-pass COO counts.** `adata.write_h5ad` / `read_h5ad` round-trips across all 7 non-empty regimes, non-finite genes in `driver_genes()` no longer corrupt valid `q`-values or rank first, and non-row-sliceable sparse count/expression matrices (`coo_matrix`, `coo_array`, `dia`, `bsr`) convert once at `fit()` entry (CSR zero-copy).
- **Static-null cleanup & 2-D cycle-null reclassification (26 → 25).** Deletes 5 unreachable/subsumed static-null exits while retaining the fourth-order spherical-harmonic term (3 structural guards + 4 statistical exits), and reclassifies `d_null = min(dim_z, 2)` (exact for d = 1, supported by simulation for d >= 2).
- **Exact accuracy, null calibration & runtime parity.** Preserves 38/38 identical open-suite accuracy, all 5 dev bio atlases (0.8397), and identical null calibration across all 5 null classes, with CPU, GPU, and peak-memory figures unchanged within run-to-run spread.

## How it works

1. **Mesoscopic geometry.** Unconditional inverse truncated-Marchenko–Pastur denoising estimates the signal subspace and entrywise noise, builds a deterministic O(NM) uncovered-mass pivoted Cholesky landmark graph with dyadic heat-moment pilot and plateau Wishart bandwidths, and merges overlapping Čech tangent balls.
2. **Calibrated static-null abstention.** Components without a certified cycle, flux, or velocity pass 3 structural guards (empty, zero-diameter, degenerate size) and 4 statistical exits: MP isotropic noise, Gaussian BIC (with 4th-order spherical-harmonic term), Student-t ECME (`nu_min = 4.0`) + BH local John sphericity with multi-cut valleys, and streaming Poisson depth testing.
3. **Cycles.** Persistent H¹ cohomology against matched 2-D Gaussian nulls (1% FWER) pulls back onto the motion graph, separates exiting branches via Tarjan biconnected support and Chen–Tan bimodal core (EM 1e-10 tol, 2,000-step limit, exact cubic valley, H¹ check), anchors sign canonically, and tests pure-Poisson closure.
4. **Fates and time.** Exact single-linkage MST union and unbalanced optimal transport link timepoints, variance-stabilized `sqrt` Nyquist Morse persistence finds tips with sparse-neighbor repair, screened Feynman–Kac committors give fate probabilities, and spherical-variance Wiener Hodge Varadhan integration produces `root_distance_` and certified `pseudotime_`.
5. **Drivers and transfer.** NaN-safe switch genes are ranked near each branch point, verified raw or inverted integer counts calibrate weighted Gini–Simpson potency, and dtype-locked component-conditional `transform()` projects unseen cells with empirical density percentile `p_id`.

## What's new in v0.9.5

- **Same-component conditional Nyström lift:** Eliminates static-root/finite-pseudotime contradictions across `fit()`, `transform()`, and `project_velocity_to_embedding()` using post-WFR merged component labels, with zero overhead and exact bit-identity on single-component fits.
- **Lossless `write_h5ad`, NaN-safe `driver_genes()` & single-pass COO counts:** Fixes `adata.write_h5ad` across all 7 regimes (storing `adata.uns['rheon']['summary']['components']` as a component-keyed dict for HDF5 compatibility), isolates non-finite genes in `driver_genes()`, and converts non-row-sliceable sparse count/expression matrices once at `fit()` entry.
- **Static-null cleanup & fixed-constant transparency:** Deletes 5 unreachable/subsumed exits (retaining the fourth-order spherical-harmonic term, leaving 3 guards + 4 statistical exits) and reclassifies `d_null = min(dim_z, 2)` (exact for d = 1, supported by simulation for d >= 2), leaving 25 open sensitive points across the 58 audited rows ([CHANGELOG.md](CHANGELOG.md)).

| Benchmark | Metric | v0.9.4 | Rheon v0.9.5 |
|---|---|---:|---:|
| Open suite 38 datasets: root distance (Spearman / cor dist) | Mean Spearman / cor dist | 0.7672 / 0.5522 | 0.7672 / 0.5522 |
| Open suite 38 datasets: medoid & rand5 root distance (Spearman) | Medoid / rand5 | 0.7641 / 0.7450 | 0.7641 / 0.7450 |
| Open suite 38 datasets: certified pseudotime (rooted / unrooted / abs unr) | Mean Spearman | 0.6787 / 0.1760 / 0.4967 | 0.6787 / 0.1760 / 0.4967 |
| Open suite 38 datasets: medoid & rand5 certified pseudotime | Medoid / rand5 | 0.6539 / 0.6458 | 0.6539 / 0.6458 |
| Open suite certified cor dist / fate AUROC / multi-fate count | Score / score / count | 0.5096 / 0.8303 / 22 | 0.5096 / 0.8303 / 22 |
| Open suite rooted abstentions & dc schlitzer certified Spearman | Count / Spearman | 6 / 0.0000 | 6 / 0.0000 |
| Synthetic cycle dyntoy cyclic 1 (cyc / 10s / sp / align / JS / unr) | Cyc / 10s / sp / al / JS / ur | 1 / 10 / 0.8697 / 0.9396 / 0.7138 / 0.0000 | 1 / 10 / 0.8697 / 0.9396 / 0.7138 / 0.0000 |
| Synthetic cycle dyntoy cyclic 2 (phase align / Fisher-Lee / JS corr) | Align / FL / JS corr | 0.9201 / 0.8459 / 0.7996 | 0.9201 / 0.8459 / 0.7996 |
| Tied/duplicate MST, temporal-tie & transform lock (dup / sq / TV / Δ) | Count / cnt / TV / Δ | 0 / 0 / 0.0000 / 0.0 | 0 / 0 / 0.0000 / 0.0 |
| CPU nystrom lift reuse: 100k (ms / MB Δ) & wide 50k (ms / MB Δ) | Time / VmHWM Δ | 575.7 / 123.7 & 770.8 / 252.2 | 595.6 / 123.7 & 780.5 / 252.0 |
| Open nulls: static / kNN-vel / Poisson (rs=s, rs=0) / FACS log1p | False trajectories | 0 / 0 / 0, 0 / 0 | 0 / 0 / 0, 0 / 0 |
| Pure FACS controls: scaled / Pearson-residual PCA | False trajectories (of 4) | 0 / 0 | 0 / 0 |
| Real-cell thinning (12 / 5-seed 60 / crossed 90 trials) | False trajectories | 0 / 0 / 0 | 0 / 0 / 0 |
| Rising-depth 20x log1p (raw / norm-log1p f32 / no counts) & Pearson | False traj (of 10 each) | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| Shuffled time (10) / Petropoulos col-shuf (5) / 20x ramp / phase flips (24) | False calls / flips | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| Structureless nulls N=120 (of 40) & 2k / 50k / 80k / 300k (of 6, rooted) | False trajectories | 4 / 0 / 0 / 0 / 0 | 4 / 0 / 0 / 0 / 0 |
| Structureless nulls N=120 (of 40) & 2k / 50k / 80k / 300k (of 6, unrooted) | False trajectories | 4 / 0 / 0 / 0 / 0 | 4 / 0 / 0 / 0 / 0 |
| Skewed 100-D Gamma(0.5) 65k & 200k (rooted / unrooted, of 3 each) | False trajectories | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| Collinear 20-D round k=5 (n=500, s=3 / s=4 / s=5 / s=6 / s=7, of 50) | False trajectories | 24 / 8 / 0 / 0 / 0 | 24 / 8 / 0 / 0 / 0 |
| Seed stability: 20 real sets (5 seeds) / 38 binary cycles (10 seeds) | Call-flip share | 0.0000 / 0.0000 | 0.0000 / 0.0000 |
| Marques oligodendrocyte (10 seeds) & non-cyclic cycles (10-seed mean) | Mean / max Δ / cycles | 0.7989 / 0.0000 / 0.00 | 0.7989 / 0.0000 / 0.00 |
| Role-swap pure Jurkat (A→B / B→A, nominal 5%) & root exchange (38) | Rej rate / mismatches | 0.0497 / 0.0393 / 0 | 0.0497 / 0.0393 / 0 |
| Bone Marrow 1.5x shifted OOD (4 splits: detect / FPR / AUROC) | Power / FPR / AUROC | 0.8506 / 0.0435 / 0.9676 | 0.8506 / 0.0435 / 0.9676 |
| 24 held-out cell classes (detect / @5% FPR / FPR / AUROC) | Power / @5% / FPR / AUROC | 0.1982 / 0.2150 / 0.0448 / 0.6860 | 0.1982 / 0.2150 / 0.0448 / 0.6860 |
| 5 dev bio atlases (rooted / unrooted) & Bone Marrow rooted | Mean / mean / BM | 0.8397 / 0.1814 / 0.8475 | 0.8397 / 0.1814 / 0.8475 |
| Open suite full eval wall time / VmHWM peak RSS (3-run mean) | Seconds / MB | 331.2 / 5508.0 | 335.9 / 5531.8 |
| CPU 50-D arc scale (20k / 50k cells, 3-run mean) | Runtime (s) | 1.46 / 2.44 | 1.44 / 2.46 |
| H100 scale 200k / 1M / 2M (5-run mean; peak VRAM 0.1605 GB all) | Runtime (s) | 1.16 / 2.51 / 4.55 | 1.15 / 2.52 / 4.60 |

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

pred = model.transform(X_unseen)  # zero-drift out-of-sample inference + empirical density percentile p_id
drivers = model.driver_genes(expr_matrix, gene_names=var_names, top_n=20)

# Drop-in AnnData API
adata, model = embed_anndata(adata, use_rep="X_pca", embedding_key="X_umap")  # pass counts_layer="counts" to use raw-count entropy
```

## Benchmarks

The archival tables and figure plates below were generated with `rheon-sc` v0.4.0 and not regenerated here; the comparison table above holds the fresh v0.9.4 → v0.9.5 measurements.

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

Unrooted Paul15, bone marrow and Hydra are stable across 6/6 seeds (archival v0.4.0); v0.9.5 keeps exact landmark seed invariance (0/20 real-dataset flips across 5 seeds) and 0/38 binary cycle seed flips. Negative unrooted values mean the wrong end was chosen as origin.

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

- **Locally isotropic static null & stretched collinear clusters.** Uniform solids, heavy-tailed Pearson clouds, pure FACS controls, 40/40 5-cluster spheres, skewed 100-D Gamma clouds, and round 20-D `k = 5` collinear clusters at 5–7 noise SDs abstain cleanly (0/50), while anisotropic tissues (adult PBMC) and stretched collinear ellipsoids (`v = 1 + (s/2)^2/3`) at 4–7 SDs remain active.
- **Unrooted orientation & skewed low-depth counts.** Pancreas, dentate gyrus, and full gastrulation still benefit from a root or `time_labels`. Ambient kNN-smoothed velocity noise is rejected (0/40); weighted Gini–Simpson can show finite-depth ratio bias on very low/skewed libraries (`L = 2–40` with 87.5% single-gene dominance).
- **Small-N 2-D discs & near-closed arcs.** Open arcs up to 335° at N = 1,000 (0/20; 345° arcs 1/20 at N = 1,000) and all open-suite non-cyclic trajectories emit 0 false cycles across 10 seeds, while small-N 2-D discs (6–32% at N = 100–350, 5% at N = 400, 1% at N = 500) and small-N 335° arcs (12/20 at N = 120, 19/20 at N = 60) can trigger false cycles.
- **Denoising tail & audited internal constants.** Pre-truncated all-signal inputs (8–10D) lack a noise bulk, and stacking a small path beside a 10x larger noisy component can collapse global SVD rank. Across 58 audited internal constants (0.5x/1x/2x sweep plus noisy-timecourse checks on the 5% filters), 25 sensitive points stay open (31 flat, 2 derived/simulation-supported).

<details>
<summary>Fixed internal constants</summary>

Rheon exposes zero tuning knobs in its public API. The principal fixed internal operating points and hardware caps are summarized below:

**Statistical laws and derived thresholds**

| Stage | Formulation | Basis |
|---|---|---|
| Denoising | Unconditional inverse truncated-Marchenko–Pastur fixed point + Gavish–Donoho optimal singular-value threshold + Tracy–Widom β = 1 edge (`α = 0.01`, quantile 2.0234) | Random-matrix theory |
| Static null | 3 structural domain guards + 4 statistical exits: MP isotropic noise, Schwarz BIC Gaussian (`k ln N`, including 4th-order spherical-harmonic U-statistic) + Student-t ECME (`nu_min = 4.0`, infimum of finite fourth moment `nu > 4`; 20 outer / up to 200 inner steps, tol 1e-6) + Chacón–Duong–Wand Hessian AMISE + BH FDR (`α = 0.01`) + Gaussian-deconvolved multi-cut valleys + streaming Poisson MP check (count-coupling level 0.001) | Nonparametric density & RMT |
| Persistent H¹ | Self-scaled 5-NN DTM Rips vs 2-D Gaussian null (`d_null = min(dim_z, 2)`, exact for d = 1 and supported by simulation for d >= 2; 1% FWER, 100K − 1 draws, up to 3 cycles) pulled back onto `sparse_local_graph` + Tarjan biconnected cocycle & Chen–Tan (2009) penalized Saint-Venant bimodal core (`a_m = 1/m`, EM to 1e-10 tol with 2,000-step safety limit, exact cubic valley tol 1e-9, H¹ preservation, canonical sign) + pure-Poisson trough test | Persistent cohomology & Chen–Tan (2009) |
| Terminal peaks & fates | Variance-stabilized `sqrt` Nyquist excess-mass Morse persistence (Bonferroni `α = 0.05`) + screened Feynman–Kac committors (`t_gap = 1/(1−λ₁)`) | Excess-mass & potential theory |
| Pseudotime & `root_distance_` | Crane–Weischedel–Wardetzky Varadhan resolvent at `t_gap = 1/(1−λ₁)` + spherical-variance Wiener (`V_a = 1 - c_a^2`) Hodge integration | Heat-method geodesics |
| OOD calibration | Empirical leave-self-kernel-out density percentile (fitted landmarks & bandwidths held fixed; `α = 0.05`) | Empirical split-FPR calibration (not a refit finite-sample conformal guarantee) |

**Principal fixed operating points (25 open empirically sensitive constants across 58 audited rows tracked for v0.9.6)**

| Stage | Operating point |
|---|---|
| Local bandwidth & tangent balls | `da >= 0.5` floor, plateau prominence 0.25, `0.5 * sigma_mp2` floor, 16x bandwidth search window, `q01/(8 ln M)` grid floor, `still_bad` capped at `hi_global`, Wishart `median(n_eff) >= d_hat + 2`, tangent ball `2*(d + sqrt(2*d))*eps`, dyadic pilot tile 1 MiB |
| Landmark covering & megascale | `n_ref = min(n_p, 2048)` density subsample, stop rule (0.05 relative / 1e-3 min / 1e-2 floor; check cadence 64/32/1.25x), megascale enrichment (`1 - exp(-4.0)` uncovered threshold, `max(32, int(0.0005 * N))` population floor) |
| Graph, static null & transport | `2.0 * r2` operator support, local-sphericity probe validity (`max(d+2, 10)`, 0.5 bias floors), `K_sym >= exp(-2.0)` timecourse adjacency, bridge bandwidth divisor, `Kc > 1e-4` velocity gate, `eps_ent = 2.0 * eps_bar`, ±6 tilt clip, `0.10 * min(m_i, m_j)` cross-flow merge, time-label binning `max(20, min(64, M // 6))`, Sinkhorn tol 1e-10 / 1,000 steps / Anderson history 6 |
| Tips, cycles, velocity & drivers | `3.0 * sqrt(eps_a + eps_b)` tip-merge distance, `0.05 * rho_max` / `0.05 * span_v` prominence filters, Rayleigh origin + 0.5 half-height root rule, stationary power-iter limit 5,000, velocity level `0.05/K`, driver-gene decision-zone envelope (`(4q(1-q))^2`, `clip(1-2*gap)^2`, Silverman 1.06), cycle curve smoothing (2x 0.25) & tube radius (`chi.ppf(0.995)`), cycle-core min weight 1.5 / min points 6 |

**Hardware / memory budgets**

| Cap | Value |
|---|---|
| Landmark budgets | Exact all-cell mode for `N <= 256`; streaming pivoted Cholesky caps 1,200 (overall), 768 / 512 (megascale Stage 1 / Stage 2), 2,048 (`n_ref` density subsample), 16,384 streaming pool / SVD / TWO-NN / static-test subsample |
| Sparse eigensolvers | Unified dense-vs-sparse `eigsh` threshold `_DENSE_EIGH_MAX = 400` landmarks (`geometry.py`, `model.py`, `transport.py`, `tpt.py`) |
| Cycle filtration sub-landmarks | `<= 300` landmarks per component for O(M³) Ripser filtration |
| Local sphericity probes | 256 stratified probe centers, 512-point 4th-order spherical U-statistic, 1,024 sphericity reference points, 256 max sub-landmarks for static-null probe |

</details>

## Citation

See [CITATION.cff](CITATION.cff), or use:

```bibtex
@software{tarashansky2026rheon,
  author  = {Tarashansky, Alexander},
  title   = {Rheon: Splicing-Free Manifold Flow, Pseudotime, and Cell-Fate Inference},
  version = {0.9.5},
  year    = {2026},
  url     = {https://github.com/openevidence/rheon}
}
```

## License

MIT License. Copyright (c) 2026 Alexander Tarashansky, OpenEvidence.
