# Rheon (v0.9.7)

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

## Known issues (0.9.7)

- **Small-N discrete stage benchmarks:** Across the 10 small real open datasets (60–493 cells), truth has only 2–5 distinct stage labels and 9/10 are PCR-amplified Smart-seq2 counts. Six open sets abstain on `pseudotime_` (including `dyn_gold_dc_schlitzer`, 238 cells, which keeps `root_distance_` 0.892).
- **Collinear multi-cluster reach & bridge cost:** At 500 cells (20-D), round `k = 5` drops to 0/50 at 5–7 SDs and 8/50 at 4 SDs (24/50 at 3 SDs), while stretched ellipsoids at 4–7 SDs and bent rows (>= 60°) stay active. Straight rows of five 6-SD clusters with <= 30% transitional bridge cells abstain at 900 cells (0–1/10).
- **Structured multi-type 3x-thinning & Pearson positives:** Separated 4-type synthetic Poisson mixtures abstain 5/5 under 3x Pearson thinning (3/4 isolated `zhengmix4eq` types abstain; `b.cells` activates), while all 4 real PBMC mixtures merge into 1 component. Under Pearson residuals, 11/12 real trajectories stay active (`dyn_gold_nkt_engel` abstains; active under log1p).
- **Small-N arcs & non-circular loops:** Uniform 2-D discs give 0/40 false cycles at N = 120 and 0/700 at N = 100–400 (1/2,520 fresh flat sheets; 0/24 at 2k–300k; 0/6 Gamma), while edge-dense sheets still trigger (39/300 linear, 219/300 quadratic). 335° open arcs still close at N = 120 (12/20; 0/20 at N = 1,000), and small non-circular loops score 234/320 (239 in v0.9.6; fresh 1,045/1,440).
- **Counts provenance & explicit diversity prior:** Without `total_counts`, normalized inversion recovers counts up to per-cell GCD (`16 * eps_dtype`). `counts=` drives depth-null abstention only; explicit `potency_prior=rheon.shannon_transcriptional_entropy(counts)` keeps the old -0.0042 open-suite average and 20/20 false orientations on extreme low-depth ramps (`L = 2–40`, 87.5% dominance).
- **Binarized PCA without `counts=` & far-field softmax:** Binary 0/1 `counts=` rejects 20x–100x rising-depth nulls (0/10 each; near-all-1 redraws can still leave residual calls); without `counts=`, binarized PCA curves on deep libraries (`pure_jurkat`, 11.8x deeper than `pure_cd19_b`). Remote points (`z_cell == 0`, 0/173,484 real cells) map to nearest landmarks and flag `p_id`.

## Highlights

- **Counts strictly for depth-null protection (+18 pp unrooted with counts; 0/10 false orientation).** Passing `counts=` no longer auto-orients unrooted trajectories, eliminating false orientation certifications on skewed/low-depth ramps (10/10 → 0/10) and lifting unrooted `open_38` with counts from -0.0042 to +0.1760 while keeping full Poisson & binary 0/1 depth abstention.
- **Grenander LCM interior-void test (0/700 discs & -29% edge-dense FPs).** Replaces the three `v0.9.6` interior-void operating points with the Star-Cone Least Concave Majorant CDF (`n^2` multiplicity bound), dropping 700 small-N discs 1/700 → 0/700 (1/2,520 fresh sheets) and linear edge-dense sheets 55/300 → 39/300 with 40/40 20-D rings.
- **Exact 1-SD heat-kernel tip merge, expected-displacement bridge & PR #18 sparse support.** Replaces the 3x tip-merge factor with exact 1-SD width `sqrt(2*(eps_a+eps_b))` (closing 1 sensitive row, 25 → 24), replaces `eps_bridge`'s `+sqrt(2d)` with `2*d` (+0.32 pp Trapnell, +0.85 pp Denyer; -1.14 pp Loh), and adds universal sparse-format support.
- **Full test, accuracy & runtime parity.** 201/201 full CPU+CUDA tests and 171/171 minimal-install tests pass with identical `open_38` & `dev_bio_5` accuracy, unchanged null false-call counts across all 5 null classes, runtime and peak-memory parity across CPU lift, CPU 20k/50k, and H100 200k/1M/2M, and two disclosed accepted trades (loops 239 → 234/320, Loh TC 0.8510 → 0.8396).

## How it works

1. **Mesoscopic geometry.** Unconditional inverse truncated-Marchenko–Pastur denoising estimates the signal subspace and entrywise noise, builds a deterministic O(NM) uncovered-mass pivoted Cholesky landmark graph in canonical coordinate order with dyadic heat-moment pilot and plateau Wishart bandwidths, and merges overlapping Čech tangent balls.
2. **Calibrated static-null abstention.** Components without a certified cycle, flux, or velocity pass 3 structural guards (empty, zero-diameter, degenerate size) and 3 orthogonal statistical exits: Gaussian BIC (with 4th-order spherical-harmonic term), Student-t ECME (`nu_min = 4.0`) + BH local John sphericity with multi-cut valleys, and streaming Poisson / Bernoulli-saturation depth testing.
3. **Cycles.** Self-scaled 5-NN DTM Rips H¹ cohomology against matched 2-D Gaussian nulls (1% FWER) pulls back onto the motion graph, separates exiting branches via Tarjan biconnected support and Chen–Tan bimodal core, verifies longitudinal closure and star-cone Grenander LCM transverse interior void, anchors sign canonically, and tests pure-Poisson closure.
4. **Fates and time.** Exact single-linkage MST union, unbalanced optimal transport, and leakage-adaptive BIC root/sink filtering link timepoints, variance-stabilized `sqrt` Nyquist Morse persistence with exact 1-SD kernel separation finds tips, screened Feynman–Kac committors give fate probabilities, and Wiener Hodge Varadhan integration produces `root_distance_` and certified `pseudotime_`.
5. **Drivers and transfer.** NaN-safe switch genes are ranked near each branch point, `counts=` guards against Poisson and binary 0/1 depth artifacts (`rheon.shannon_transcriptional_entropy(counts)` is available for explicit `potency_prior=`), and dtype-locked component-conditional `transform()` projects unseen cells with empirical density percentile `p_id`.

## What's new in v0.9.7

- **Counts depth-null contract & top-level entropy export:** `counts=` drives compositional depth-null abstention only (`counts`-only false orientations 10/10 → 0/10; unrooted `open_38` with counts -0.0042 → +0.1760; pass `potency_prior=rheon.shannon_transcriptional_entropy(counts)` explicitly for diversity orientation).
- **Grenander LCM interior-void test & exact 1-SD tip separation:** Replaces the three `v0.9.6` interior-void constants with a conservative `n^2`-multiplicity Grenander LCM test and replaces the 3x tip-merge factor with exact 1-SD width `sqrt(2*(eps_a+eps_b))`, dropping 700 small-N discs 1/700 → 0/700 and linear edge-dense sheets 55/300 → 39/300 (loops 239 → 234 / 320; fresh 1,045/1,440).
- **Expected-displacement bridge, PR #18 sparse formats & 25 → 24 open constants:** Expected `2*d` bridge denominator (Trapnell +0.32 pp, Denyer +0.85 pp; Loh -1.14 pp), universal sparse-matrix normalization (`COO`/`DOK`/`LIL`/`DIA`/`BSR`, PR #18), 25 → 24 open sensitive constants (`0.5*sigma_mp2` & `n^2` kept open), and runtime parity ([CHANGELOG.md](CHANGELOG.md)).

| Benchmark | Metric | v0.9.6 | Rheon v0.9.7 |
|---|---|---:|---:|
| Open suite 38 datasets: root distance (Spearman / cor dist) | Mean Spearman / cor dist | 0.7672 / 0.5522 | 0.7672 / 0.5522 |
| Open suite 38 datasets: medoid & rand5 root distance (Spearman) | Medoid / rand5 | 0.7641 / 0.7450 | 0.7641 / 0.7450 |
| Open suite 38 datasets: certified pseudotime (rooted / unrooted / abs unr) | Mean Spearman | 0.6787 / 0.1760 / 0.4967 | 0.6787 / 0.1760 / 0.4967 |
| Unrooted open_38 with counts & 10 synthetic depth-ramp false orient | Mean Spearman / FPs | -0.0042 / 10 | 0.1760 / 0 |
| Open suite 38 datasets: medoid & rand5 certified pseudotime | Medoid / rand5 | 0.6539 / 0.6458 | 0.6539 / 0.6458 |
| Open suite certified cor dist / fate AUROC / multi-fate count | Score / score / count | 0.5096 / 0.8303 / 22 | 0.5096 / 0.8303 / 22 |
| Open suite rooted abstentions & dc schlitzer certified Spearman | Count / Spearman | 6 / 0.0000 | 6 / 0.0000 |
| Synthetic cycle dyntoy cyclic 1 (cyc / 10s / sp / align / JS / unr) | Cyc / 10s / sp / al / JS / ur | 1 / 10 / 0.8697 / 0.9396 / 0.7138 / 0.0000 | 1 / 10 / 0.8697 / 0.9396 / 0.7138 / 0.0000 |
| Synthetic cycle dyntoy cyclic 2 (phase align / Fisher-Lee / JS corr) | Align / FL / JS corr | 0.9201 / 0.8459 / 0.7996 | 0.9201 / 0.8459 / 0.7996 |
| Small-N 2-D discs (700, N=100–400), 20-D rings (40) & small loops (320) | Discs / rings / loops | 1 / 40 / 239 | 0 / 40 / 234 |
| Real time-course bridge parity: Loh / Trapnell / Denyer (stage labels) | Spearman | 0.8510 / 0.7259 / 0.5312 | 0.8396 / 0.7291 / 0.5397 |
| Time-course living early fates (25% final) & 16x imbalanced 10%-noisy | Correct (of 20 each) | 20 / 20 | 20 / 20 |
| Tied/duplicate MST, temporal-tie & transform lock (dup / sq / TV / Δ) | Count / cnt / TV / Δ | 0 / 0 / 0.0000 / 0.0 | 0 / 0 / 0.0000 / 0.0 |
| CPU nystrom lift reuse: 100k (ms / MB Δ) & wide 50k (ms / MB Δ) | Time / VmHWM Δ | 936.9 / 123.8 & 1040.8 / 254.3 | 929.0 / 123.9 & 1013.1 / 254.2 |
| Open nulls: static / kNN-vel / Poisson (rs=s, rs=0) / FACS log1p | False trajectories | 0 / 0 / 0, 0 / 0 | 0 / 0 / 0, 0 / 0 |
| Pure FACS controls: scaled / Pearson-residual PCA | False trajectories (of 4) | 0 / 0 | 0 / 0 |
| Real-cell thinning (12 / 5-seed 60 / crossed 90 trials) | False trajectories | 0 / 0 / 0 | 0 / 0 / 0 |
| Rising-depth log1p (raw / norm-f32 / no cnt), Pearson & bin 0/1 (20x/50x/100x) | False traj (of 10 each) | 0 / 0 / 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 / 0 / 0 |
| Shuffled time (10) / Petropoulos col-shuf (5) / 20x ramp / phase flips (24) | False calls / flips | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| Structureless nulls N=120 (of 40) & 2k / 50k / 80k / 300k (of 6, rooted) | False trajectories | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| Structureless nulls N=120 (of 40) & 2k / 50k / 80k / 300k (of 6, unrooted) | False trajectories | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| Skewed 100-D Gamma(0.5) 65k & 200k (rooted / unrooted, of 3 each) | False trajectories | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| Collinear 20-D round k=5 (n=500, s=3 / s=4 / s=5 / s=6 / s=7, of 50) | False trajectories | 24 / 8 / 0 / 0 / 0 | 24 / 8 / 0 / 0 / 0 |
| Seed stability: 20 real sets (5 seeds) / all 38 binary cycles (10 seeds) | Call-flip share | 0.0000 / 0.0000 | 0.0000 / 0.0000 |
| Marques oligodendrocyte (10 seeds) & non-cyclic cycles (10-seed mean) | Mean / max Δ / cycles | 0.7989 / 0.0000 / 0.00 | 0.7989 / 0.0000 / 0.00 |
| Role-swap pure Jurkat (A→B / B→A, nominal 5%) & root exchange (38) | Rej rate / mismatches | 0.0497 / 0.0393 / 0 | 0.0497 / 0.0393 / 0 |
| Bone Marrow 1.5x shifted OOD (4 splits: detect / FPR / AUROC) | Power / FPR / AUROC | 0.8506 / 0.0435 / 0.9676 | 0.8506 / 0.0435 / 0.9676 |
| 24 held-out cell classes (detect / @5% FPR / FPR / AUROC) | Power / @5% / FPR / AUROC | 0.1982 / 0.2150 / 0.0448 / 0.6860 | 0.1982 / 0.2150 / 0.0448 / 0.6860 |
| 5 dev bio atlases (rooted / unrooted) & Bone Marrow rooted | Mean / mean / BM | 0.8397 / 0.1814 / 0.8475 | 0.8397 / 0.1814 / 0.8475 |
| Open suite full eval wall time / VmHWM peak RSS (3-run mean) | Seconds / MB | 297.9 / 5496.9 | 298.5 / 5499.7 |
| CPU 50-D arc scale (20k / 50k cells, 3-run mean) | Runtime (s) | 1.49 / 2.61 | 1.41 / 2.54 |
| H100 scale 200k / 1M / 2M (5-run mean; peak VRAM 0.1605 GB all) | Runtime (s) | 1.11 / 2.48 / 4.32 | 1.09 / 2.44 / 4.23 |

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
adata, model = embed_anndata(adata, use_rep="X_pca", embedding_key="X_umap")  # pass counts_layer="counts" for compositional depth-null protection
```

## Benchmarks

The archival tables and figure plates below were generated with `rheon-sc` v0.4.0 and not regenerated here; the comparison table above holds the fresh v0.9.6 → v0.9.7 measurements.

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

Unrooted Paul15, bone marrow and Hydra are stable across 6/6 seeds (archival v0.4.0); v0.9.7 keeps exact landmark seed invariance (0/20 real-dataset flips across 5 seeds) and 0/38 binary cycle seed flips. Negative unrooted values mean the wrong end was chosen as origin.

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
- **Unrooted orientation & explicit diversity prior.** Pancreas, dentate gyrus, and gastrulation benefit from a root, `time_labels`, or explicit `potency_prior`. Ambient kNN velocity noise is rejected (0/40); `counts=` alone no longer auto-orients, while explicit `shannon_transcriptional_entropy(counts)` scores -0.0042 on `open_38` and gives 20/20 false orientations at `L = 2–40`, 87.5% dominance.
- **Small-N arcs & non-circular loops.** Small-N 2-D uniform discs (0/40 at N = 120; 0/700 across N = 100–400), open arcs up to 335° at N = 1,000 (0/20; 345° arcs 1/20 at N = 1,000), and all 35 open-suite non-cyclic trajectories emit 0 false cycles across 10 seeds, while very small-N 335° open arcs (12/20 at N = 120) can still close and small non-circular loops at N = 100–300 score 234/320.
- **Denoising tail & audited internal constants.** Pre-truncated all-signal inputs (8–10D) lack a noise bulk, and stacking a small path beside a 10x larger noisy component can collapse global SVD rank. Across 59 audited internal constants, 24 sensitive points stay open (31 flat, 4 derived/simulation-supported).

<details>
<summary>Fixed internal constants</summary>

Rheon exposes zero tuning knobs in its public API. The principal fixed internal operating points and hardware caps are summarized below:

**Statistical laws and derived thresholds**

| Stage | Formulation | Basis |
|---|---|---|
| Denoising | Unconditional inverse truncated-Marchenko–Pastur fixed point + Gavish–Donoho optimal singular-value threshold + Tracy–Widom β = 1 edge (`α = 0.01`, quantile 2.0234) | Random-matrix theory |
| Static null | 3 structural domain guards + 3 orthogonal statistical exits: Schwarz BIC Gaussian (`k ln N`, including 4th-order spherical-harmonic U-statistic) + Student-t ECME (`nu_min = 4.0`, infimum of finite fourth moment `nu > 4`; 20 outer / up to 200 inner steps, tol 1e-6) + Chacón–Duong–Wand Hessian AMISE + BH FDR (`α = 0.01`) + Gaussian-deconvolved multi-cut valleys + streaming Poisson / Bernoulli-saturation MP check (count-coupling level 0.001) | Nonparametric density & RMT |
| Persistent H¹ | Self-scaled 5-NN DTM Rips vs 2-D Gaussian null (`d_null = min(dim_z, 2)`, exact for d = 1 and supported by simulation for d >= 2; 1% FWER, 99 null draws for 1 component [100K − 1 across K components], up to 3 cycles) + Tarjan biconnected cocycle & Chen–Tan (2009) bimodal core (`a_m = 1/m`, EM tol 1e-10, exact cubic valley) + Star-Cone Grenander LCM interior-void test (`n^2` multiplicity bound, Euler planar bound) + pure-Poisson trough test | Persistent cohomology, Chen–Tan (2009) & Grenander LCM |
| Terminal peaks & fates | Variance-stabilized `sqrt` Nyquist excess-mass Morse persistence (Bonferroni `α = 0.05`) + exact 1-SD Gaussian heat-kernel tip separation `sqrt(2*(eps_a+eps_b))` + leakage-adaptive Uniform-Beta(1,1) / Kish `n_eff` / multiplicity-corrected Schwarz BIC time-course filter + continuous L²(Π) velocity-time projection + screened Feynman–Kac committors (`t_gap = 1/(1−λ₁)`) | Excess-mass, BIC & potential theory |
| Pseudotime & `root_distance_` | Crane–Weischedel–Wardetzky Varadhan resolvent at `t_gap = 1/(1−λ₁)` + spherical-variance Wiener (`V_a = 1 - c_a^2`) Hodge integration | Heat-method geodesics |
| OOD calibration | Empirical leave-self-kernel-out density percentile (fitted landmarks & bandwidths held fixed; `α = 0.05`) | Empirical split-FPR calibration (not a refit finite-sample conformal guarantee) |

**Principal fixed operating points (24 open empirically sensitive constants across 59 audited rows tracked for v0.9.8)**

| Stage | Operating point |
|---|---|
| Local bandwidth & tangent balls | `da >= 0.5` floor, plateau prominence 0.25, `0.5 * sigma_mp2` heat-kernel noise floor (sensitive), 16x bandwidth search window, `q01/(8 ln M)` grid floor, `still_bad` capped at `hi_global`, Wishart `median(n_eff) >= d_hat + 2`, tangent ball `2*(d + sqrt(2*d))*eps`, dyadic pilot tile 1 MiB |
| Landmark covering & megascale | `n_ref = min(n_p, 2048)` density subsample, stop rule (0.05 relative / 1e-3 min / 1e-2 floor; check cadence 64/32/1.25x), megascale enrichment (`1 - exp(-4.0)` uncovered threshold, `max(32, int(0.0005 * N))` population floor) |
| Graph, static null & transport | `2.0 * r2` operator support, local-sphericity probe validity (`max(d+2, 10)`, 0.5 bias floors), `K_sym >= exp(-2.0)` timecourse adjacency, time-course (`2 * d_global`) & merged-component bridge divisors, `eps_ent = 2.0 * eps_bar`, ±6 tilt clip, `0.10 * min(m_i, m_j)` cross-flow merge, time-label binning `max(20, min(64, M // 6))`, Sinkhorn tol 1e-10 / 1,000 steps / Anderson history 6 |
| Tips, cycles, velocity & drivers | `0.05 * span_v` velocity prominence filter, Rayleigh origin + 0.5 half-height root rule, stationary power-iter limit 5,000, velocity level `0.05/K`, driver-gene decision-zone envelope (`(4q(1-q))^2`, `clip(1-2*gap)^2`, Silverman 1.06), 5-NN DTM births, cycle curve smoothing (2x 0.25), tube radius (`chi.ppf(0.995)`), interior-void `n^2` multiplicity bound, cycle-core min weight 1.5 / min points 6 |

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
  version = {0.9.7},
  year    = {2026},
  url     = {https://github.com/openevidence/rheon}
}
```

## License

MIT License. Copyright (c) 2026 Alexander Tarashansky, OpenEvidence.
