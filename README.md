# Rheon (`v0.5.0`)

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](paper/RHEON.pdf)

**Zero-tuning-knob, splicing-free manifold flow, persistent-cohomology cycle detection, and non-equilibrium cell-fate inference at million-cell scale.**

https://github.com/user-attachments/assets/872b87db-5e7b-4820-9efb-927b95f4ef9e

*Rheon — A cell at a fork (4:37 explainer; [full 1080p60 master MP4](https://github.com/openevidence/rheon/releases/download/v0.3.0/RHEON_explainer_1080p60.mp4)).*

Rheon (*Greek: rheo, "to flow"*) unifies snapshot manifolds, longitudinal multi-timepoint experiments with differential proliferation and apoptosis, and optional directional priors under a single mesoscopic operator framework. Install via `pip install rheon-sc`.

---

## What's New in `v0.5.0`

`v0.5.0` upgrades Rheon's statistical calibration, out-of-core memory architecture, and rank invariance for production-scale atlases (`1M–100M+` cells, sparse/backed `.h5ad` files, and variable-PC embeddings) — with **zero tuning knobs and zero binary regime switches**:

1. **Calibrated `orientation_identifiable` (Potency, Time & Cycle-to-Branch) & Depth-Unbiased Streaming Entropy (`tpt.py`, `geometry.py`, `drivers.py`):**
   - Replaces the uncalibrated 2-means SSE ratio check (which previously returned `True` for every 2-tip and 3-tip trajectory even on pure noise) with a Bonferroni FWER-calibrated (`<= 0.05 / K`) cell-level Welch $z$-test (accumulating exact per-landmark cell counts, means, and variances for both potency priors and time labels in `nystrom_stream_stats` with zero extra passes) paired with a landmark-level monotonic Spearman trend test along the unoriented geodesic axis. False `orientation_identifiable=True` flags drop from `10/10` to **`0/10`** on symmetric undirected `T0->T1` lineages, **`0–2/30`** (`4/190 = 2.1%` overall) on shuffled-potency topologies, **`1–3/60`** on shuffled-time Y-trees, and **`0/60`** on shuffled-time cycle-to-branch controls, while certifying true directional priors (`Zebrafish 36.7k`, `Pancreas`, plain arcs, convergent Y, real longitudinal timecourses).
   - Replaces unchunked plug-in Shannon entropy (which exhibited library-size bias on constant-profile Zipfian counts and allocated `~100 GB` transient RAM at `1M × 2,000` sparse counts) with a row-chunked (`16,384` rows), `int64`-safe **exact unbiased Rényi-2 collision entropy** $H_2(i) = -\ln\frac{\sum_g c_{ig}(c_{ig}-1)}{N_i(N_i-1)}$ (`|Spearman(H_2, depth)| <= 0.07` on 11/12 depth regimes, `1M × 2,000` sparse matrix in **`1.8–2.1 s` and `+0 MB` delta RSS**; fractional non-UMI inputs fall back cleanly to chunked Shannon entropy).
2. **Constant-VRAM Streaming RPCholesky, Tail-Residual Enrichment & Backed Sparse `AnnData` (`geometry.py`, `model.py`, `drivers.py`, `anndata_io.py`):**
   - Eliminates the upfront dense `N × 1,200` RPCholesky factor allocation above `N > 50,000` via a bounded `16,384`-cell canonical pool plus a chunked full-`N` exact Nyström residual enrichment pass (`O(1)` **`0.15–1.13 GB` peak VRAM** across `200k`, `1M`, and `2M` cells on H100 in `1.1–4.0 s` — down from `4.81 / 9.61 GB`, eliminating the `~14M`-cell 80 GB H100 OOM wall).
   - Pairs the canonical 512-point Berry–Harlim pilot (preserving exact `0/852` 1-D through 50-D Gaussian static-null calibration) with smooth block-32 RPCholesky stopping, chunked full-`N` rare-lineage residual enrichment (`N > 50,000`), and $O(\sum_c M_c^2)$ per-component refinement whenever multiple disconnected components form.
   - Eliminates sparse `.toarray()` densification, full-`N` time-flux `lstsq` copies (now exact chunked $O(r^2)$ normal equations), full-`AnnData` copies in `embed_anndata`, and supports read-only `backed="r"` `.h5ad` files and `float32` 2-D outputs above `50,000` cells.
3. **Self-Consistent Kritchman–Nadler Marchenko–Pastur Rank Isolation (`geometry.py`):**
   - Refines pass-1 Gavish–Donoho via self-consistent Kritchman–Nadler tail iteration, accepting an iterated rank strictly when the residual tail satisfies the exact analytical Marchenko–Pastur lower bulk edge `(1 - sqrt(beta_q)) / sqrt(mu_q)` (with zero empirical thresholds and zero discontinuous jump to full rank on biological power-law spectra). Recovers exact rank `12` invariant across `PC15, PC20, PC30, PC50, PC100, PC120` (`126/126` across 6 seeds and `sigma = 0.02, 0.05, 0.10`, where `v0.4.1` truncated `PC15 -> 5` and `PC20 -> 7`), while maintaining rock-solid biological stability (`Hydra` `24/24` 80–95% subsamples `r_gd = 15..17`, rooted `+0.750..+0.784`; `Paul15` `6/6` unrooted `+0.561..+0.596`; `Bone Marrow` rooted `+0.822`, unrooted `+0.522..+0.809`; `Pancreas` rooted `+0.943`, potency `+0.951`; `Zebrafish 36.7k` `5/5` potency `+0.832..+0.914` & `CPU == CUDA <= 1.3e-14`).
4. **Canonical Ordering, Rotation-Invariant Static-Null Term, Sparse Landmark Operators & Statistical Polish (`geometry.py`, `topology.py`, `tpt.py`, `transport.py`, `model.py`, `drivers.py`):**
   - Adds deterministic rotation- and row-permutation-invariant canonical cell ordering (`<= 1.2e-12` on `Pancreas`, `Bone Marrow`, and synthetic bifurcations; `<= 1e-9` on `cycle_to_branch`; above `16,384` cells, quantile norm subsampling and `N > 50,000` float32 pivot rounding can shift landmarks on unrooted runs), canonical centroid-farthest cover start in `topology.py`, and a standardized rotation-invariant 4th-order spherical harmonic degenerate $U$-statistic `T_sph4` inside Schwarz BIC (`2r + 2` dof for `r >= 2`, catching symmetric `±` 2-D crosses while keeping `0/852` Gaussian false trajectories).
   - Replaces the dense `3 × M^2 × r` tensor in `calibrate_velocity_prior` with exact `O(M^2)` GEMMs, reuses a single `splu(Q_ff)` factorization across all `K` fates, enforces the `exp(-mu_k / mu_2) < 1e-4` tail bound in `eigsh`, auto-bins continuous float `time_labels`, adds exact terminal-slice WFR pushforward growth, adds analytical `p_values` and BH-FDR `q_values` to `driver_genes()`, adds leave-self-out conformal `p_id`, reports `converged` flags in `summary()`, zeros `velocity_[is_static_]` in `fit()` & `transform()`, slices active component timepoints for staggered multi-component timecourses, and applies cumulative global `fate_offset` to `branch_labels_`.

---

## What's New in `v0.4.1`

`v0.4.1` fixes four foundational numerical, statistical, and API edge cases — with **one single unified Gaussian-null abstention law, exact zero-padding isometric invariance, and zero regime switches**:

1. **Exact CPU ↔ CUDA Parity for `N <= 50,000` (`geometry.py`):** Unified block-16 RPCholesky onto the exact same stratified inverse-CDF draw driven by the same NumPy PCG64 RNG across both CPU and CUDA, and aligned CUDA `float64` precision for `N <= 50,000` (CPU `nystrom_stream_stats` and `nystrom_lift_streaming` always accumulate in `float64`, while CUDA switches to `float32` above `N > 50,000` for throughput/VRAM, where CPU and CUDA agree to `ρ > 0.999` on rooted/directed manifolds though FP32 reduction-order differences can shift pivots on both rooted and unrooted runs above `50,000`). On 36,749-cell Zebrafish embryogenesis (`GSE112294`), CPU and CUDA select identical landmarks and agree to `< 2×10^-14` max pseudotime difference across rooted, potency-guided, and blind runs.
2. **Median-Guarded Potency Partitioning (`tpt.py`):** `partition_tips_by_prior` retains raw smoothed potency for 2-means tip partitioning (preserving upper-tail separation on Pancreas and unequal-mass branching trees) while enforcing the monotone-invariant physical constraint that a tip strictly below the global manifold median potency is never placed in the root set when another tip lies above the median (eliminating outlier-erythroid inversions on Zebrafish across `5/5` seeds and `6/6` rescalings, plus guarding constant potency priors).
3. **Single Unified Gaussian-Null Law & Exact Zero-Padding Isometry (`geometry.py`):** Gavish–Donoho now restricts to the exact nonzero-variance support subspace (`s > 1e-12 * s_top`, making zero-column padding an exact isometry with zero flips!) and, when no 2nd-moment spikes exceed the Marchenko–Pastur bulk (`r_gd == 0`), retains all support directions unshrunk so **every** component (spike or isotropic-bulk, `D = 1` through `D = 500`, raw or zero-padded) is judged by the **exact same** Schwarz BIC Gaussian-null law (`test_component_static_null`). This eliminates false abstentions on full-rank 2-D to 10-D star trees, rooted antipodal `±` crosses (and blind `D >= 3` crosses; blind 2-D `±` crosses still abstain `17/30`), 2-D circles, and 2-D rooted bridges while abstaining on Gaussians across dimensions (`284/285` across `D = 1..500`). Honest scope: non-Gaussian i.i.d. noise (heavy-tailed `Student-t`, `Laplace`, skewed exponential/log-normal/gamma, or light-tailed uniform noise) and explicit caller `root=` on pure Gaussian noise do not abstain under the single Gaussian-null law.
4. **Explicit Integer `root` After WFR Component Merging (`model.py`, PR #1):** Integer `root=` indices now check post-merge `has_explicit_root_c`, matching boolean-mask `root=` behavior exactly whenever WFR merges disconnected temporal components.

---

## What's New in `v0.4.0`

`v0.4.0` delivers **principled mathematical upgrades** on top of `v0.3.0`'s unified architecture — with **no negative-control veto cascades and no discontinuous regime switches**:

1. **Self-Scaled Bobrowski–Kahle Universal 2-D $H^1$ Null (`topology.py`):** Computes Weighted-Rips / DTM persistent $H^1$ cohomology in denoised ambient manifold space $Z_c$ with identical self-scaled 5-NN DTM births on both observed distances and every 2-D covariance-matched contractible Gaussian null draw (Bonferroni $B = 20K - 1$, FWER $\le 0.05$ against the matched 2-D Gaussian null with exact early exit):
   - **Zero false cycles on high-dimensional developmental atlases and contractible blobs:** Eliminates spurious weak $H^1$ loops on all 6 developmental atlases (`0` cycles on Pancreas, Hydra, Bone Marrow, Paul15, Dentate Gyrus, and Erythroid) and across contractible blobs (`0/5` across 2-D/5-D Gaussians, 2-D disks/squares, 3-D/5-D cubes, 4-D/6-D balls, and overlapping Gaussians).
   - **Massive unrooted stability gain on whole-animal & hematopoiesis atlases:** **Whole-Animal *Hydra* (`22.7k`, no root)** jumps from `0.436` (`6` seeds `0.02–0.76`) to **`+0.768`** (`6/6` seeds **`+0.762..+0.771`**, `2.7×` DPT `0.283`); **Human Bone Marrow (`5.8k`, no root)** jumps to **`6/6` seeds `+0.697..+0.805`** (vs `0.17–0.81` in `v0.3.0`).
   - **Zero regression on cycles & long-tailed lollipops:** Preserves `Pure Cycle 0.983`, `4:1 Ellipse 0.953`, `Cycle-to-Y-Branch 0.982 / ρ = 0.950`, `Annulus + Outlier Bridge 0.995`, `two separate rings` (`2` cycles `4/4`), `figure-eight` (`2` cycles `4/4`), and long-tailed rings up to tail length `L = 6×` radius.
2. **Unified Inter-Slice Geodesic WFR, Within-Slice Graph Morse Modes & Spectral Resolvent Time Smoothing (`transport.py`, `tpt.py`):**
   - **Single inter-slice manifold-geodesic ground cost $C = D_{\text{wfr}}^2$** connects local manifold edges (`K >= exp(-2)`) plus direct nearest-neighbor inter-slice links between consecutive timepoints $(t_k, t_{k+1})$ with zero `is_disjoint` cliff, and removes the redundant unused `sparse_local_graph` pass.
   - **Within-slice tangent-graph Morse mode separation** measures peak separation on the local slice graph `adj_t` (so disconnected terminal branches never merge into one sink), restoring **Disjoint-Support Leap** from `1` terminal / `0.000` fate to **`2` terminals, `fate = 0.991`, `ρ = 0.937`**.
   - **Exact zero-row-sum time-reversed generator $Q_{\text{rev}}$ + canonical spectral resolvent $(I + L/\mu_1)^{-1} t_{\text{mean}}$** restores **Convergent Diamond** from `0.771` to **`0.997` (`0` cycles)**, lifts **Dentate Gyrus `time_labels`** from `0.318` to **`+0.604`**, **Erythroid `time_labels`** to **`+0.963`**, and **Inverted Velocity** to **`0.999` (`w = 0.0`)**.
3. **Core Dependency & Million-Cell Scaling Hygiene:** Declares `scikit-learn` explicitly in core package dependencies and scales to **1,000,000 cells (`D=50`) in `1.29 s` on H100 GPU (`11.1 ms` `transform(10k)`, `5.16 GB` peak VRAM, `M = 496`)** and `65.4 s` on CPU (`150.7 ms` `transform(10k)`).

---

## Mathematical Architecture

Rheon operates directly on any `(N, D)` continuous representation (PCA, latent embeddings, multimodal coordinates) in $O(NM)$ time and $O(N + M^2)$ memory:

1. **Scale- & Translation-Invariant Mesoscopic Geometry:** Chunked `float64` centering + RMS normalization (exact $10^{-6}\times$ to $10^{6}\times$ scale and rotation/translation invariance), Gavish–Donoho (2014/2017) optimal Frobenius shrinkage, TWO-NN Pareto MLE intrinsic dimension, seeded block-16 RPCholesky (CPU & CUDA) governed by a single continuous Marchenko–Pastur Nyström effective-dimension stopping law, unimodal local-window Berry–Harlim (2016) bandwidths, $\chi^2_d$ concentration balls, genuine connected components, and lazy Coifman–Lafon ($\alpha = 1$) Laplace–Beltrami operator.
2. **Single Calibrated Gaussian-Null Abstention:** On components with no persistent $H^1$ cycle, no temporal spatial-$R^2$ flux (Schwarz BIC F-test), no external velocity, and no explicit caller `root=`, tests the whitened Gavish–Donoho signal subspace against the multivariate Gaussian null using a combined marginal Jarque–Bera + radial $\chi^2_r$ Schwarz BIC statistic ($\Delta\mathrm{BIC} \le 0$ abstains). Keeps `0%` false abstentions on linear, gently curved, noisy branching, and multi-ring trajectories.
3. **Self-Scaled Bobrowski–Kahle Persistent $H^1$ Cohomology:** Runs Weighted-Rips / DTM persistent $H^1$ cohomology over $\mathbb{Z}/47\mathbb{Z}$ in denoised manifold space $Z_c$ using identical self-scaled 5-NN DTM births on observed data and every 2-D matched-covariance Gaussian null draw (Bonferroni $B = 20K - 1$, FWER $\le 0.05$ against the matched 2-D Gaussian null with exact early exit), lifted by exact Riemannian 1-form `spsolve` and separated from acyclic convergent loops via exact zero-constant Hodge energy comparison ($E_{\text{grad}} > E_{\text{harm}}$).
4. **Unified Inter-Slice Geodesic WFR & Spectral-Resolvent TPT:** Chizat-stabilized BLAS KL-relaxed quadratic Sinkhorn (`L1 < 1e-10` vs pure log-domain) with automatic log-domain fallback, single inter-slice manifold-geodesic cost $C = D_{\text{wfr}}^2$, mesh-invariant Liero–Mielke–Savaré scale $\delta_* = \frac{1}{\pi}\sqrt{2\hat d/\mu_1}$, within-slice tangent-graph 0-D Morse superlevel root/sink discovery, and continuous $\max(0, \cos)^2$ velocity calibration.
5. **Diffusion-Tensor Origin, Morse Tips, Gromov Cores & Hodge Arc-Length:**
   - **2-Step Smoothed Coifman–Lafon Diffusion-Tensor Rank** $P_1^2 \exp(H_{\text{vN}}(\Gamma_a))$ provides a single unified unrooted origin rule.
   - **Neumann Heat-Kernel $p_{1/\mu_2}(z, z)$ + Exact 0-D Morse Superlevel Persistence (Elder-Rule Union-Find)** isolates branch tips and excludes root-owning tips only when the root lies above the tip's Morse saddle ($h(r) \ge h(t) - \operatorname{prom}(t)$).
   - **Root-Referenced Gromov-Product Committed Cores** yield arm-length-invariant $M$-matrix forward committors $q_k^+ \in [0, 1]$ and fate entropy $H(x) = -\sum_k q_k^+\ln q_k^+$ uniformly across snapshots and time courses.
   - **Hodge-Integrated Reactive Arc-Length** solves $d_0^* d_0 \Phi = d_0^*(w_e \operatorname{sgn}_e \ell_e)$ oriented smoothly by the exact Vanden-Eijnden reactive current $J_{\text{net}}$ (with exact zero-row-sum $Q_{\text{rev}}$) and the canonical spectral resolvent $(I + L/\mu_1)^{-1} t_{\text{mean}}$.
6. **Bifurcation-Switch Driver Genes & Zero-Drift `transform()`:** Silverman Nadaraya–Watson trend subtraction weighted by $(4q_k^+(1-q_k^+))^2$ isolates early switch genes; streaming Nyström pushforward predicts pseudotime, phase, fates, velocity, consistent `branch_labels`, and conformal $p_{\text{ID}}$ on unseen cells without refitting.

---

## Visual Highlights

### 1. Universal Topological Generality, Unbiased Fates & Switch Drivers
![Universal Topologies and Fates](docs/figures/fig1_topology_and_fates.png)

### 2. Splicing-Free Real Biological Atlases & Holdout Generalization
![Real Biological Atlases](docs/figures/fig2_biological_atlases.png)

### 3. Million-Cell GPU/CPU Scaling, Zero-Drift `transform()`, and Honest Null Calibration
![Scaling and Calibration](docs/figures/fig3_scaling_and_abstention.png)

---

## Quick Start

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

---

## Benchmark Summary (`v0.4.0`)

Every Rheon synthetic, real-biological, holdout, static-null, and 1M-cell GPU/CPU scaling number (and every Rheon array in Figs 1–3) below is freshly generated from shipped `rheon-sc` `v0.4.0` (design-alternative / ablation comparison markers in Fig 3D–E are explicitly labelled as measured on the previous build), with every input mode explicitly disclosed, identical metrics across columns, and **zero circular scoring**.

### Static-Null Calibration (`v0.4.0` — Single Calibrated Schwarz BIC Gaussian Null)
| Negative Control | Scanpy DPT | Palantir | **Rheon `v0.4.0`** |
|---|---|---|---|
| Isotropic 50D Gaussian | trajectory | trajectory | **abstains** (`v=0, 0` terms) |
| 10:1 Stretched 50D Ellipsoid | trajectory | trajectory | **abstains** (`v=0, 0` terms) |
| 5 Separated Gaussian Clusters | trajectory | crash (inf) | **abstains** (`v=0, 0` terms) |
| Static Cluster Beside Real Trajectory | orders static cells | orders static cells | **static part flagged** (`TPR = 1.000, FPR = 0.000`) |
| Flat 2-D Disk / 2-D Square / 3-D Cube *(non-Gaussian)* | trajectory | trajectory | trajectory (`0` false cycles; honest Gaussian-null scope) |
| Two Overlapping Gaussians *(bimodal)* | trajectory | trajectory | trajectory (`0` false cycles; honest unimodal-Gaussian scope) |
| Adult Blood PBMC (`pbmc3k` & `pbmc68k`, *multi-cluster*) | trajectory | trajectory | trajectory (`0` false cycles; honest Gaussian-null scope) |

### Synthetic 19-Scenario Stress Suite (`v0.4.0`)
| Scenario | Rheon Input Mode | Scanpy DPT (given root) | Palantir (given root) | **Rheon `v0.4.0`** |
|---|---|---:|---:|---:|
| Static: Gaussian / 10:1 Ellipsoid / 5 Clusters | unsupervised | 0% abstained | 0% / crash | **100% abstained** (all 3) |
| Flat 2-D Disk (non-Gaussian static) | unsupervised | 0% abstained | 0% abstained | not abstained (`0` cycles) |
| Y-Bifurcation (`Spearman / Fate Corr`) | given root | `0.992 / —` | `0.998 / 0.000` | **`0.997 / 0.910`** (exact `2` terms) |
| 5:1 Asymmetric Y (`Spearman / Trunk Bias`) | given root | `0.445 / —` | `0.999 / 0.338` | **`0.999 / 0.070`** *(fresh seeds `0.03–0.39`)* |
| Convergent Y `{R1, R2} -> T` (`Spearman`) | potency prior* | `0.184` | `0.272` | **`0.998`** (`2` roots, `2` terms) |
| Convergent Diamond (`Spearman / Cycles`) | time labels | `0.972 / 0` | `0.996 / 0` | **`0.997 / 0`** *(spectral resolvent + Hodge)* |
| Pure Cycle $S^1$ (`Phase Alignment`) | unsupervised | `0.468` | `0.439` | **`0.983`** (`1 cyc, 0 terms`) |
| 4:1 Elliptical Cycle (`Phase Alignment`) | unsupervised | `0.664` | `0.411` | **`0.953`** (`1 cyc, 0 terms`) |
| Cycle-to-Y-Branch (`Spearman / Phase / Fate`) | unsupervised | `-0.332 / 0.589` | `0.972 / 0.556 / 0.000` | **`0.950 / 0.982 / 0.890`** |
| 2-D Sheet w/ Sparse Dip (`Spearman / Cyc`) | given root | `0.973 / 0` | `0.963 / 0` | **`0.980 / 0`** |
| Annulus + 6 Outlier Bridge Cells (`Phase / Cyc`) | unsupervised | `0.640 / 0` | `0.427 / 0` | **`0.995 / 1`** (`0` terms) |
| Unbalanced 10× Prolif/Apoptosis (`ρ / Fate / g`) | time labels | `0.904 / — / —` | `0.978 / NaN / —` | **`0.988 / 0.903 / +0.722`** |
| Disjoint-Support Leap (`Spearman / Fate`) | time labels | `0.225 / —` | `0.345 / 0.224` | **`0.937 / 0.991`** (`1` root, `2` terms) |
| Disconnected Mixed + Static (`TPR / FPR / ρ`) | potency prior* | `0% / 0% / 0.992` | `0% / 0% / 0.460` | **`100% / 0% / 0.929`** |
| Inverted Velocity Prior (`Spearman / w`) | time + vel | `0.993` *(ignores)* | `0.999` *(ignores)* | **`0.999 / w = 0.000`** |
| Rare Stem 20k (`0.1%` stem, `ρ / OOD AUROC`) | given root | `—` | `—` | **`0.997 / 1.000`** (`self diff = 0.0`) |
| Switch Driver Genes (`AUROC / AP`) | given root | N/A | N/A | **`1.000 / 1.000`** (10/10 top-10) |

*\*A single root cell cannot specify multiple disconnected or convergent origins, so Convergent Y and Disconnected Mixed use `potency_prior`.*

### Real Public Biological Atlases (Non-Circular Evaluation, CPU `random_state=0`)

| Dataset (Public) | Split | DPT (given root) | Palantir (given root) | scVelo (introns) | **Rheon `v0.4.0` (no root)** | **Rheon `v0.4.0` (given root)** | **Rheon (`time_labels`, indep. stage)** |
|---|---|---:|---:|---:|---:|---:|---:|
| **Pancreas** (3.7k) | Dev | `0.930` | `0.951` (1 term) | `0.945` | `-0.807` *(0 cyc; hub origin)* | **`+0.943`** (`2.3 s`) | — |
| **Paul15 Hematopoiesis** (2.7k) | Dev | `0.577` | `0.512` | N/A | **`+0.570`** *(6/6 seeds `+0.54–0.59`)* | **`+0.507`** (`4.4 s`) | — |
| **Human Bone Marrow** (5.8k) | Dev | `0.851` | `0.865` | `0.233` | **`+0.736`** *(6/6 `+0.70–0.81`; `0.762` ref)* | **`+0.823`** (`0.855` ref; `Ery_2` `0.840`) | — |
| **Hydra Whole-Animal** (22.7k) | Dev | `0.283` | `0.209` (1 term) | N/A (PCA-50) | **`+0.768`** *(6/6 `+0.76–0.77`, `0` cyc)* | **`+0.765`** (`4` terms, `6.0 s`) | — |
| **Gastrulation Erythroid** (9.8k) | Dev | `0.949` | `0.954` (0 terms) | `0.928` | `+0.346` | **`+0.961`** (`d=0.825`, `3.6 s`) | **`+0.963`** *(indep. celltype, `5.3 s`)* |
| **Dentate Gyrus** (2.9k, P12/P35) | Dev | `0.767` | `0.649` | `-0.383` | `-0.666` | **`+0.731`** (`d=0.572`, `1.1 s`) | **`+0.604`** *(indep. 5-stage, `2.1 s`)* |
| **Mouse Gastrulation E7.5** (7.2k) | Holdout | `0.504` | `0.529` (2 terms) | — | **`+0.473`** (`2` terms, `0` cyc) | **`+0.451`** (`2` terms) | — |
| **Mouse Gastrulation Full** (89.3k) | Holdout | `0.528` (`d`, 7.1 s) | not run | — | `-0.131` *(seed-dep. `-0.14..+0.57`)* | **`+0.578`** (`+0.050` vs DPT, `26.3 s`) | **LOTO E7.5:** `1.352 < 1.837 < 2.348` ✓ (`48.8 s`) |
| **Moignard15** (3.9k, 42 genes) | Holdout | `0.010` | `0.065` | N/A | **`+0.122`** | **`+0.110`** | LOTO HF overlaps 4SG |

### Mega-Scale Speed & Memory ($D = 50$, Single `root=` Only — Zero Continuous Prior)

*Measured on an idle NVIDIA H100 80GB (`5.16 GB` peak VRAM at 1M) and multi-core CPU (`geometry.py` & snapshot path identical across `v0.4.0`).*

| Cells $N$ | Landmarks $M$ | H100 GPU `fit()` | H100 `transform(10k)` | CPU `fit()` | CPU `transform(10k)` | `Spearman` (GPU / CPU) | `transform(X)` max diff | `OOD AUROC` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `10,000` | `496` | `1.03 s` | `12.4 ms` | `1.06 s` | `134.8 ms` | `0.9983 / 0.9985` | `0.0` (CPU) / `9.5e-7` (GPU) | `1.0000` |
| `50,000` | `496` | `0.58 s` | `8.3 ms` | `3.72 s` | `152.4 ms` | `0.9985 / 0.9984` | `0.0` (CPU) / `2.4e-6` (GPU) | `1.0000` |
| `200,000` | `496` | `0.69 s` | `10.0 ms` | `12.55 s` | `145.4 ms` | `0.9985 / 0.9984` | `2.8e-7` (CPU) / `1.9e-6` (GPU) | `1.0000` |
| **`1,000,000`** | **`496`** | **`1.29 s`** | **`11.1 ms`** | **`65.43 s`** | **`150.7 ms`** | **`0.9984 / 0.9984`** | **`4.3e-7` (CPU) / `1.9e-6` (GPU)** | **`1.0000`** |

---

## Constants & Runtime Scaling Caps (`v0.5.0`)

### 1. Canonical Mathematical Invariants
| Mechanism | Rule | Mathematical Basis |
|---|---|---|
| Scale & shift invariance | Chunked `float64` centering + RMS normalization `(X - mean) / rms` | Exact $X \mapsto cX + b$ invariance ($N \le 50$k CPU & CUDA; `ρ > 0.999` $>50$k `float32`) |
| Signal subspace | Self-consistent Kritchman–Nadler / Gavish–Donoho (2014/2017) $\omega(\beta)$ with analytical MP bulk median (`brentq`) & lower-edge validation on `s > 1e-12 * s_top` | Marchenko–Pastur bulk edge + exact zero-padding invariance |
| Intrinsic dimension $\hat d$ | TWO-NN Pareto MLE $[\operatorname{mean}\ln(r_2/r_1)]^{-1}$ | Exact nearest-neighbor ratio law |
| Local bandwidth $\varepsilon_a^*$ | Unimodal local Berry–Harlim scaling-dimension extremum + 1-hop log-harmonic smooth | Exact Gaussian scaling $\mathbb{E}[d^2] = 2\hat d\varepsilon$ |
| Local tangent ball | $r^2_a = 2(\hat d_a + \sqrt{2\hat d_a})\varepsilon_a^*$ | $\chi^2_d$ mean + 1 std concentration |
| Static-null abstention | Multivariate Jarque–Bera + radial $\chi^2_r$ + standardized 4th-order spherical degenerate $U$-statistic $T_{\text{sph4}}$ Schwarz BIC ($\Delta\mathrm{BIC} \le 0$, $2r+2$ dof for $r\ge 2$) | Exact unimodal Gaussian null |
| Persistent $H^1$ test | Self-scaled 5-NN DTM Rips + Bobrowski–Kahle 2-D Monte Carlo Gaussian null ($B = 20K - 1$, FWER $\le 0.05$) | Universal 2-D maximal $H^1$ noise bound |
| Cyclic vs gradient flow | Exact Hodge energy comparison $E_{\text{grad}} > E_{\text{harm}}$ | Zero-constant orthogonal Hodge decomposition |
| Unbalanced transport $\delta_*$ | Liero–Mielke–Savaré $\delta_* = \frac{1}{\pi}\sqrt{2\hat d/\mu_1}$, unified inter-slice geodesic $C = D_{\text{wfr}}^2$ | Spectral transport-vs-growth length |
| Time-slab smoothing | Canonical spectral resolvent $(I + L/\mu_1)^{-1} t_{\text{mean}}$ | Harmonic manifold interpolation |
| Unrooted origin | 2-step smoothed Coifman–Lafon diffusion-tensor rank $P_1^2\exp(H_{\text{vN}}(\Gamma_a))$ | Local developmental dimensionality |
| Tip & time-course modes | Neumann $p_{1/\mu_2}$ smoothed via $P_1^2$ + exact 0-D Morse persistence on local tangent graph | Topological persistence (Elder Rule) |
| Absorbing terminal cores | Root-referenced Gromov-product excess $\ge \frac{1}{2}\min_j \text{reach}_j$ | Arm-length-invariant hyperbolic midpoint |
| Driver-gene smoothing | Silverman rule-of-thumb bandwidth $h = 1.06\,\hat\sigma_\Phi M^{-1/5}$ + $(4q(1-q))^2$ | 1D Gaussian-kernel trend subtraction |
| OOD scoring | Leave-self-out finite-sample conformal $p_{\text{ID}}$ on Nyström kernel mass $Z$ | Exchangeability rank statistic |
| Orientation identifiability | Cell-level streamed Welch $z$-test + landmark Spearman trend (FWER $\le 0.05/K$) | Calibrated non-null directional trend |
| Transcriptional diversity | Streaming exact unbiased Rényi-2 collision entropy $H_2 = -\ln\frac{\sum c(c-1)}{N(N-1)}$ | Zero $O(1/N)$ depth bias |

### 2. Explicit Runtime/Memory Scaling Caps & Numerical Guardrails
- **Runtime / memory scaling caps:** SVD / TWO-NN / static-test subsample cap `16,384`; `T_sph4` canonical subsample `512`; all-landmark exact path `N <= 256`; canonical ordering quantization `1e4` (fixed shuffle seed `137913`); block-16 RPCholesky schedule (smooth step `max(32, 1.25×)`, `1,200` single-manifold cap; above `N > 50,000`, `16,384`-cell pool `max_add = 768` + 1 chunked residual enrichment pass `max_add = 512`, `min_uncov = max(32, 0.0005*N)`, total cap `2,048` before per-component refinement `N_c >= 32, M_c < 10 -> 12` on multi-organ atlases); continuous `time_labels` auto-binning cap `max(20, min(64, M // 6))`; sparse `eigsh` switch above `Mc > 400` (`max(32, ceil(2.5*sqrt(M)))` modes with exact `exp(-mu_k / mu_2) < 1e-4` fallback to dense `eigh`, `maxiter=2000`); `O(Ms^3)` `ripser` farthest-point cover cap `300` landmarks.
- **Remaining numerical guardrails:** RPCholesky ridge `0.05 * noise_k_floor * m`, `1e-3` trace stop, `1e-2` noise-floor min; Berry–Harlim `48`-point log-grid (`[sigma_mp2, 16 * eps_pilot]`); self-scaled DTM `k_nn = 5`, harmonic loop support `> 0.10 * median`, `3`-cycle cap; Morse relative prominence `0.25` (`0.05 * rho_max` on zero-baseline densities), `3.0` local diffusion merge radius; Sinkhorn `1e-5` tol (`500` iters, `8` Chizat absorptions before exact log-domain fallback, `±6` tilt clip, `1e-9` stationary-distribution tol); cross-component WFR transport coupling (`dt_comp > 1e-6`, `cross_flow >= 0.10 * min(m_i, m_j)`) and Schwarz BIC spatial-$R^2$ flux test (`-n ln(1 - R^2) > r ln n`); smooth Hodge `tanh` weights `(1.0, 0.5, 0.05)` with median scaling on `dt` and `J_net`.

---

## Honest Limitations & Identifiability Scope

1. **Static-null identifiability limit (why Rheon keeps a single calibrated Gaussian null):** Without external temporal, velocity, or root supervision, non-Gaussian uniform convex solids (2-D disk/square, 3-D cube) and connected multi-cluster adult tissues (overlapping Gaussians, adult PBMC) overlap geometrically in finite-dimensional Euclidean space with gently curved or thick linear trajectories and bridged multi-state progressions; testing convexity or tortuosity vetoes on top of the Gaussian null caused false abstentions on straight/gently curved 1-D lines, noisy Y-trees, and double rings. Rheon therefore abstains strictly via its single calibrated unimodal Gaussian Schwarz BIC law (`0` false abstentions on linear, curved, noisy branching, and cyclic manifolds).
2. **Unrooted orientation remains heuristic (`orientation_identifiable=False`):** Coifman–Lafon diffusion-tensor rank orients `Hydra` (`6/6` seeds `+0.740..+0.767`), `Bone Marrow` (`6/6` `+0.522..+0.809`), `Paul15` (`6/6` `+0.561..+0.596`), `Erythroid` (`+0.346`), `E7.5` (`+0.473`), and `Moignard15` (`+0.122`) positively with `0` false cycles, while `Pancreas` (`-0.796..-0.944`, picking the 4-way `Pre-endocrine` hub), `Dentate Gyrus` (`-0.666`), and `Gastrulation 89.3k` (`-0.131`, seed-dependent `-0.14..+0.57`) require a root or `time_labels` for reliable orientation (`Pancreas +0.943`, `Dentate +0.731 / +0.604`, `Gastrulation 89.3k +0.578`).
3. **Open-arc & high-noise biological cell-cycle scope:** Because Rheon has no open-arc veto heuristic, nearly closed `330°–345°` arcs can trigger $H^1$ under higher noise (`300°` arcs trigger `0–3/12` across noise `0.05–0.15`). Conversely, high-dimensional noisy biological cell cycles whose transverse gene-expression variance exceeds the ring radius in ambient PCA-50 require low-dimensional cell-cycle gene selection or velocity/timepoint supervision rather than ambient unweighted Rips.
4. **External velocity gating without time labels:** Without `time_labels`, within-landmark SNR shrinkage cannot detect a globally coherent sign-inverted velocity field.
5. **Marchenko–Pastur noise-tail scope (`D > r_true + 2`):** Self-consistent Gavish–Donoho / Kritchman–Nadler denoising requires an ambient noise tail (such as standard `PCA-50`, where it recovers exact rank across `PC15..PC200` on rank-12 data without destabilizing biological power-law spectra like `Hydra`). On pre-truncated all-signal embeddings with no noise bulk ($D \le r_{\text{true}}$, e.g. 8–10D embeddings where every coordinate is signal) or sparse multi-cluster spaces whose sample covariance exhibits Wishart spikes ($K \sim D$), singular values alone cannot separate signal from a missing noise bulk.
6. **Global pilot scale on multi-lineage atlases:** Rheon uses a single global 512-point Berry–Harlim pilot bandwidth (preserving exact 1-D through 50-D Gaussian null calibration with zero fragmentation); from roughly a dozen disconnected lineages upward (whatever their size), the global pilot can span inter-lineage gaps unless coarse organs or compartments are partitioned upstream.

---

## Installation & Testing

```bash
pip install rheon-sc
# Or from source with optional GPU & AnnData support:
pip install -e ".[gpu,anndata,dev]"

pytest -v
```

## License

MIT License — Copyright (c) 2026 Alexander Tarashansky, OpenEvidence.
