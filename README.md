# Rheon (v0.10.0)

[![Paper PDF (v0.1.0)](https://img.shields.io/badge/Paper%20(v0.1.0)-PDF-b31b1b.svg)](paper/RHEON.pdf)

**Zero-tuning-knob, splicing-free manifold flow, closed-loop homology cycle detection, and non-equilibrium cell-fate inference.**

https://github.com/user-attachments/assets/872b87db-5e7b-4820-9efb-927b95f4ef9e

*Rheon — A cell at a fork (4:37 explainer; [full 1080p60 master MP4](https://github.com/openevidence/rheon/releases/download/v0.3.0/RHEON_explainer_1080p60.mp4)).*

Rheon (Greek *rheo*, "to flow") infers certified pseudotime, cell-cycle phase, fate probabilities, and geometric flux velocity directly from any single-cell embedding without splicing data.

One self-calibrating operator framework handles snapshots and optional directional priors (`root`, `time_labels`, `potency_prior`, and `velocity_prior` on non-cyclic paths) while abstaining on structureless noise and separated static clusters.

![Rheon v0.10.0 Open 38-Dataset Benchmark Summary](docs/figures/fig0_v0100_open38_benchmark.png)

*Head-to-head accuracy, fate prediction, null calibration, and scaling across the 38-dataset open benchmark.*

## Highlights

- **Zero tuning knobs:** Neighborhood scale, spectral rank, density-gap splitting, loop closure, and terminal fate selection are inferred directly from the data.
- **Exact symmetries:** Commuting-basis registration and component isolation enforce exact invariance to row/column shuffles, duplicate rows, rotations, reflections, shifts, and scaling (0.0000 max diff across 5 real datasets up to 5,069 cells).
- **Group-by-group certification & closed-loop homology:** Density-gap partitioning (`gaps.py`), per-cell spectral evidence (`support.py`), and closed-loop homology (`topology.py`) separate active trajectories from static clusters and eliminate compositional count-null false calls (0/288 vs 11/288 in v0.9.7).
- **Exact out-of-sample transfer:** `transform()` maps new cells onto frozen fitted fields without reference drift and reports exact full-conformal density percentiles (`p_id`).

## What's new in v0.10.0

Rheon v0.10.0 replaces v0.9.7's 496-landmark subsampling with an exact-observation geometric operator, group-by-group density-gap certification (`gaps.py`), closed-loop homology (`topology.py`), exact full-conformal query calibration, and a majority-retention (zero-tuning) terminal sink law.

On the 38-dataset open benchmark, v0.10.0 improves over v0.9.7 in rooted Spearman (0.6787 to 0.6961), distance correlation (0.5096 to 0.5344), unsigned unrooted correlation (0.4967 to 0.6224), and paired fate AUROC on shared multi-fate datasets (0.8341 to 0.8560, n = 17).

Incumbent misses fall from 12 to 8 and compositional count-null false calls drop from 11/288 to 0/288.

Across incumbents on paired open datasets, v0.10.0 achieves higher mean scores and win rates than Scanpy DPT, Slingshot, and Palantir (with 95% bootstrap intervals overlapping zero except Slingshot fate AUROC), and is level with CellRank 2 (0.8360 vs 0.8342, 5W/5T/6L across 16 shared datasets).

| Benchmark | Metric | v0.9.7 | Rheon v0.10.0 |
|---|---|---:|---:|
| Open suite 38 datasets: rooted Spearman & distance correlation | Mean Spearman / cor dist | 0.6787 / 0.5096 | 0.6961 / 0.5344 |
| Open suite 38 datasets: unrooted unsigned & signed Spearman | Abs / signed Spearman | 0.4967 / 0.1760 | 0.6224 / -0.0111 |
| Open suite 38 datasets: paired fate AUROC (17 shared) & multi-fate coverage | Paired AUROC / datasets | 0.8341 / 22 | 0.8560 / 25 |
| Open suite 38 datasets: rooted abstentions & incumbent misses | Abstentions / misses | 6 / 12 | 5 / 8 |
| Open suite shared root distance: Spearman (37 shared) & cor dist (30 shared) | Shared Spearman / cor dist | 0.7677 / 0.5604 | 0.7592 / 0.5395 |
| C. elegans embryo (89,701 cells): Spearman & fate AUROC | Spearman / fate AUROC | 0.7045 / 0.8770 | 0.7463 / 0.9066 |
| Depth nulls: Poisson (15), 20x raw/norm/bin (30), counts-only (10), 288-grid, mixed-size (10) | False calls | 0 / 0 / 0 / 0 / 0 / 11 / 0 | 0 / 0 / 0 / 0 / 0 / 0 / 0 |
| Shuffle nulls: 5-dataset max diff, square (24), phase (24), row-reverse root dist (38) | Diff / failures | 3.5616e-13 / 0 / 0 / 0 | 0.0000 / 0 / 0 / 0 |
| Seed stability: 20-dataset 5-seed flip share & Marques 10-seed max delta | Flip share / max delta | 0.0000 / 0.0000 | 0.0000 / 0.0000 |
| Role-swap null: Jurkat A->B / B->A (n=1,000, nominal 0.05) & asymmetry | Rate / rate / diff | 0.0590 / 0.0290 / 0.0300 | 0.0600 / 0.0490 / 0.0110 |
| Structureless nulls: Gaussian (120-100k, 58), static (35), FACS+Zheng (16), kNN vel (15) | Total false calls / 124 | 0 | 0 |
| Small-N 5-cluster stress (100x5, 20 seeds each): 4 / 5 / 6 / 8 SD | False calls / 20 | 0 / 0 / 1 / 0 | 3 / 1 / 0 / 0 |
| Tight 5-group recipe (40-100 cells): public seed (4.7-5.7 SD) & 20 fresh seeds (3.2-6.2 SD) | False calls | 0 / 0 | 0 / 11 |
| NVIDIA L4 GPU scaling: 10k (3 runs) / 50k (3 runs) / 200k (1 run) fit time | Seconds | 1.47 / 1.67 / 1.92 | 10.57 / 66.19 / 990.81 |
| NVIDIA L4 GPU transform: 10k / 50k (10k query) & 200k (1k query) | Milliseconds | 8.83 / 14.12 / 6.97 | 10450.70 / 45401.29 / 91623.62 |
| 4-vCPU scaling: 10k (3 runs) / 50k (1 run) fit time | Seconds | 1.21 / 3.04 | 13.80 / 228.62 |
| 4-vCPU transform: 10k / 50k (10k query) | Milliseconds | 21.92 / 21.05 | 9695.96 / 81295.32 |

### Paired open-suite comparison against incumbents (v0.10.0)

| Incumbent | Rooted Spearman (paired mean / W-T-L) | Distance correlation (paired mean / W-T-L) | Fate branch AUROC (paired mean / W-T-L) |
|---|---:|---:|---:|
| Scanpy DPT | 0.6961 vs 0.6149 (22-10-6) | 0.5344 vs 0.4602 (21-5-8) | — |
| Slingshot | 0.6947 vs 0.6205 (20-11-6) | 0.5344 vs 0.4947 (22-3-9) | 0.8155 vs 0.7704 (11-6-4) |
| Palantir | 0.6899 vs 0.6329 (21-11-4) | 0.5286 vs 0.5092 (19-7-7) | 0.8225 vs 0.7489 (3-1-1) |
| CellRank 2 | — | — | 0.8360 vs 0.8342 (5-5-6) |

*Win/tie/loss counts use a 0.02 tie band on paired datasets where both methods score; 95% bootstrap intervals overlap zero except Slingshot fate AUROC.*

*Unpaired fate AUROC across all multi-fate datasets is 0.8177 (n = 25) vs 0.8303 (n = 22) in v0.9.7; 8 datasets gained fate scores and 5 lost them (`dyn_gold_beta_zhang`, `dyn_gold_human_embryos_petropoulos` [6 to 1], `dyn_gold_mesoderm_loh`, `dyn_syn_dyntoy_disconn_1`, `dyn_syn_splatter_bifurc_1`).*

## How it works

1. **Exact denoising and frame canonicalization.** Random-matrix singular-value thresholding estimates the signal subspace and noise variance, while reflection-witness commuting-basis registration enforces exact symmetry invariance.
2. **Per-component isolation and density-gap certification.** Multiplicity-aware `tract_size(n)`-NN partitioning isolates disconnected components, `gaps.py` separates clusters from bridges via gap odds, `support.py` certifies per-cell spectral evidence, and Marchenko–Pastur checks reject compositional depth artifacts.
3. **Diffusion kinetics and closed-loop homology.** Adaptive symmetric transport builds a sparse reversible operator with Householder stationary-deflation harmonics and a closed-loop homology cycle detector (`topology.py`) restricted to continuous groups.
4. **Arrival time and terminal sinks.** Scale-free arrival solvers integrate pseudotime and exact unsmoothed log-Green `root_distance_`, while a majority-retention (zero-tuning) sink rule and interior-tip barriers identify terminal fates, branchpoints, and absorption probabilities.
5. **Block-wise drivers and full-conformal transfer.** Switch genes are ranked near branch boundaries in O(n) block-wise memory (`drivers.py`), and frozen local interpolation projects unseen cells with exact full-conformal density percentiles (`p_id`).

## Installation

```bash
pip install rheon-sc
```

With AnnData and Scanpy support:

```bash
pip install "rheon-sc[anndata]"
```

## Quickstart

```python
import numpy as np
from rheon import Rheon, embed_anndata

model = Rheon(device="auto")  # auto-uses CUDA GPU when available, else vectorized CPU
model.fit(X_pca)              # unrooted discovery, or pass root=root_idx / time_labels=t

pseudotime = model.pseudotime_    # certified (NaN on static / abstained cells)
root_dist  = model.root_distance_ # unsmoothed first-passage distance when root= is given
phase = model.cyclic_phase_
fates = model.fate_probs_
vel   = model.velocity_           # geometric flux drift on non-cyclic paths (not measured RNA velocity)
div   = model.growth_rate_        # geometric flux divergence (not measured proliferation)

# Zero-drift out-of-sample projection with exact full-conformal density p-values
projected = model.transform(X_new)
p_id = projected["p_id"]

# AnnData integration (writes obs/obsm/uns keys in place)
embed_anndata(adata, use_rep="X_pca", root_cluster_key="cell_type", root="Stem")
```

## Limitations & transparent tradeoffs

- **Closed-cycle velocity & circulating priors:** In v0.10.0, `velocity_` and `velocity_prior` follow the non-cyclic clock gradient and do not circulate around closed rings (alignment 0.01 vs 0.99 in v0.9.7; circulating prior weight 0.00 vs 0.82–0.93; unrooted ring fates 2–3 vs 0). `cyclic_phase_` remains accurate; circulating Hodge cycle velocity is queued for v0.11.0.
- **Tight overlapping static clusters vs v0.9.7:** v0.10.0 eliminates false calls on `counts_null_288` (11/288 to 0/288), depth ramps without counts (12/36 to 0/36; 12/72 to 0/72 overall including count-guided runs), sphere surfaces (8/8 to 0/8), and standard structureless nulls (0/124), and sharply reduces 5.5–8 SD clusters (0/120 vs 2/120 paired; 4/96 equal >=5.5 SD and 6/144 random >=6 SD remain in the broader unseen suite).
- **Tight 4–5 SD overlap rates:** On the public 5-group recipe (`c5_ov`, 40–100 cells/group; public seed=55 spans 4.7–5.7 SD and is 0/1 in both), 20 fresh seeds (3.2–6.2 SD, mean 4.9 SD) fire on 11/20 (independent audit: 13/20; unseen 40-seed check: 20/40) vs 0/20 in v0.9.7. Equal 5-cluster 4/5 SD stress fires on 3/20 and 1/20 vs 0/20 in v0.9.7 (3–8 equal groups at 4–5 SD: 32/120 vs 0/120).
- **Unseen 2,952-dataset stress suite (vs earlier unreleased v0.10.0 build; v0.9.7 not run):** Nothing-to-call false calls fell from 320/1032 to 85/1032 and false cluster-ring loops fell from 38/240 to 7/240, while unseen sorted-type mixtures rose from 3/234 to 16/234.
- **Missed-trajectory regimes vs v0.9.7:** Global multiplicity scaling (`log2(1 + x F)` in `gaps.py`) can silence a small path beside a much larger static population: a 150-cell path beside 1,500 static cells is found in 1/6 runs vs 6/6 in v0.9.7 (6/6 beside 450 static cells).
- **Additional recall gaps vs v0.9.7:** Count-simulated trajectories (12/24 vs 24/24), symmetric 4-way forks (4/8 vs 8/8), unrooted equal-arm Y (`|rho|` 0.74 vs 1.00), and small noisy rings (`N=150, noise=0.20`: 5D 7/12 and 20D 11/12 vs 12/12) have lower recall than v0.9.7.
- **Large-N fit scaling in exact all-cell mode:** Removing 496-landmark subsampling lowers full-eval peak VRAM (1161.6 to 863.6 MB) but increases `fit()` time: 10.57 +/- 0.51 s at 10k, 66.19 +/- 3.27 s at 50k, and 990.81 s (single run, 11.30 GB) at 200k on NVIDIA L4; 13.80 +/- 0.62 s at 10k and 228.62 s (single run) at 50k on 4 vCPU.
- **Query transform latency:** Exact full-conformal calibration and all-cell projected neighbor search increase `transform()` latency to 10450.70 / 45401.29 / 91623.62 ms on L4 and 9695.96 / 81295.32 ms on 4 vCPU. Streaming and indexed acceleration are planned for v0.11.0.
- **Unrooted orientation sign:** Without `root=`, `time_labels=`, or `potency_prior=`, trajectory direction is identifiable only up to global sign; unsigned unrooted `|Spearman|` rises to 0.6224 (+0.1257), while signed unrooted Spearman is -0.0111.
- **Abstentions among declined datasets:** `dyn_gold_mesoderm_loh` (0.9382 to 0; in an earlier unreleased v0.10.0 build, the call survived within-group shuffling in 12/12 draws, not tested on v0.9.7), `dyn_syn_dyntoy_linear_1` (0.9970 to 0), `dyn_syn_dyntoy_disconn_2` (0 to 0), and `dyn_gold_macro_saliba` (60 cells, 2 components) abstain in `pseudotime_`.
- **Real miss on `dyn_syn_dyntoy_disconn_1`:** `dyn_syn_dyntoy_disconn_1` (0.9785 to 0) is a real miss: it has genuine internal order but abstains once multi-group multiplicity is paid for (`root_distance_` still scores 0.9174).
- **Root-distance behavior:** With `root=`, `root_distance_` orders 3 of the 5 declined datasets (`mesoderm_loh` 0.8192, `dyntoy_disconn_1` 0.9174, `dyntoy_linear_1` 0.8676); `dyntoy_disconn_2` scores 0.0145 and `macro_saliba` leaves its 45-cell non-root component `NaN`.
- **Shared `root_distance_` trade vs v0.9.7:** Across shared datasets, `root_distance_` Spearman is 0.7592 vs 0.7677 (n = 37) and distance correlation is 0.5395 vs 0.5604 (n = 30, 11W/7T/12L).
- **4-copy disconnected scale invariance:** On four well-separated copies of `marques2016_oligodendrocyte`, copy-0 pseudotime order is copy-invariant (Spearman 1.0000, max abs diff 0.0000), while total fate count went 2 to 11 (vs 8 expected).
- **Pure 1D paths & removed WFR solver:** Pure 1D straight lines and flat sheets abstain in `pseudotime_` while returning `root_distance_` when rooted. The separate v0.9.x multi-timepoint WFR transport solver was removed (`time_labels` now orients direction).
- **Closed-loop homology & `dyntoy_cyclic_2`:** Closed-loop homology cuts false sheet loops 4.7x (28/204 to 6/204 vs the earlier v0.10.0 loop engine) and loses the loop call on `dyntoy_cyclic_2`, which retains Spearman 0.9226 and fate AUROC 0.7466.
- **Internal constants audited at 0.5x and 2x:** v0.10.0 retires 22 of v0.9.7's 24 legacy cliff rows (retaining 2 in `drivers.py` and `counts_null.py`). A fresh 58-row 0.5x/2x sweep of `gaps.py`, `support.py`, and `topology.py` finds 21 sensitive rows (9/22, 11/17, 1/19), for 23 tracked openly for v0.11.0.

<details>
<summary>Internal constants audit (23 audited sensitive rows tracked for v0.11.0)</summary>

Rheon exposes zero tuning knobs in its public API. In a fresh 58-row 0.5x/2x perturbation sweep of `gaps.py`, `support.py`, and `topology.py` plus 2 retained legacy rows (`drivers.py`, `counts_null.py`), 23 rows are sensitive and remain tracked openly for future canonicalization:

| Module | Audited sensitive / swept rows | Role |
|---|---:|---|
| `topology.py` | 1 / 19 (down from 4 legacy rows) | Closed-loop homology birth grid (0 official nulls at 0.5x/2x) |
| `gaps.py` | 9 / 22 | Density-gap ball/slice odds and group splitting (0 official nulls at 0.5x/2x) |
| `support.py` | 11 / 17 | Two-view spectral evidence and 1-bit certification (2 rows trigger official nulls when halved) |
| `drivers.py` | 1 retained legacy row | Silverman 1.06 kernel factor & branch decision-zone envelope |
| `counts_null.py` | 1 retained legacy row | Tracy–Widom / Marchenko–Pastur bulk-excess significance floor |

Other rewritten modules (`arrival.py`, `fate.py`, `graph.py`, `orientation.py`, `geometry.py`, `kinetic.py`) have not yet been individually 0.5x/2x-swept and will be audited in v0.11.0.

</details>

## Citation

See [CITATION.cff](CITATION.cff), or use:

```bibtex
@software{tarashansky2026rheon,
  author  = {Tarashansky, Alexander},
  title   = {Rheon: Splicing-Free Manifold Flow, Pseudotime, and Cell-Fate Inference},
  version = {0.10.0},
  year    = {2026},
  url     = {https://github.com/openevidence/rheon}
}
```

## License

MIT License. Copyright (c) 2026 Alexander Tarashansky, OpenEvidence.
