# Rheon

[![PyPI version](https://img.shields.io/pypi/v/rheon-sc.svg)](https://pypi.org/project/rheon-sc/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Rheon is a zero-tuning-knob single-cell trajectory, fate, and Hodge velocity library. It certifies whether a cell manifold contains genuine ordered progression or closed cycles before fitting pseudotime, terminal fates, branchpoints, circulating velocity, and switch-gene statistics.

When data are structureless or driven only by sequencing-depth variation, Rheon abstains instead of fabricating paths. Outputs are invariant to row order, column order, rotations, uniform scaling, and random seeds (except that an unoriented loop's velocity and growth sign may reflect under a mirror image).

![Rheon v0.11.0 master benchmark plate](docs/figures/fig0_v0110_open38_benchmark.png)

## What is new in v0.11.0

- **Exact GPU and CPU acceleration:** GPU-resident cuSPARSE/Krylov operators, Triton FP64 shortlist kernels, and parallel CPU BLAS deliver 1.6-8.0x GPU fit speedups (200k L4: 1004 to 126 s) and 2.5-6.2x 4-thread CPU fit speedups (89.7k *C. elegans*: 1092 to 176 s) with identical open-38 accuracy.
- **Sub-second warm GPU `transform()`:** Fused forward-and-reverse conformal screening runs in 196-607 ms from the second batch onward (32.4-63.6x faster; first batch 424 ms at 10k, 1.51 s at 50k for 10,000 queries, 11.19 s at 200k for 1,000 queries, 8.6-29.8x faster), matching CPU `p_id` bit-for-bit (`max diff = 0.0`).
- **Factored `Velocity` above 64 MiB:** Above 64 MiB (`n * d * 8`), `model.velocity_` returns a sliceable factored `Velocity` (unless multi-component stacked rank `>= d`; a single component always stays factored even when rank `== d`; `.toarray()`, `np.asarray()` raises `TypeError`). A 1M x 36,601 storage test (not a full fit) uses 132.7 MB (393 MiB VmHWM) vs 292.8 GB dense; `embed_anndata()` saves `rheon_velocity_left`/`right`.
- **Closed-cycle Hodge velocity & separate loop flag:** Restores circulating velocity on loops (0.9553 align, 100% same-way, non-zero regular-loop speed) and separates `circulation_identifiable_` (loop) from `orientation_identifiable_` (clock).
- **Exit branches & converging outlines:** On 100-300 cell exit branches with velocity, certifies 12/12 tip fates and 0/12 backwards (0/96 backwards-certified on 15-100 cell branches), keeps 0/24 equal and 0/96 unequal false circulation, and matches v0.10.0 on 60/60 merging diamond+tail (0/60 reversed, 40/60 exact tip).
- **Velocity-noise reduction:** Unit-direction spatial-block testing reduces expression-shaped velocity noise (k=15/30/60: 41/44/53 to 6/7/19 of 120) while accepting 16/16 uneven 7:1 and 12/16 55:1 loops and matching slowing n=60 arcs (16/18).
- **Velocity power & blending tradeoffs:** Small n=60/120 arc+Y power shifts 49->45 and 55->53 of 72, gradient certification shifts 14->8 of 24 equal and 65->41 of 96 unequal routes (reversed 15->24 uncertified), and exit-branch tail cosine without input velocity shifts 0.8434->0.7814 (worst -0.18, 40/40 end states kept), and rooted exit-branch + prior shifts 0.90->0.85 (0.94->0.89 projected).
- **Heteroscedasticity-robust switch genes:** New `driver_table()` (`DataFrame` or `dict`) cuts unequal-variance FPR at 5% from 36.04% (same-gene F-test, 100% power) to 3.71% (100% power, 0.0 drift). Tradeoff: under strong `sd = 0.2 + 3 P^2`, HC3 `score_switch_genes()` cuts FPR 23.4% to 4.0% with power 95.3% to 74.9% (matched-5%-FPR: 82.9% to 78.0%).

## Installation

```bash
pip install rheon-sc
```

Optional extras for AnnData, plotting, or GPU acceleration:

```bash
pip install "rheon-sc[anndata]"
pip install "rheon-sc[gpu]"
```

## Quickstart

### NumPy array

```python
import numpy as np
from rheon import Rheon

rng = np.random.default_rng(0)
t = np.linspace(0.0, 1.0, 300)
X = np.column_stack([3.0 * t, np.sin(np.pi * t), rng.normal(0.0, 0.05, (300, 10))])

model = Rheon().fit(X, root=0)
print(model.abstained_, model.n_fates_, round(float(np.corrcoef(model.pseudotime_, t)[0, 1]), 3))

query = model.transform(X[:20])
print(query["pseudotime"].shape, query["p_id"].min())
```

### AnnData workflow

```python
import anndata as ad
import numpy as np
from rheon import embed_anndata

rng = np.random.default_rng(0)
t = np.linspace(0.0, 1.0, 300)
X = np.column_stack([3.0 * t, np.sin(np.pi * t), rng.normal(0.0, 0.05, (300, 10))])
adata = ad.AnnData(X=X)
adata.obsm["X_rep"] = X

adata, model = embed_anndata(adata, use_rep="X_rep", root=0)
print(list(adata.obs.columns), list(adata.obsm.keys()))
```

## Benchmarks

### Open 38-dataset trajectory suite

All 38 per-dataset metrics in v0.11.0 are identical to v0.10.0 (0/190 differences across 38 datasets x 5 metrics to the 4 decimals stored by the evaluator) while running 1.83x faster on L4 GPU.

| Metric | v0.10.0 | v0.11.0 |
|---|---:|---:|
| Rooted Spearman (n=38) | 0.6961 | 0.6961 |
| Distance correlation (n=34) | 0.5344 | 0.5344 |
| Unrooted abs Spearman (n=38) | 0.6224 | 0.6224 |
| Terminal fate AUROC (n=25) | 0.8177 | 0.8177 |
| Shared root distance Spearman (n=37) | 0.7592 | 0.7592 |
| C. elegans 89.7k Spearman | 0.7463 | 0.7463 |
| C. elegans 89.7k fate AUROC | 0.9066 | 0.9066 |
| Open-38 abstained datasets (of 38) | 5 | 5 |
| Open-38 total wall time on L4 (s) | 791.72 | 433.50 |

Paired head-to-head comparisons on each incumbent's exact shared open subset (where Rheon v0.11.0 matches v0.10.0 identically on every dataset):

| Paired Comparison | Shared n | Rheon v0.11.0 | Incumbent | Delta | W / T / L |
|---|---:|---:|---:|---:|---:|
| Rooted Spearman vs Scanpy DPT | 38 | 0.6961 | 0.6149 | +0.0812 | 22/10/6 |
| Rooted Spearman vs Slingshot | 37 | 0.6947 | 0.6205 | +0.0743 | 20/11/6 |
| Rooted Spearman vs Palantir | 36 | 0.6899 | 0.6329 | +0.0570 | 21/11/4 |
| Distance correlation vs Scanpy DPT | 34 | 0.5344 | 0.4602 | +0.0742 | 21/5/8 |
| Distance correlation vs Slingshot | 34 | 0.5344 | 0.4947 | +0.0397 | 22/3/9 |
| Distance correlation vs Palantir | 33 | 0.5286 | 0.5092 | +0.0195 | 19/7/7 |
| Fate AUROC vs CellRank 2 | 16 | 0.8360 | 0.8342 | +0.0018 | 5/5/6 |
| Fate AUROC vs Slingshot | 21 | 0.8155 | 0.7704 | +0.0451 | 11/6/4 |
| Fate AUROC vs Palantir | 5 | 0.8225 | 0.7489 | +0.0736 | 3/1/1 |

### Exact GPU and CPU scaling (paired in the same container image)

Timings compare v0.10.0 and v0.11.0 in fresh OS subprocesses inside the same container image on NVIDIA L4 and 4 CPU threads (`OMP_NUM_THREADS=4`). Rows at 10k (GPU & CPU) and 50k GPU report mean ± sample SD across 3 repeats; 50k CPU, 200k GPU, and 89.7k *C. elegans* are single runs (spread unknown).

| Workload | v0.10.0 | v0.11.0 | Speedup |
|---|---:|---:|---:|
| L4 GPU 10k fit (s, 3 repeats) | 10.93 ± 1.09 | 7.02 ± 1.71 | 1.56x |
| L4 GPU 10k transform 10k cold (ms, 3 repeats) | 10477.9 ± 58.0 | 424.0 ± 211.8 | 24.7x |
| L4 GPU 10k transform 10k warm (ms, 3 repeats) | 10224.8 ± 276.6 | 196.4 ± 2.6 | 52.1x |
| L4 GPU 50k fit (s, 3 repeats) | 68.12 ± 3.45 | 19.08 ± 0.47 | 3.57x |
| L4 GPU 50k transform 10k cold (ms, 3 repeats) | 44964.7 ± 892.7 | 1509.5 ± 36.7 | 29.8x |
| L4 GPU 50k transform 10k warm (ms, 3 repeats) | 38629.1 ± 827.0 | 607.3 ± 33.7 | 63.6x |
| L4 GPU 200k fit (s, single run) | 1004.07 | 125.70 | 7.99x |
| L4 GPU 200k transform 1k cold (ms, single run) | 96666.6 | 11190.9 | 8.64x |
| L4 GPU 200k transform 1k warm (ms, single run) | 19822.4 | 612.7 | 32.4x |
| L4 GPU C. elegans 89.7k fit (s, single run) | 192.29 | 72.06 | 2.67x |
| CPU 4-thread 10k fit (s, 3 repeats) | 13.16 ± 0.20 | 5.35 ± 0.59 | 2.46x |
| CPU 4-thread 50k fit (s, single run) | 255.20 | 43.74 | 5.83x |
| CPU 4-thread C. elegans 89.7k fit (s, single run) | 1092.15 | 175.90 | 6.21x |

Host peak RAM (`VmHWM`) changes by -14% to +19% across these workloads (+192 to +1,064 MiB on 10k-89.7k fits; -1.49 GiB on 200k L4 fit, from 11.02 to 9.53 GiB). Peak L4 VRAM reaches 1.99 GB on 89.7k *C. elegans* (1,895.3 MiB / 1.99 GB across open-38) and 6.50 GB at 200k.

### Closed-cycle Hodge velocity, velocity-prior power & heteroscedastic switch genes

| Capability Check | v0.10.0 | v0.11.0 |
|---|---:|---:|
| Closed ring abs alignment (10 seeds) | 0.0101 | 0.9553 |
| Closed ring same-way cell share | 0.5020 | 1.0000 |
| Unrooted closed ring end states (10 seeds) | 2.0 | 2.0 |
| Exact regular loop tangent cosine | 0.0000 | 1.0000 |
| Circulating prior min weight (6 runs) | 0.0000 | 1.0000 |
| Circulating prior signed alignment | 0.0000 | 0.9574 |
| Ring with exit branch end state, no prior (of 40) | 40 | 40 |
| Ring with exit branch tail cosine, no prior | 0.8434 | 0.7814 |
| Ring + exit + prior end state at tip (of 12) | 12 | 12 |
| Ring + exit + prior backwards pseudotime (of 12) | 5 | 0 |
| Ring + exit + prior mean branch cosine | 0.1437 | 0.8077 |
| Rooted ring + exit + prior branch cosine (9 runs) | 0.8964 | 0.8466 |
| Uneven 7:1 loop true velocity accepted (of 16) | 0 | 16 |
| Uneven 55:1 loop true velocity accepted (of 16) | 0 | 12 |
| Small n=60 arc and Y velocity accepted (of 72) | 49 | 45 |
| Slowing n=60 arc velocity accepted (of 18) | 16 | 16 |
| Small n=120 arc and Y velocity accepted (of 72) | 55 | 53 |
| Converging closed-outline circulating velocity (of 24) | 0 | 0 |
| Converging closed-outline gradient certified (of 24) | 14 | 8 |
| Merging diamond + tail certified (of 60) | 60 | 60 |
| Merging diamond + tail reversed (of 60) | 0 | 0 |
| Merging diamond + tail exact tip end state (of 60) | 40 | 40 |
| Unequal 25/35% routes false circulation (of 96) | 0 | 0 |
| Unequal 25/35% routes gradient certified (of 96) | 65 | 41 |
| Unequal 25/35% routes reversed (of 96) | 15 | 24 |
| Scattered circulating loop circulation flag (of 32) | 0 | 31 |
| Small exit branch (15-100 cells) backwards & clock-identifiable (of 96) | 0 | 0 |
| Small exit branch (15-100 cells) clock-identifiable (of 96) | 23 | 29 |
| Small exit branch (15-100 cells) uncertified backwards (of 96) | 73 | 67 |
| Small exit branch (15-100 cells) circulation-identifiable (of 96) | 0 | 94 |
| Two-loop re-oriented growth sign errors (of 8) | not tested | 0 |
| Expr-shaped vel noise k=15 FP (of 120) | 41 | 6 |
| Expr-shaped vel noise k=30 FP (of 120) | 44 | 7 |
| Expr-shaped vel noise k=60 FP (of 120) | 53 | 19 |
| Per-fate switch-gene FPR at 5% | 0.0557 | 0.0537 |
| Per-fate switch-gene power | 1.0000 | 1.0000 |
| Strong unequal-var switch-gene FPR at 5% | 0.2344 | 0.0400 |
| Strong unequal-var switch-gene power | 0.9531 | 0.7490 |
| Strong unequal-var matched-5%-FPR power | 0.8291 | 0.7803 |

For joint switch-gene testing across fates, the new `driver_table()` attains 0.0371 FPR at nominal 5% (1.0000 power, 0.0 permutation drift) vs 0.3604 FPR (1.0000 power) for an ordinary equal-variance F-test on the same 1,024 genes.

Under stronger fate-dependent variance (`sd = 0.2 + 3 P^2`), `score_switch_genes()` FPR drops from 0.2344 to 0.0400, while power moves from 0.9531 to 0.7490 (matched-5%-FPR power 0.8291 to 0.7803).

### Five-class null & invariance checks

All standard 5-class nulls stay at 0/353 depth and 0/128 structureless/static/vel-noise, with tight/4-SD five-cluster false calls unchanged from v0.10.0 (9/20 at 4 SD, 7/20 at 3.0-6.3 SD, 0/40 at 6-8 SD).

| Null or Invariance Check | v0.10.0 | v0.11.0 |
|---|---:|---:|
| Depth-preserving Poisson (n=15) | 0 | 0 |
| Counts depth null suite (n=288) | 0 | 0 |
| Row/column shuffle max diff (5 datasets) | 0.0 | 0.0 |
| Row-reverse root distance mismatches (n=38) | 0 | 0 |
| Real 20 datasets x 5 seeds flip share | 0.0 | 0.0 |
| Jurkat role-swap asymmetry (1,000/half) | 0.0110 | 0.0110 |
| Standard structureless, static, FACS, vel noise (n=128) | 0 | 0 |
| Five-cluster 12D at 4 SD (n=20) | 9 | 9 |
| Five-cluster 12D at 5 SD (n=20) | 1 | 1 |
| Five-cluster 12D at 6 SD (n=20) | 0 | 0 |
| Five-cluster 12D at 8 SD (n=20) | 0 | 0 |
| Five-cluster tight 3.0-6.3 SD fresh seeds (n=20) | 7 | 7 |

Five-cluster counts differ from the v0.10.0 README (3 to 9/20 at 4 SD using 12D and new seeds; 11 to 7/20 on tight clusters using fresh seeds 100-119), with identical counts in v0.10.0 and v0.11.0. The 2,952-set unseen stress suite (85/1,032 on v0.10.0) was not rerun for v0.11.0 because trajectory certification math is unchanged.

## Limitations & design notes

- **No dataset-specific tuning knobs, not strictly constant-free:** 23 audited sensitive fixed constants remain from v0.10.0; new implementation constants in v0.11.0 and six rewrite modules have not been individually swept yet.
- **Overlapping discrete mixtures:** Tight five-cluster mixtures at 3-4 SD still trigger false trajectory calls (9/20 at 4 SD, 7/20 on tight 3.0-6.3 SD clusters, 0/40 at 6-8 SD).
- **Loop velocity coverage & short closed-outline routes:** Circulation certification (`circulation_identifiable_`) requires usable velocity across most of the loop (large pure-noise arcs lose certification), and unequal closed-outline routes lose gradient certificates more often under spatial-block testing (65->41 of 96 at 25-35% routes, declining further on shorter routes).
- **Small unrooted exit branches (15-100 cells):** Unrooted branch pseudotime still runs backwards without certification in 67/96 runs (73/96 in v0.10.0; 23->29 certified forward; 0/96 backwards-certified). Check `orientation_identifiable_` or supply a `root` before relying on unrooted branch order.
- **Pure-loop end states & chiral reflection:** An unrooted pure loop reports 2 arbitrary-cut end states (10/10 seeds in both versions) and a pure loop with a certified circulating velocity typically still reports 2 arbitrary-cut end states (1 on a perfectly regular loop); on unoriented loops, `velocity_` and `growth_rate_` sign may reflect under a mirror image.

## License & citation

MIT License (`Copyright (c) 2026 Alexander Tarashansky, OpenEvidence`). See `CITATION.cff` for citation metadata.
