# Rheon

[![PyPI version](https://img.shields.io/pypi/v/rheon-sc.svg)](https://pypi.org/project/rheon-sc/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Rheon is a zero-tuning-knob single-cell trajectory, fate, and Hodge velocity library. It certifies whether a cell manifold contains genuine ordered progression or closed cycles before fitting pseudotime, terminal fates, branchpoints, circulating velocity, and switch-gene statistics.

On standard structureless inputs, single-type Poisson depth nulls, and round-noise clusters, Rheon abstains instead of fabricating paths (uneven cluster noise and multi-type varying-depth mixtures remain open limitations below).

Outputs are invariant to row order, column order, rotations, uniform scaling, and random seeds (an unoriented loop's velocity and growth sign may reflect under a mirror image).

![Rheon v0.12.0 master benchmark plate](docs/figures/fig0_v0120_open38_benchmark.png)

## What is new in v0.12.0

- **Exact all-cell million-cell GPU scaling:** A `4 log2(n)` mesh, exact CuPy CUDA search, Hutch++ carried modes, single-copy reversible transfers, and paged device spectra run exact all-cell 1,000,000 x 50 H100 fits under 2.5 minutes (70.99 s helix, 3.89 GB VRAM, 5.97 GiB host, Spearman 0.9992; pre-v0.10 landmark approximations ran in seconds) and cut 200k L4 fits 125.8 to 24.0 s (5.23x).
- **Round-noise five-cluster false calls eliminated:** A scale-invariant walk certification law and conditional center solver cut five-cluster false calls on round (isotropic) noise from 17/101 to 0/101 (wider 3/5/8-cluster grid: 66/320 to 0/320) while keeping 0/353 depth and 0/128 standard nulls. Uneven per-axis noise (94/480 to 73/480) and Poisson multi-type depth mixtures remain open limitations below.
- **Real-data `root_distance_` and *C. elegans* `pseudotime_` gains:** Open-38 `root_distance_` rises 0.7392 to 0.7771 (+0.019 on the 37 datasets finite in v0.11.0; macrophage moved from uncomputed to 0.750). On 20 real developmental datasets used during design (2 overlapping open-38), 3-root Spearman rises 0.4596 to 0.5380 (distance corr 0.2537 to 0.3609).
- ***C. elegans* 89.7k `pseudotime_` and GPU/CPU speedup:** Rooted `pseudotime_` Spearman jumps 0.7463 to 0.7838 (73.3 to 25.0 s on L4, VRAM 3.55 to 0.74 GB; CPU 192.9 to 127.8 s), while `root_distance_` shifts 0.7736 to 0.7572.
- **Exact excess-mass terminal fates & neighborhood-averaged `velocity_`:** Exact fate counts on 30 unseen multi-topology trajectories rise 23/30 to 30/30 (`PYTHONHASHSEED=0`; 150/180 to 179/180 across 6 hash seeds; 1-to-1 AUROC 0.9913). Tract averaging lifts noisy-tree `velocity_` cosine from 0.4432 to 0.7514 (1,200 cells) and 0.4240 to 0.6982 (4,000 cells).
- **Transparent open-38 tradeoffs:** Open-38 `pseudotime_` shifts 0.6961 to 0.6645, incumbent misses move 8 to 10, abstentions move 5 to 6 (2 new: `dyntoy_bifurc_1` and `cellbench_sc1`; 1 recovered), and paired 16-dataset fate AUROC drops 0.8533 to 0.8032.
- **PC-count & CPU transform notes:** Count forks/trees called across 20/30/50 PCs drop 324 to 248 of 360 (111/109/104 to 96/68/84 of 120; consistent 112 to 54 of 120); 4-thread CPU `transform()` is about the same (warm 2-5% faster; 10k first call +4% within spread, 50k first call 8% faster).

## Installation

```bash
pip install rheon-sc
```

Optional extras for AnnData or GPU acceleration (`[gpu]` targets CUDA 12 via `torch>=2.1,<2.11` plus `cupy-cuda12x` on Linux, providing all nine `.cu` CUDA kernels; use `[cuda12]` for explicit CUDA 12 CuPy + PyTorch):

```bash
pip install "rheon-sc[anndata]"
pip install "rheon-sc[gpu]"
pip install "rheon-sc[cuda12]"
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

### Open 38-dataset & 20 design-set developmental suites

All v0.11.0 and v0.12.0 numbers below were measured side by side in the same serverless GPU container image. On open-38, `root_distance_` Spearman rises +0.0379 across all 38 datasets (+0.019 on the 37 datasets finite in v0.11.0; macrophage moved from uncomputed to 0.750) while running 1.25x faster on L4.

On 20 real developmental datasets used during design (2 overlapping with open-38), 3-root mean `root_distance_` Spearman rises +0.078 (95% CI -0.014 to +0.205; earliest 0.35->0.34, central 0.54->0.65, random 0.48->0.62) and distance correlation rises +0.107.

| Metric | v0.11.0 | v0.12.0 |
|---|---:|---:|
| Open-38 root distance Spearman (n=38) | 0.7392 | 0.7771 |
| Open-38 shared root distance Spearman (n=37) | 0.7592 | 0.7779 |
| Open-38 rooted pseudotime Spearman (n=38) | 0.6961 | 0.6645 |
| Open-38 distance correlation (n=34) | 0.5344 | 0.5114 |
| Open-38 unrooted abs Spearman (n=38) | 0.6224 | 0.5969 |
| Open-38 incumbent misses (of 38) | 8 | 10 |
| Open-38 terminal fate AUROC (n=25 / 17) | 0.8177 | 0.8111 |
| Open-38 paired terminal fate AUROC (n=16) | 0.8533 | 0.8032 |
| Open-38 branch-label 1-to-1 fate AUROC (n=36) | 0.6723 | 0.6060 |
| Open-38 abstained datasets (of 38) | 5 | 6 |
| Open-38 total wall time on L4 (s) | 429.13 | 342.03 |
| Design-set 20 real trajectories 3-root Spearman | 0.4596 | 0.5380 |
| Design-set 20 real trajectories 3-root distance corr | 0.2537 | 0.3609 |
| C. elegans 89.7k pseudotime Spearman | 0.7463 | 0.7838 |
| C. elegans 89.7k root distance Spearman | 0.7736 | 0.7572 |
| C. elegans 89.7k fate AUROC | 0.9066 | 0.8938 |
| Unseen multi-topology exact fate count (of 30) | 23 | 30 |
| Unseen multi-topology 1-to-1 fate AUROC (n=24) | 0.9911 | 0.9913 |
| Noisy 1,200-cell tree velocity cosine | 0.4432 | 0.7514 |
| Noisy 4,000-cell tree velocity cosine | 0.4240 | 0.6982 |

Paired head-to-head comparisons of Rheon v0.12.0 on each incumbent's exact shared open-38 subset (win/tie/loss tolerance `tie_tol = 0.02`):

| Paired Comparison (v0.12.0) | Shared n | Rheon v0.12.0 | Incumbent | Delta | W / T / L |
|---|---:|---:|---:|---:|---:|
| Root distance Spearman vs Scanpy DPT | 38 | 0.7772 | 0.6149 | +0.1623 | 24/12/2 |
| Root distance Spearman vs Slingshot | 37 | 0.7777 | 0.6205 | +0.1572 | 21/12/4 |
| Root distance Spearman vs Palantir | 36 | 0.7756 | 0.6329 | +0.1427 | 19/14/3 |
| Pseudotime Spearman vs Scanpy DPT | 38 | 0.6645 | 0.6149 | +0.0496 | 24/7/7 |
| Pseudotime Spearman vs Slingshot | 37 | 0.6613 | 0.6205 | +0.0408 | 20/9/8 |
| Pseudotime Spearman vs Palantir | 36 | 0.6555 | 0.6329 | +0.0226 | 20/10/6 |
| Distance correlation vs Scanpy DPT | 34 | 0.5114 | 0.4602 | +0.0512 | 22/3/9 |
| Distance correlation vs Slingshot | 34 | 0.5114 | 0.4947 | +0.0167 | 22/3/9 |
| Distance correlation vs Palantir | 33 | 0.5049 | 0.5092 | -0.0043 | 20/4/9 |
| Fate AUROC vs CellRank 2 | 13 | 0.7976 | 0.8270 | -0.0294 | 3/3/7 |
| Fate AUROC vs Slingshot | 16 | 0.8059 | 0.7868 | +0.0191 | 7/6/3 |
| Fate AUROC vs Palantir | 5 | 0.8252 | 0.7489 | +0.0763 | 2/2/1 |

### Exact GPU, CPU & million-cell scaling (zero subsampling)

Paired L4 GPU and 4-thread CPU timings run in fresh OS subprocesses inside the same container image (mean +/- SD across 3 repeats at 10k and 50k GPU; single runs at 50k CPU, 89.7k, 200k, and 1M H100). CPU vs L4 GPU parity on v0.12.0 is exact (`pseudotime_` max diff 0.0, `p_id` max diff 0.0, `velocity_` max diff 1.65e-15).

| Workload | v0.11.0 | v0.12.0 | Speedup |
|---|---:|---:|---:|
| L4 GPU 10k fit (s, 3 repeats) | 7.78 ± 1.94 | 4.95 ± 3.32 | 1.57x |
| L4 GPU 10k transform 10k warm (ms, 3 repeats) | 208.0 ± 12.4 | 128.8 ± 4.0 | 1.61x |
| L4 GPU 50k fit (s, 3 repeats) | 20.15 ± 1.41 | 7.59 ± 1.48 | 2.65x |
| L4 GPU 50k transform 10k warm (ms, 3 repeats) | 627.0 ± 3.5 | 297.2 ± 11.7 | 2.11x |
| L4 GPU 200k helix fit (s, single run) | 125.78 | 24.04 | 5.23x |
| L4 GPU 200k helix transform 1k warm (ms, single run) | 572.6 | 416.9 | 1.37x |
| L4 GPU 200k fork fit (s, single run) | 175.49 | 58.43 | 3.00x |
| L4 GPU 200k Gaussian null fit (s, single run) | 101.67 | 12.36 | 8.23x |
| L4 GPU C. elegans 89.7k fit (s, single run) | 73.34 | 25.04 | 2.93x |
| CPU 4-thread 10k fit (s, 3 repeats) | 5.54 ± 0.69 | 4.09 ± 0.12 | 1.35x |
| CPU 4-thread 50k fit (s, single run) | 52.22 | 27.13 | 1.92x |
| CPU 4-thread C. elegans 89.7k fit (s, single run) | 192.86 | 127.75 | 1.51x |

Exact all-cell 1,000,000 x 50 fits on a single NVIDIA H100 complete under 2.5 minutes with zero subsampling (v0.11.0 timed out at 450 s on an independent 1M benchmark using a different path and container; pre-v0.10 landmark approximations ran 1M in seconds):

| Million-Cell Exact H100 Workload (1,000,000 x 50) | Fit (s) | Warm 1k Query (ms) | Host VmHWM (GiB) | Peak VRAM (GB) | Result |
|---|---:|---:|---:|---:|---|
| 1M release helix | 70.99 | 1447.6 | 5.97 | 3.89 | Spearman 0.9992, 1 fate |
| 1M noisy fork | 141.72 | 1628.4 | 5.74 | 5.62 | Spearman 0.9448, 2 fates |
| 1M pure Gaussian null | 34.70 | n/a | 3.68 | 3.92 | Abstained (0 false calls) |

Host peak RAM (`VmHWM`) drops sharply on large fits: 200k L4 helix drops 10.71 to 5.84 GiB, and 200k L4 fork drops 11.94 to 2.13 GiB (VRAM 9.92 to 1.07 GB; v0.11.0 200k VRAM varies 6.4-9.9 GB across runs, a 5.9-9.2x saving).

On 89.7k *C. elegans*, L4 host RAM drops 7.98 to 5.80 GiB (VRAM 3.55 to 0.74 GB) and CPU host RAM drops 6.57 to 4.83 GiB.

### Closed-cycle Hodge velocity, velocity-prior power & heteroscedastic switch genes

All v0.11.0 Hodge circulation, velocity-prior, and HC3 switch-gene invariants are preserved, with tract-averaged `velocity_` lifting alignment on closed rings, exit branches, and non-uniform density loops:

| Capability Check | v0.11.0 | v0.12.0 |
|---|---:|---:|
| Closed ring abs alignment (10 seeds) | 0.9553 | 0.9920 |
| Closed ring same-way cell share | 1.0000 | 1.0000 |
| Ring with exit branch end state, no prior (of 40) | 40 | 40 |
| Ring with exit branch tail cosine, no prior | 0.7814 | 0.8957 |
| Ring + exit + prior end state at tip (of 12) | 12 | 12 |
| Ring + exit + prior backwards pseudotime (of 12) | 0 | 0 |
| Ring + exit + prior mean branch cosine | 0.8077 | 0.9058 |
| Rooted ring + exit + prior branch cosine (9 runs) | 0.8466 | 0.9253 |
| Uneven 7:1 / 55:1 loop velocity accepted (of 16) | 16 / 12 | 16 / 12 |
| Converging closed-outline circulating velocity (of 24) | 0 | 0 |
| Merging diamond + tail certified / reversed (of 60) | 60 / 0 | 60 / 0 |
| Merging diamond + tail exact tip end state (of 60) | 40 | 32 |
| Unequal 25/35% routes false circulation (of 96) | 0 | 0 |
| Unequal 25/35% routes reversed uncertified (of 96) | 24 | 25 |
| Scattered circulating loop circulation flag (of 32) | 31 | 31 |
| Small exit branch (15-100 cells) backwards & clock-id (of 96) | 0 | 0 |
| Small exit branch (15-100 cells) uncertified backwards (of 96) | 67 | 67 |
| Small exit branch uncertified backwards velocity (of 48) | 22 | 27 |
| Density-gradient loop growth smoothed Spearman (48 loops) | 0.8229 | 0.8355 |
| Density-gradient loop growth sign flips (of 48) | 1 | 0 |
| Expr-shaped vel noise k=15 FP (of 120) | 6 | 6 |
| Expr-shaped vel noise k=30 FP (of 120) | 7 | 7 |
| Expr-shaped vel noise k=60 FP (of 120) | 19 | 19 |
| Joint `driver_table()` unequal-var FPR / power | 0.0371 / 1.0000 | 0.0371 / 1.0000 |
| Strong unequal-var switch-gene FPR / power | 0.0400 / 0.7490 | 0.0400 / 0.7490 |

### Five-class nulls, uneven-noise stress & PC-count sensitivity

Standard 5-class nulls stay at 0/353 depth and 0/128 structureless/static/FACS/velocity-noise (including 0/12 published Zheng FACS mixtures and 0/1 million-cell H100 Gaussian), and round-noise five-cluster false calls drop 17/101 to 0/101 (wider grid 66/320 to 0/320). Stress tests with uneven per-axis noise, Poisson multi-type depth mixtures, and varying PC counts are shown alongside:

| Null, Stress, or Invariance Check | v0.11.0 | v0.12.0 |
|---|---:|---:|
| Depth-preserving Poisson (n=15) | 0 | 0 |
| Counts depth null suite (n=288) | 0 | 0 |
| Total depth null suite (n=353) | 0 | 0 |
| Row/column shuffle max diff (5 datasets) | 0.0000 | 0.0000 |
| Row-reverse root distance mismatches (n=38) | 0 | 0 |
| Real 20 datasets x 5 seeds flip share | 0.0 | 0.0 |
| Jurkat role-swap asymmetry (1,000/half) | 0.0110 | 0.0110 |
| Standard structureless, static, FACS, vel noise (n=128) | 0 | 0 |
| Five-cluster round noise 12D at 4 SD (n=20) | 9 | 0 |
| Five-cluster round noise 12D at 5 SD (n=20) | 1 | 0 |
| Five-cluster round noise 12D at 6 SD (n=20) | 0 | 0 |
| Five-cluster round noise 12D at 8 SD (n=20) | 0 | 0 |
| Five-cluster round noise tight 3.0-6.3 SD (n=20) | 7 | 0 |
| Wider 3/5/8-cluster grid, round noise (n=320) | 66 | 0 |
| Wider 3/5/8-cluster grid, uneven noise (n=480) | 94 | 73 |
| Five-cluster uneven +/-20% noise 12D 5 SD (n=20) | 4 | 3 |
| Five-cluster uneven +/-20% noise 30D 5 SD (n=20) | 10 | 10 |
| Five-cluster uneven +/-20% noise tight 20D (n=20) | 7 | 7 |
| Poisson static cell types 5x100, counts= passed (n=20) | 16 | 11 |
| Poisson static cell types 8x60, counts= passed (n=20) | 16 | 18 |
| Poisson static cell types 5x300, counts= passed (n=20) | 8 | 10 |
| Poisson single static cell type control (n=40) | 0 | 0 |
| Poisson multi-type constant-depth control (n=40) | 3 | 2 |
| Count forks/trees called at 20 PCs (of 120) | 111 | 96 |
| Count forks/trees called at 30 PCs (of 120) | 109 | 68 |
| Count forks/trees called at 50 PCs (of 120) | 104 | 84 |
| Count forks/trees verdict differs across 20/30/50 PCs (of 120) | 8 | 66 |
| Synthetic binary/log/noisy depth-nuisance grid (n=576) | 73 | 73 |

Note on seed invariance: `random_state` fixes the public RNG while `walk.probes` uses fixed internal seed 0 in normal `fit()` calls; varying `walk.probes` random draws directly across 27 simulated datasets x 6 seeds (162 refits on exact v0.12.0) produced 0/162 verdict, fate-count, or pseudotime flips (max evidence drift 0.19 bits).

## Limitations & design notes

- **Uneven cluster noise & multi-type varying-depth mixtures:** The 0/101 (and 0/320) gain holds for round noise; uneven per-axis noise (73/480) and Poisson static multi-type depth mixtures (10-20/20 with `counts=` passed: 10-18/20 on release seeds, up to 20/20 on alternate seeds) still trigger false calls.
- **Public blood PBMC mixtures (development build, same evidence law):** On 216 public human PBMC runs, 77% ordered over half their cells (vs 95% in v0.9.6), and 28% (16/58) of typed runs spanned multiple lineages.
- **Sensitivity to number of input PCs:** Count forks/trees called across 20/30/50 PCs drop 324 to 248 of 360 (111/109/104 to 96/68/84 of 120; consistent across all three PCs: 112 to 54 of 120).
- **Fewer-PC behavior (development build, same evidence law):** On an earlier build sharing this evidence law, open-37 rooted Spearman varied 0.559-0.661 across 10-50 PCs, and depth-only nulls fired 3, 2, 1, 2 of 18 at 10, 15, 20, 40 PCs (0/18 with all PCs).
- **CuPy CUDA kernel limits:** The fast CuPy contact-search kernels require `k <= 1024` (up to 1,048,576 cells at default tract size) and `d <= 128` columns; inputs above either limit fall back cleanly to chunked PyTorch CUDA search (if installed) or multi-threaded CPU BLAS.
- **Zero tuning knobs, not strictly constant-free:** An 83-row 0.5x/2x sweep on v0.12.0's core finds 42 sensitive fixed constants (9 affect a null/design/tree metric, 33 shift only an official boundary dataset by >= 0.002; 41 flat), plus 2 legacy sensitive constants in `drivers.py`/`counts_null.py` (44 audited sensitive constants total; `online.py`, `orientation.py`, and `variance.py` have not been individually swept yet).
- **Small unrooted exit branches:** On 15-100 cell exit branches without a root, uncertified pseudotime runs backwards in 67/96 runs and uncertified velocity in 27/48 runs (0 certified backwards); check `orientation_identifiable_` or supply `root`.
- **Loop coverage & short closed-outline routes:** Circulation certification requires usable velocity across most of the loop; very short return routes (<5% of a closed outline) can still look like circulation, and unoriented loop signs may reflect under a mirror image.

## License & citation

MIT License (`Copyright (c) 2026 Alexander Tarashansky, OpenEvidence`). See `CITATION.cff` for citation metadata.
