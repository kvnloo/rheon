# Rheon

[![PyPI version](https://img.shields.io/pypi/v/rheon-sc.svg)](https://pypi.org/project/rheon-sc/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Rheon is a zero-tuning-knob single-cell trajectory, fate, and Hodge velocity library. It certifies whether a cell manifold contains genuine ordered progression or closed cycles before fitting pseudotime, terminal fates, branchpoints, circulating velocity, and switch-gene statistics.

On standard structureless inputs, single-type Poisson depth nulls, and round-noise clusters, Rheon abstains instead of fabricating paths (uneven cluster noise and multi-type varying-depth mixtures remain open limitations below).

Outputs are invariant to row order, column order, rotations, uniform scaling, and random seeds (an unoriented loop's velocity and growth sign may reflect under a mirror image).

![Rheon v0.12.0 master benchmark plate](docs/figures/fig0_v0130_benchmark.png)

## What is new in v0.13.0

- **Tract-mean arm separation and terminal fate recovery:** Arms are separated on double-averaged tract-mean coordinates with an exact half-tract persistence law mirrored bit-for-bit on CPU and CUDA. On open multi-terminal datasets (n = 13), unmatched-0.5-filled Terminal Hungarian AUROC rises from 0.7797 to 0.8313 (+5.16 pp; 0.8915 across active sets), terminal anchor hit rate rises from 0.6557 to 0.7564 (+10.07 pp; 0.8939 active), fate Brier score drops 41.5% (0.1126 to 0.0659), fate count MAE drops 20.0% (1.1538 to 0.9231), all-25 fate AUROC rises +7.01 pp (0.6969 to 0.7670), and *C. elegans* 89.7k 36-named-type fate AUROC improves from 0.8967 to 0.9167 (7 to 10 fates). Tradeoff: on the 12 open single-terminal datasets, calling more sub-arms raises anchor hit rate (0.7500 to 0.8333) while increasing single-terminal count MAE (0.5833 to 1.5833) and Brier (0.1571 to 0.2312).
- **Exact megascale GPU and PyTorch-only scaling:** Streaming narrow-window contacts, quartic Chebyshev trace bounds with PSD deflation guards, GPU Newton-BiCGSTAB log-resolvent polishing, and windowed PyTorch CUDA k-NN speed up strictly paired H100 CuPy fits 1.38x to 1.76x (1M helix 49.84 s to 36.22 s; 1M noisy 2-branch fork 178.67 s to 129.73 s with exact 2/2 fates; 200k fork 19.50 s to 12.14 s; 300k disc 26.31 s to 14.96 s), cure the 2M H100 timeout (90.92 s vs > 840 s), and cure the PyTorch-only 1M timeout (175.30 s vs > 840 s; 3.06x faster on 300k disc and 2.17x faster on 200k).
- **Exact all-row count and binary depth nulls:** Eliminated row subsampling in Poisson and binary depth-null operators via matrix-free `O(nnz + n + g)` Lanczos solvers with zero-kernel and low-rank guards, keeping 0 false calls across all 5 null classes including binary 0/1 PCA-only depth ramps at N = 400 (0/10).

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

All v0.12.0 vs v0.13.0 comparisons are strictly paired on identical datasets, cell generators, container images, hardware, and peak host memory (`VmHWM`) in fresh OS subprocesses with zero row subsampling.

### Open-38 ordering and terminal fate recovery (paired v0.12.0 vs v0.13.0)

| Benchmark metric | v0.12.0 | v0.13.0 | Change |
|---|---:|---:|---:|
| Open-38 root distance Spearman (argmin) | 0.7771 | 0.7771 | +0.0000 |
| Open-38 root distance Spearman (medoid) | 0.7945 | 0.7945 | +0.0000 |
| Open-38 root distance Spearman (5 random roots) | 0.7731 | 0.7731 | +0.0000 |
| Open-38 pseudotime Spearman (0-filled on abstentions) | 0.6645 | 0.6645 | +0.0000 |
| Open-38 geodesic distance correlation | 0.5836 | 0.5836 | +0.0000 |
| Open-38 abstentions (of 38) | 6 | 6 | 0 |
| Open multi-terminal (n = 13) fate AUROC (0.5-filled) | 0.7797 | 0.8313 | +0.0516 |
| Open multi-terminal (n = 13) fate AUROC (matched) | 0.8208 | 0.8401 | +0.0193 |
| Open multi-terminal (n = 13) terminal anchor hit rate | 0.6557 | 0.7564 | +0.1007 |
| Open multi-terminal (n = 13) fate Brier score (lower is better) | 0.1126 | 0.0659 | -0.0467 |
| Open multi-terminal (n = 13) fate count MAE (lower is better) | 1.1538 | 0.9231 | -0.2307 |
| Open multi-terminal (n = 13) exact count rate | 0.4615 | 0.3846 | -0.0769 |
| Open all-25 fate AUROC (0.5-filled) | 0.6969 | 0.7670 | +0.0701 |
| Open all-25 fate AUROC (matched) | 0.7182 | 0.7717 | +0.0535 |
| Open all-25 terminal anchor hit rate | 0.7010 | 0.7933 | +0.0923 |
| Open all-25 fate Brier score (lower is better) | 0.1358 | 0.1522 | +0.0164 |
| Open all-25 fate count MAE (lower is better) | 0.8800 | 1.2400 | +0.3600 |
| Open all-25 exact count rate | 0.5200 | 0.2800 | -0.2400 |
| Open single-terminal (n = 12) terminal anchor hit rate | 0.7500 | 0.8333 | +0.0833 |
| Open single-terminal (n = 12) fate Brier score (lower is better) | 0.1571 | 0.2312 | +0.0741 |
| Open single-terminal (n = 12) fate count MAE (lower is better) | 0.5833 | 1.5833 | +1.0000 |
| Open single-terminal (n = 12) exact count rate | 0.5833 | 0.1667 | -0.4166 |
| Synthetic branching trees (n = 15) multi-branch exact rate | 0.6667 | 0.8333 | +0.1666 |
| Synthetic branching trees (n = 15) multi-branch fate AUROC | 0.8456 | 0.8854 | +0.0398 |
| Synthetic linear trees (n = 3) exact count rate | 0.0000 | 0.0000 | +0.0000 |
| C. elegans 89.7k pseudotime Spearman | 0.7838 | 0.7838 | +0.0000 |
| C. elegans 89.7k root distance Spearman | 0.7572 | 0.7572 | +0.0000 |
| C. elegans 89.7k 36-named-type fate AUROC (best mean) | 0.8967 | 0.9167 | +0.0200 |
| C. elegans 89.7k 36-named-type fate AUROC (Hungarian 0.5-filled) | 0.5935 | 0.6291 | +0.0356 |
| C. elegans 89.7k 36-named-type fate AUROC (Hungarian matched) | 0.9806 | 0.9648 | -0.0158 |

### Null calibration (5 null classes, paired v0.13.0)

| Null class and suite | False calls |
|---|---:|
| Class 1: Poisson depth-preserving null (10 real UMI seeds) | 0 / 10 |
| Class 1: 20x rising depth ramp at N = 400 (all 6 modes incl. binary 0/1 PCA-only) | 0 / 60 |
| Class 1: 20x rising depth ramp at N = 2,000 (raw counts=None and counts=C, log-norm, bin 0/1 with counts) | 0 / 40 |
| Class 1: Genuine raw-count 3x binomial thinning (CD19+ B and Jurkat) | 0 / 6 |
| Class 2: Row/column permutation drift and unit-square nulls | 0.0 max drift, 0 / 24 |
| Class 3: Real-data 5-seed stability flips | 0 / 11 |
| Class 4: Root-exchange mismatches and Jurkat A/B swap rate | 0 / 5 (p_id 0.060 / 0.049) |
| Class 5: Structureless clouds (94 static/cluster, 320 5-cluster, 10 pure FACS, 2 300k disc) | 0 / 426 |

### Runtime and peak memory scaling (strictly paired exact all-cell fits, zero subsampling)

| Workload | v0.12.0 (s) | v0.13.0 (s) | Peak host RSS (GiB) | Peak VRAM (GiB) |
|---|---:|---:|---:|---:|
| H100 CuPy 200k x 50 helix fit (paired) | 13.58 | 9.25 | 5.70 | 0.72 |
| H100 CuPy 1M x 50 helix fit (paired) | 49.84 | 36.22 | 7.19 | 3.11 |
| H100 CuPy 1M x 50 noisy helix fit (2 repeats mean) | 80.11 | 53.80 | 4.42 | 0.47 |
| H100 CuPy 2M x 50 helix fit (paired) | > 840 (timeout) | 90.92 | 9.23 | 7.03 |
| H100 CuPy 200k x 50 2-branch fork (fate AUROC 1.0000) | 19.50 | 12.14 | 2.64 | 0.10 |
| H100 CuPy 1M x 50 noisy 2-branch fork (2/2 fates, AUROC 0.9996) | 178.67 | 129.73 | 8.01 | 1.22 |
| H100 CuPy 300k uniform disc null (paired, 0 false calls) | 26.31 | 14.96 | 6.47 | 1.82 |
| H100 CuPy C. elegans 89.7k fit (4 repeats mean) | 18.83 | 18.14 | 6.21 | 0.75 |
| H100 PyTorch-only C. elegans 89.7k fit (no CuPy) | 20.76 | 24.78 | 5.71 | 0.77 |
| H100 PyTorch-only 200k x 50 helix fit (no CuPy) | 54.40 | 25.11 | 6.12 | 1.95 |
| H100 PyTorch-only 1M x 50 helix fit (no CuPy) | > 840 (timeout) | 175.30 | 13.84 | 10.71 |
| H100 PyTorch-only 300k uniform disc null (no CuPy) | 159.30 | 52.08 | 8.63 | 8.38 |
| CPU 8-vCPU 20k x 50 helix fit (paired) | 7.04 | 6.63 | 0.60 | 0.00 |
| CPU 8-vCPU 50k x 50 noisy helix fit (3 repeats mean) | 21.88 | 27.76 | 1.15 | 0.00 |

## Limitations & design notes

- **Single-terminal precision vs multi-terminal recall trade:** On the 12 open single-terminal trajectories, tract-mean arm separation raises anchor hit rate (0.7500 to 0.8333) while increasing single-terminal count MAE (0.5833 to 1.5833) and Brier score (0.1571 to 0.2312). On multi-terminal trajectories (n = 13), it delivers +5.16 pp fate AUROC (+10.07 pp anchor hit, -41.5% Brier, -20.0% count MAE), and on 1M noisy 2-branch forks it fixes v0.12.0's over-called 3 fates to exact 2 fates.
- **CPU 50k fit overhead from `fronts()`:** On 8-vCPU CPU, the extra tract-mean neighborhood search in `fronts()` adds +5.88 s on 50k x 50 (21.88 s to 27.76 s across 3 paired repeats) and +0.199 s mean across the 37 small open CPU datasets (0.964 s to 1.163 s), while H100 CuPy fits speed up 1.38x to 1.76x across 200k to 1M and cure the 2M and PyTorch-only 1M timeouts.
- **Unmarked 3x-thinning diagnostic ordering:** When raw counts are not passed (`counts=None`), RHEON correctly abstains on 3x-thinned `pure_cd19_b` (0/6 false calls), while the diagnostic `root_distance_` vector still separates thinned vs unthinned cells (AUROC 0.8872 to 0.9232 across 3 seeds, identical to v0.12.0).
- **Binary 0/1 depth ramps without `counts=` at large N:** At N = 400, binary 0/1 PCA-only depth ramps abstain cleanly (0/10 at both 300 and 500 genes). At N = 2,000, binary 0/1 depth ramps abstain cleanly when `counts=B` is passed (0/10 on both v0.12.0 and v0.13.0) but remain active without `counts=` (10/10 on both versions); unlogged raw-count and depth-normalized 20x depth ramps abstain cleanly even without `counts=` (0/10 at both N = 400 and N = 2,000); unnormalized log1p(raw counts) 20x ramps at 2,000 cells without `counts=` trigger 7/10 false calls on both v0.12.0 and v0.13.0 (0/10 when `counts=` is passed).
- **Multi-type FACS mixtures and cyclic recall:** All 5 pure FACS cell types abstain cleanly (0/10 rooted and unrooted), while 4 of 7 multi-type FACS mixtures remain active in the diagnostic suite. On open synthetic cycles, RHEON detects 1 of 2 pure cycles and 2 loops in the looping trajectory (0 false cycles across all non-cyclic controls).

## License & citation

MIT License (`Copyright (c) 2026 Alexander Tarashansky, OpenEvidence`). See `CITATION.cff` for citation metadata.
