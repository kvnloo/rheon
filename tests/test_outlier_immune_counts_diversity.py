"""Regression tests for outlier-gene-immune, depth-unbiased, streaming transcriptional diversity."""
from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.stats import spearmanr

from rheon import Rheon
from rheon.drivers import _equal_collision_gene_weights, shannon_transcriptional_entropy


def _make_arc_counts(rng: np.random.Generator, n_cells: int = 900, n_genes: int = 400):
    s = rng.uniform(0.0, 1.0, n_cells)
    q_mat, _ = np.linalg.qr(rng.standard_normal((15, 2)))
    x_emb = np.column_stack([3.0 * s, 0.8 * np.sin(np.pi * s)]) @ q_mat.T + rng.normal(0.0, 0.04, (n_cells, 15))
    lib = np.exp(rng.normal(np.log(2500.0), 0.5, n_cells))
    p_base = np.zeros((n_cells, n_genes), dtype=np.float64)
    for i in range(n_cells):
        k_act = int(round(250 - 200 * s[i]))
        p_base[i, 5 : 5 + k_act] = 1.0 / k_act
    return s, x_emb, lib, p_base


@pytest.mark.parametrize("n_spike,a0,a1", [(1, 0.55, 0.05), (1, 0.80, 0.05), (2, 0.60, 0.05), (3, 0.70, 0.05)])
def test_multi_gene_outlier_spike_immunity_end_to_end(n_spike: int, a0: float, a1: float):
    """Single- and multi-gene (1-3 genes, 55-80% UMIs) opposing spikes preserve counts= orientation."""
    ok = 0
    for sd in range(3):
        rng = np.random.default_rng(7000 + n_spike * 100 + sd)
        s, x_emb, lib, p_base = _make_arc_counts(rng)
        alpha = a0 * (1.0 - s) + a1 * s
        p_sp = p_base * (1.0 - alpha[:, None])
        for j in range(n_spike):
            p_sp[:, j] = alpha / n_spike
        counts = sp.csr_matrix(rng.poisson(lib[:, None] * p_sp).astype(np.float32))
        model = Rheon(device="cpu", random_state=0).fit(x_emb, counts=counts, potency_prior=shannon_transcriptional_entropy(counts))
        rho = float(spearmanr(s, model.pseudotime_)[0])
        ok += int(bool(model.components_[0].get("orientation_identifiable", False)) and rho > 0.90)
    assert ok == 3, f"n_spike={n_spike} ({a0}->{a1}) passed only {ok}/3 seeds"


def test_high_breadth_three_gene_spike_and_constant_breadth_spike_null():
    """High-breadth (2000->500 genes) 3-gene 70% spike keeps correct sign; constant breadth + varying spike stays null."""
    rng = np.random.default_rng(7401)
    n_cells, n_genes = 600, 5000
    s = rng.uniform(0.0, 1.0, n_cells)
    lib = np.exp(rng.normal(np.log(1500.0), 0.5, n_cells))
    p_hi = np.zeros((n_cells, n_genes), dtype=np.float64)
    for i in range(n_cells):
        k_act = int(round(2000 - 1500 * s[i]))
        p_hi[i, 3 : 3 + k_act] = 1.0 / k_act
    alpha = 0.70 * (1.0 - s) + 0.05 * s
    p_hi *= (1.0 - alpha[:, None])
    p_hi[:, :3] = alpha[:, None] / 3.0
    h_hi = shannon_transcriptional_entropy(sp.csr_matrix(rng.poisson(lib[:, None] * p_hi).astype(np.float32)))
    assert float(spearmanr(h_hi, -s)[0]) > 0.90

    # Constant-breadth null (k=100) with extreme 55%->5% opposing single-gene spike: 0/5 false orientations
    fp = 0
    for sd in range(5):
        rg = np.random.default_rng(7450 + sd)
        sn, x_emb, lib_n, _ = _make_arc_counts(rg, n_cells=900, n_genes=400)
        p_null = np.zeros((900, 400), dtype=np.float64)
        p_null[:, 1:101] = 0.01
        al_n = 0.55 * (1.0 - sn) + 0.05 * sn
        p_null *= (1.0 - al_n[:, None])
        p_null[:, 0] = al_n
        c_null = sp.csr_matrix(rg.poisson(lib_n[:, None] * p_null).astype(np.float32))
        m = Rheon(device="cpu", random_state=0).fit(x_emb, counts=c_null, potency_prior=shannon_transcriptional_entropy(c_null))
        fp += int(bool(m.components_[0].get("orientation_identifiable", False)))
    assert fp == 0, f"Constant-breadth varying-spike null certified {fp}/5 false orientations"


def test_depth_ramp_and_jensen_unbiasedness_and_asymmetric_composition_null():
    """Weighted Gini-Simpson has near-zero mean bias (no Jensen -ln drift) on 20x depth ramps and 10/90 composition nulls."""
    rng = np.random.default_rng(7500)
    n_cells = 10000
    lib_20x = np.geomspace(500.0, 10000.0, n_cells)
    w_z = 1.0 / (np.arange(1, 501, dtype=np.float64) ** 1.1)
    p_z = w_z / w_z.sum()
    p_d = rng.dirichlet(np.full(400, 0.5))
    p_dm = p_d * 0.5
    p_dm[0] += 0.5
    for p_vec in (p_z, p_d, p_dm):
        c_mat = sp.csr_matrix(rng.poisson(np.outer(lib_20x, p_vec)).astype(np.float32))
        h = shannon_transcriptional_entropy(c_mat)
        assert abs(float(spearmanr(h, lib_20x)[0])) <= 0.05
        lo, hi = h[: n_cells // 2], h[n_cells // 2 :]
        z_stat = (lo.mean() - hi.mean()) / np.sqrt(lo.var() / len(lo) + hi.var() / len(hi))
        assert abs(float(z_stat)) < 3.0

    # Asymmetric 12.5% / 87.5% composition null with identical true breadth (50 shared + 50 specific)
    s_asym = np.concatenate([rng.uniform(0.0, 0.2, 100), rng.uniform(0.2, 1.0, 700)])
    p_asym = np.zeros((800, 200), dtype=np.float64)
    p_asym[:, :50] = 0.01
    p_asym[s_asym < 0.5, 50:100] = 0.01
    p_asym[s_asym >= 0.5, 100:150] = 0.01
    h_asym = shannon_transcriptional_entropy(sp.csr_matrix(rng.poisson(2500.0 * p_asym)))
    lo, hi = h_asym[s_asym < 0.5], h_asym[s_asym >= 0.5]
    z_asym = (lo.mean() - hi.mean()) / np.sqrt(lo.var() / len(lo) + hi.var() / len(hi))
    assert abs(float(z_asym)) < 3.0


def test_fractional_scale_invariance_leading_empty_rows_and_invariances():
    """Verify fractional CPM/log1p spike immunity, scale invariance, 260/5000 leading empty rows, shuffles, and format parity."""
    rng = np.random.default_rng(7600)
    s, _, lib, p_base = _make_arc_counts(rng, n_cells=500, n_genes=300)
    alpha = 0.55 * (1.0 - s) + 0.05 * s
    p_sp = p_base * (1.0 - alpha[:, None])
    p_sp[:, 0] = alpha
    c_dense = rng.poisson(lib[:, None] * p_sp).astype(np.float64)

    # Leading empty rows (260 and 5000) + shuffle invariance + format/chunk/dtype parity
    for n_lead in (260, 5000):
        padded = np.vstack([np.zeros((n_lead, 300), dtype=np.float64), c_dense])
        h_pad = shannon_transcriptional_entropy(sp.csr_matrix(padded))
        assert np.all(h_pad[:n_lead] == 0.0)
        h_ref = shannon_transcriptional_entropy(sp.csr_matrix(c_dense))
        assert float(np.max(np.abs(h_pad[n_lead:] - h_ref))) < 1e-13

    h_csr = shannon_transcriptional_entropy(sp.csr_matrix(c_dense))
    h_csra = shannon_transcriptional_entropy(sp.csr_array(c_dense))
    h_csc = shannon_transcriptional_entropy(sp.csc_matrix(c_dense))
    h_dn = shannon_transcriptional_entropy(c_dense)
    h_i32 = shannon_transcriptional_entropy(sp.csr_matrix(c_dense.astype(np.int32)))
    h_f32 = shannon_transcriptional_entropy(sp.csr_matrix(c_dense.astype(np.float32)))
    h_chk = shannon_transcriptional_entropy(sp.csr_matrix(c_dense), chunk_size=17)
    for other in (h_csra, h_csc, h_dn, h_i32, h_f32, h_chk):
        assert float(np.max(np.abs(h_csr - other))) < 1e-12

    # Simultaneous row and column shuffle invariance
    rperm = rng.permutation(500)
    cperm = rng.permutation(300)
    h_shuf = shannon_transcriptional_entropy(sp.csr_matrix(c_dense[rperm][:, cperm]))
    assert float(np.max(np.abs(h_csr[rperm] - h_shuf))) < 1e-12

    # Explicit stored zeros in CSR do not change result
    c_ez = sp.csr_matrix(c_dense.copy())
    c_ez.data[0] = 0.0
    c_ref0 = c_dense.copy()
    c_ref0[0, c_ez.indices[0]] = 0.0
    assert float(np.max(np.abs(shannon_transcriptional_entropy(c_ez) - shannon_transcriptional_entropy(c_ref0)))) < 1e-13

    # Fractional CPM and log1p(CPM): spike-immune and strictly scale-invariant (including extreme scale 1e100)
    cpm = c_dense / np.maximum(c_dense.sum(axis=1, keepdims=True), 1.0) * 1e4
    h_cpm = shannon_transcriptional_entropy(sp.csr_matrix(cpm))
    h_cpm_dn = shannon_transcriptional_entropy(cpm)
    assert float(spearmanr(h_cpm, -s)[0]) > 0.90
    assert float(np.max(np.abs(h_cpm - h_cpm_dn))) < 1e-13
    for fac in (1e-6, 1e3, 1e100):
        h_sc = shannon_transcriptional_entropy(sp.csr_matrix(cpm * fac))
        assert float(np.max(np.abs(h_cpm - h_sc))) < 1e-12
    h_log = shannon_transcriptional_entropy(sp.csr_matrix(np.log1p(cpm)))
    assert float(spearmanr(h_log, -s)[0]) > 0.90

    # Exact CPM and log1p(CPM) match raw-integer unbiased Gini-Simpson identically
    assert float(np.max(np.abs(h_cpm - h_csr))) < 1e-12
    assert float(np.max(np.abs(h_log - h_csr))) < 1e-12

    # Binary 0/1 matrix emits UserWarning and returns NaN (no silent depth-biased plug-in fallback)
    c_bin = (c_dense > 0).astype(np.float32)
    with pytest.warns(UserWarning, match="binary"):
        h_bin = shannon_transcriptional_entropy(sp.csr_matrix(c_bin))
    assert bool(np.all(np.isnan(h_bin)))

    # Degenerate shapes and rows: N=0, G=0, G=1, L=1, all-singleton, pure-single-gene, all-zero
    assert shannon_transcriptional_entropy(np.zeros((0, 5))).shape == (0,)
    assert np.all(shannon_transcriptional_entropy(np.zeros((4, 0))) == 0.0)
    assert np.all(shannon_transcriptional_entropy(np.zeros((4, 5))) == 0.0)
    assert np.all(shannon_transcriptional_entropy(np.array([[0], [1], [5]], dtype=np.float64)) == 0.0)
    h_edge = shannon_transcriptional_entropy(sp.csr_matrix([[0, 0, 0], [1, 0, 0], [1, 1, 0], [50, 0, 0]]))
    assert h_edge[0] == 0.0 and h_edge[1] == 0.0 and h_edge[2] == 1.0 and h_edge[3] == 0.0

    # Weights contract: zero-gene padding invariance and bounded extreme-spike convergence
    mp = np.array([0.99] + [0.01 / 1000.0] * 1000)
    w = _equal_collision_gene_weights(mp)
    w_pad = _equal_collision_gene_weights(np.concatenate([mp, np.zeros(500)]))
    assert w[0] < 1e-6 and float(np.min(w[1:])) > 0.99
    assert float(np.max(np.abs(w - w_pad[: len(w)]))) == 0.0
    assert np.all(_equal_collision_gene_weights(np.zeros(5)) == 1.0)
