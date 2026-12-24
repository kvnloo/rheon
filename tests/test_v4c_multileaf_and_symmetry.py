"""Regression tests for e2_unified_v4c: multi-leaf preservation, linear-chain control, and symmetry."""
from __future__ import annotations

import numpy as np
from rheon import Rheon


def _make_four_leaf_tree(n_per_edge: int = 120, d: int = 12, seed: int = 77):
    rng = np.random.default_rng(seed)
    pts, ts, edges = [], [], []
    # Trunk: (0, 0, 0) -> (1, 0, 0)
    u = np.linspace(0.0, 1.0, n_per_edge)
    trunk = np.zeros((n_per_edge, d))
    trunk[:, 0] = u
    pts.append(trunk); ts.append(u * 0.3); edges.extend(["trunk"] * n_per_edge)
    # 2 intermediate branches: (1, 0, 0) -> (2, +/-1, 0)
    for s1, nm1 in [(1.0, "A"), (-1.0, "B")]:
        v = np.linspace(0.05, 1.0, n_per_edge)
        br = np.zeros((n_per_edge, d))
        br[:, 0] = 1.0 + v
        br[:, 1] = s1 * v
        pts.append(br); ts.append(0.3 + v * 0.3); edges.extend([f"mid_{nm1}"] * n_per_edge)
        # 2 terminal leaves from each intermediate branch: -> (3, +/-1.5, +/-1)
        for s2, nm2 in [(1.0, "1"), (-1.0, "2")]:
            w = np.linspace(0.05, 1.0, n_per_edge)
            lf = np.zeros((n_per_edge, d))
            lf[:, 0] = 2.0 + w
            lf[:, 1] = s1 * (1.0 + 0.5 * w)
            lf[:, 2] = s2 * w
            pts.append(lf); ts.append(0.6 + w * 0.4); edges.extend([f"leaf_{nm1}{nm2}"] * n_per_edge)
    X = np.vstack(pts) + rng.normal(0.0, 0.04, (7 * n_per_edge, d))
    t = np.concatenate(ts)
    return X, t, np.asarray(edges)


def test_multileaf_tree_recovers_all_four_leaves_and_linear_chain_stays_one():
    from sklearn.metrics import roc_auc_score

    # 1. Four-leaf binary tree: must recover all 4 leaves cleanly and beat 0.90 mean leaf AUROC
    X, t, edges = _make_four_leaf_tree()
    root = int(np.argmin(t))
    m = Rheon(device="cpu", random_state=0).fit(X, root=root)
    assert not m.abstained_
    assert m.n_fates_ == 4, f"Expected 4 terminal leaves, got {m.n_fates_}"
    leaf_aucs = []
    for lf in ("leaf_A1", "leaf_A2", "leaf_B1", "leaf_B2"):
        y = (edges == lf).astype(int)
        leaf_aucs.append(max(roc_auc_score(y, m.fate_probs_[:, j]) for j in range(m.n_fates_)))
    assert float(np.mean(leaf_aucs)) >= 0.95, f"Leaf AUCs too low: {leaf_aucs}"

    # 2. Exact permutation + rotation invariance on multi-leaf fates
    rng = np.random.default_rng(123)
    perm = rng.permutation(len(X))
    inv = np.empty_like(perm); inv[perm] = np.arange(len(X))
    q, _ = np.linalg.qr(rng.standard_normal((X.shape[1], X.shape[1])))
    m2 = Rheon(device="cpu", random_state=0).fit(X[perm] @ q * 2.5 - 1.3, root=int(inv[root]))
    assert m2.n_fates_ == m.n_fates_
    assert float(np.max(np.abs(m.pseudotime_[perm] - m2.pseudotime_))) < 1e-11
    # Match fate columns up to permutation
    p1 = m.fate_probs_[perm]
    p2 = m2.fate_probs_
    col_err = [min(float(np.max(np.abs(p1[:, j] - p2[:, k]))) for k in range(p2.shape[1])) for j in range(p1.shape[1])]
    assert max(col_err) < 1e-10, f"Fate probs drifted under perm+rot: {col_err}"

    # 3. Unbranched 1D curve must stay strictly n_fates_ == 1
    s = np.linspace(0.0, 1.0, 500)
    X_lin = np.column_stack([s, 0.3 * np.sin(2.0 * np.pi * s), rng.normal(0.0, 0.04, (500, 8))])
    m_lin = Rheon(device="cpu", random_state=0).fit(X_lin, root=0)
    assert not m_lin.abstained_
    assert m_lin.n_fates_ == 1, f"Linear chain split into {m_lin.n_fates_} fates"
