"""Component numbering (null seeds, fate columns, branch labels) must not follow input row order."""
from __future__ import annotations

import warnings
import numpy as np

from rheon import Rheon

D = 20


def _embed(Y: np.ndarray, noise: float, rng: np.random.Generator) -> np.ndarray:
    Q = np.linalg.qr(rng.normal(size=(D, Y.shape[1])))[0]
    return Y @ Q.T + noise * rng.normal(size=(len(Y), D))


def _fork(n: int, rng: np.random.Generator) -> np.ndarray:
    t, arm = rng.uniform(0.0, 1.0, n), rng.choice([-1.0, 1.0], n)
    return _embed(np.column_stack([6.0 * t, 6.0 * arm * np.maximum(t - 0.5, 0.0)]), 0.15, rng)


def _ring(n: int, noise: float, rng: np.random.Generator) -> np.ndarray:
    th = rng.uniform(0.0, 2.0 * np.pi, n)
    return _embed(3.0 * np.column_stack([np.cos(th), np.sin(th)]), noise, rng)


def _shift(axis: int, by: float) -> np.ndarray:
    return by * np.eye(D)[axis]


def _fit(X: np.ndarray) -> Rheon:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return Rheon(device="cpu").fit(X)


def _assert_same_fit(X: np.ndarray, n_perms: int = 2) -> Rheon:
    ref = _fit(X)
    for s in range(n_perms):
        p = np.random.default_rng(s).permutation(len(X))
        m = _fit(X[p])
        assert [c["regime"] for c in m.components_] == [c["regime"] for c in ref.components_]
        assert np.array_equal(m.is_static_, ref.is_static_[p])
        assert np.array_equal(m.branch_labels_, ref.branch_labels_[p])
        np.testing.assert_allclose(m.fate_probs_, ref.fate_probs_[p], atol=1e-6)
        np.testing.assert_allclose(m.pseudotime_, ref.pseudotime_[p], atol=1e-6)
    return ref


def test_fate_columns_and_branch_labels_are_row_order_invariant():
    rng = np.random.default_rng(0)
    X = np.vstack([
        _fork(250, rng),
        _ring(250, 0.2, rng) + _shift(3, 60.0),
        _fork(250, rng) - _shift(7, 60.0),
    ])
    ref = _assert_same_fit(X)
    assert sorted(c["regime"] for c in ref.components_) == ["acyclic", "acyclic", "pure_cycle"]
    assert ref.fate_probs_.shape[1] == 4


def test_borderline_cycle_verdict_is_row_order_invariant():
    # Rings at the edge of certification: the verdict may go either way, but not with row order.
    rng = np.random.default_rng(0)
    X = np.vstack([_ring(400, 0.6, rng), _ring(300, 0.6, rng) + _shift(3, 60.0)])
    assert len(_assert_same_fit(X).components_) == 2


def test_component_order_stable_on_single_cell_drop():
    # N <= 256 so M == N; dropping one cell changes _canonical_cell_order shuffle length,
    # but largest-first numbering keeps component order stable for distinct component sizes.
    rng = np.random.default_rng(0)
    X = np.vstack([_fork(120, rng), _ring(80, 0.2, rng) + _shift(3, 60.0)])
    full = _assert_same_fit(X)
    dropped = _fit(X[:-1])
    assert [c["regime"] for c in full.components_] == ["acyclic", "pure_cycle"]
    assert [c["regime"] for c in dropped.components_] == [c["regime"] for c in full.components_]
    assert [len(c["cell_idx"]) for c in full.sub_["components"]] == [120, 80]
    assert [len(c["cell_idx"]) for c in dropped.sub_["components"]] == [120, 79]
