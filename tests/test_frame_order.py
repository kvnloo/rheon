"""A unique coordinate flag fixes all later orthogonal refinements."""
import numpy as np
import pytest

from rheon import frame


def test_break_before_redundant_flags(monkeypatch):
    rng = np.random.default_rng(5121)
    x = rng.normal(size=(401, 15))
    x[0] = -x[1]  # the first norm label is not unique
    x[3] *= 3     # the first pivot is unique
    spaces = np.arange(x.shape[1])
    expected, basis = frame.registered_order(x, None, spaces)
    assert basis is None
    used = []
    refine = frame._refine

    def checked(labels, column, radius):
        used.append(True)
        assert len(np.unique(labels)) < len(x)
        return refine(labels, column, radius)

    monkeypatch.setattr(frame, "_refine", checked)
    actual, basis = frame.registered_order(x, None, spaces)
    np.testing.assert_array_equal(actual, expected)
    assert basis is None and len(used) == 2


@pytest.mark.parametrize("marked", [False, True])
def test_flag_order_matches_full_registration(monkeypatch, marked):
    rng = np.random.default_rng(282)
    t = np.arange(17) * 2 * np.pi / 17
    orbit = np.column_stack([np.cos(t), np.sin(t)])
    clouds = [orbit, np.r_[orbit, orbit], np.r_[np.eye(5), -np.eye(5)]]
    for d in (2, 9, 50):
        x = rng.normal(size=(1051, d))
        x[0] = -x[1]
        clouds.extend((x, np.r_[x, x[:101]]))
    for cloud in clouds:
        x = cloud[rng.permutation(len(cloud))]
        y = x.copy()
        spaces = np.arange(x.shape[1]) // 2
        visits = rng.integers(1, 4, len(x)) if marked else None
        a, b = frame.registered_order(x, visits, spaces)
        with monkeypatch.context() as m:
            m.setattr(frame, "_flag_order", lambda *args: frame._register(*args)[0])
            ref_a, ref_b = frame.registered_order(x, visits, spaces)
        np.testing.assert_array_equal(a, ref_a)
        if ref_b is None:
            assert b is None
        else:
            np.testing.assert_array_equal(b, ref_b)
        np.testing.assert_array_equal(x, y)
