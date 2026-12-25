"""The calibration of a query must not need the full reference-by-rank table."""
import numpy as np
import pytest

from rheon import online


@pytest.fixture
def array(monkeypatch):
    cp = pytest.importorskip("cupy")
    if cp.cuda.runtime.is_hip or not cp.is_available() or int(cp.cuda.Device().compute_capability) < 80:
        pytest.skip("requires integer matrix products on CUDA")
    return cp


def test_consume_leave_one_out_neighbors_as_they_are_found(array, monkeypatch):
    from rheon import _contacts

    old = online.nearest

    def check(x, k, query=None, **options):
        assert query is not None or options.get("device") != "cuda"
        return old(x, k, query=query, **options)

    # The last slab contains both live and padding rows.
    monkeypatch.setattr(online, "nearest", check)
    monkeypatch.setattr(_contacts, "BLOCK_BYTES", 1 << 16)
    x = np.random.default_rng(739).standard_normal((1231, 9))
    cp = online.Calibration.fit(x, device="cuda")
    plain = online.Calibration.fit(x)
    _, d, _ = _contacts.direct(x, x, cp.k, cp.k, True)
    np.testing.assert_array_equal(cp.radius, d[:, -1])
    np.testing.assert_array_equal(cp.previous, d[:, -2])
    np.testing.assert_allclose(cp.variance, plain.variance, atol=1.e-13, rtol=1.e-13)
    np.testing.assert_allclose(cp.shift, plain.shift, atol=1.e-13, rtol=1.e-13)


@pytest.mark.parametrize("d", [1, 8, 21, 50])
def test_reverse_boundaries_against_direct_insertion(array, d):
    n = 367
    rng = np.random.default_rng(6509 + d)
    x = rng.standard_normal((n, d))[:, ::-1]
    cal = online.Calibration.fit(x, device="cuda")
    delta = rng.standard_normal(x.shape)
    delta /= np.linalg.norm(delta, axis=1)[:, None]
    queries = []
    for sign in (-1., 1.):
        radius = np.sqrt(cal.radius + sign * cal.error)
        for direction in (-np.inf, 0., np.inf):
            r = np.nextafter(radius, direction) if direction else radius
            queries.append(x + delta * r[:, None])
    y = np.vstack(queries)
    res = np.zeros(len(y))
    tol = 8 * np.finfo(float).eps * (d + cal.k + 2)
    expected = cal._pvalues_exact_block(y, res, tol)
    np.testing.assert_array_equal(cal.pvalues(y, res, device="cuda"), expected)


def test_ties_residual_and_permutations(array):
    rng = np.random.default_rng(32745)
    x = rng.integers(-1, 2, size=(411, 6)).astype(float)
    y = np.vstack((x[:140], rng.normal(size=(173, 6))))
    res = np.r_[np.zeros(140), rng.uniform(size=173)]
    cal = online.Calibration.fit(x, device="cuda")
    tol = 8 * np.finfo(float).eps * (x.shape[1] + cal.k + 2)
    expected = cal._pvalues_exact_block(y, res, tol)
    np.testing.assert_array_equal(cal.pvalues(y, res, device="cuda"), expected)
    np.testing.assert_array_equal(cal.pvalues(y[::-1], res[::-1], device="cuda")[::-1], expected)


def _orthogonal_residual(device):
    # In one fitted dimension, the two endpoints just miss the tie.
    # After adding the held-out squared distance, rounding makes it a tie.
    # A duplicated training site makes the change in rank observable.
    eps = np.finfo(float).eps
    rng = np.random.default_rng(421)
    x = np.r_[np.linspace(.68, .96, 19), 1., -(1 + 49 * eps),
              np.full(20, 1.5), rng.uniform(1.52, 1.9, 357), 2.][:, None]
    cal = online.Calibration.fit(x, device=device)
    assert cal.k == 20 and cal.error < x[20, 0]**2 - 1.
    assert (x[20, 0]**2 + 4.) - 5. <= cal.error
    y = np.zeros((257, 1))
    res = np.full(len(y), 4.)
    tol = 8 * np.finfo(float).eps * (x.shape[1] + cal.k + 2)
    expected = cal._pvalues_exact_block(y, res, tol)
    np.testing.assert_array_equal(cal.pvalues(y, res, device=device), expected)


def test_orthogonal_residual_on_host():
    _orthogonal_residual("cpu")


def test_orthogonal_residual_on_device():
    from rheon.model import _backend
    if _backend("auto", 10000) != "cuda":
        pytest.skip("CUDA runtime unavailable")
    _orthogonal_residual("cuda")


def test_no_cached_calibration_tables_on_device(array):
    x = np.random.default_rng(9218).normal(size=(1337, 7))
    free = array.get_default_memory_pool()
    free.free_all_blocks()
    before = free.total_bytes()
    cal = online.Calibration.fit(x, device="cuda")
    cal.pvalues(x[1:101], np.zeros(100), device="cuda")
    assert free.total_bytes() == before


def test_reference_upload_on_an_independent_stream(array, monkeypatch):
    # CuPy's automatic NumPy conversion can pin a power-of-two copy of
    # every input. Stream the immutable reference from its existing buffer.
    convert = array.asarray

    def check(a, *args, **kwargs):
        assert not isinstance(a, np.ndarray) or a.ndim < 2
        return convert(a, *args, **kwargs)

    rng = np.random.default_rng(6765)
    x = rng.normal(size=(1337, 7))[:, ::-1]
    y = rng.normal(size=(107, 7))
    residual = rng.random(len(y))
    with array.cuda.Stream(non_blocking=True):
        monkeypatch.setattr(array, "asarray", check)
        cal = online.Calibration.fit(x, device="cuda")
        values = cal.pvalues(y, residual, device="cuda")
    tol = 8 * np.finfo(float).eps * (x.shape[1] + cal.k + 2)
    np.testing.assert_array_equal(values, cal._pvalues_exact_block(y, residual, tol))
