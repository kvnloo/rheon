"""Separate groups are no order, a thin way is one, and what one group shows is weighed against all others."""
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import gammaln
from scipy.stats import spearmanr

from rheon import Rheon
from rheon.gaps import Groups, _bridges, _dip, _strays, averaged, gap, groups, together
from rheon.geometry import project
from rheon.support import certify


def _clusters(rng, k, distance, per, dim=20):
    centers = np.linalg.qr(rng.standard_normal((dim, k)))[0].T * distance / np.sqrt(2)
    return np.vstack([c + rng.standard_normal((per, dim)) for c in centers])


def _sizes(x):
    return sorted(np.bincount(groups(project(x)).likely()).tolist())


@pytest.mark.parametrize("k", [3, 5, 8])
def test_separate_clusters_are_not_an_order(k):
    for seed in range(3):
        report = certify(project(_clusters(np.random.default_rng(seed), k, 12.0, 150)))
        assert report.groups == k
        assert not report.active, (k, seed, report)


@pytest.mark.parametrize("distance", [6.0, 8.0])
def test_small_clusters_close_to_each_other_are_not_an_order(distance):
    """In four signal dimensions a ball that holds a few cells is as wide as these clusters of a hundred cells, and other clusters lie between any two."""
    for seed in range(8):
        m = Rheon(device="cpu", random_state=0).fit(_clusters(np.random.default_rng([31, seed]), 5, distance, 100))
        assert m.abstained_, (seed, m.support_)


def _stages(rng, way):
    """Three arms of dense stages, with `way` cells spread evenly along each arm."""
    points = [rng.normal(0.0, 0.15, (200, 2))]
    for angle in 2 * np.pi / 3 * np.arange(3):
        along = np.array([np.cos(angle), np.sin(angle)])
        across = np.array([-along[1], along[0]])
        for stage in (1.5, 3.2):
            points.append((stage + rng.normal(0.0, 0.22, (200, 1))) * along + rng.normal(0.0, 0.08, (200, 1)) * across)
        points.append(rng.uniform(0.0, 3.4, (way, 1)) * along + rng.normal(0.0, 0.08, (way, 1)) * across)
    x = np.vstack(points)
    return x @ np.linalg.qr(rng.standard_normal((16, 2)))[0].T + rng.normal(0.0, 0.03, (len(x), 16))


def test_a_thin_bridge_is_a_way_and_an_empty_one_is_a_gap():
    for seed in range(4):
        assert certify(project(_stages(np.random.default_rng([32, seed]), 80))).active
        assert not certify(project(_stages(np.random.default_rng([32, seed]), 0))).active


def _arc(rng, n, dim=10):
    s = rng.uniform(size=n)
    return np.c_[3 * s, 0.8 * np.sin(np.pi * s), np.zeros((n, dim - 2))] + rng.normal(0, 0.03, (n, dim)), s


def test_a_far_static_cluster_does_not_hide_an_arc():
    rng = np.random.default_rng(7)
    arc = _arc(rng, 300)[0]
    blob = rng.normal(0, 0.3, (300, 10)) + np.r_[np.zeros(4), 25.0, np.zeros(5)]
    assert certify(project(arc)).active and not certify(project(blob)).active
    p = project(np.vstack([arc, blob]))
    report = certify(p)
    assert report.active and report.groups == 2
    evidence = p.inverse_rows(report.evidence)
    assert np.all(evidence[:300] >= 1) and np.all(evidence[300:] < 1)


def test_every_one_of_many_paths_is_found_and_static_groups_are_not():
    """Eight components far apart. Six are arcs: no one of them is a lucky find among eight."""
    rng = np.random.default_rng(12)
    parts = [_arc(rng, 150, 20)[0] @ np.linalg.qr(rng.standard_normal((20, 20)))[0] for _ in range(6)]
    parts += [rng.normal(0, 0.3, (150, 20)) for _ in range(2)]
    x = np.vstack([part + 40 * np.eye(20)[k] for k, part in enumerate(parts)])
    m = Rheon(device="cpu", random_state=0).fit(x)
    active = ~m.is_static_.reshape(8, 150)
    assert active[:6].all() and not active[6:].any()
    np.testing.assert_array_equal(m.evidence_ >= 1, active.ravel())


def test_a_filled_line_has_no_gap_and_a_cut_one_has():
    rng = np.random.default_rng(3)
    t = rng.uniform(size=2000)
    line = np.c_[np.cos(3 * t), np.sin(3 * t), t] + rng.normal(0, 0.05, (2000, 3))
    assert _sizes(line) == [2000]
    assert _sizes(line[(t < 0.4) | (t > 0.7)]) == sorted([np.sum(t < 0.4), np.sum(t > 0.7)])


def test_odds_of_a_gap_on_a_ring_and_on_a_stretch_of_it():
    def odds(depth, seed, inside=None):
        rate = np.where(np.abs(np.arange(256) - 63.5) < 20, depth, 1.0)
        return gap(np.random.default_rng([8, seed]).multinomial(600, rate / rate.sum()), 4.0, inside)
    even, thin, empty = np.array([[odds(depth, seed) for seed in range(12)] for depth in (1.0, 0.3, 0.0)])
    assert np.median(even) < -1 and np.mean(even > 0) < 0.1
    assert np.median(thin) < 1 and np.all(empty > 15)
    for seed in range(3):
        assert odds(0.0, seed, np.arange(256) < 128) > 5 and odds(0.0, seed, np.arange(256) >= 128) < 0
    count = np.random.default_rng(8).multinomial(600, np.full(256, 1 / 256))
    assert abs(gap(np.roll(count, 77), 4.0) - gap(count, 4.0)) < 1e-6


def test_a_dip_must_be_deeper_than_chance_makes_it():
    def odds(few, most, n, small):
        return np.logaddexp.reduce(_dip(np.array(few, dtype=float), np.array(most, dtype=float), n, small))
    assert odds([5], [1], 1000, 200) == -np.inf
    for few, most in ((8, 12), (12, 8), (0, 6)):
        assert odds([few], [most], 1000, 200) < 0
    assert odds([0], [30], 1000, 200) > 0 and odds([1e5], [1e6], 1e7, 1e6) > 1e4
    assert odds([9, 9], [40, 12], 1000, 200) < odds([9], [40], 1000, 200)            # the more volumes are tried, the less one of them shows
    assert odds([5], [30], 10000, 200) < odds([5], [30], 1000, 200)                  # the more places there are, the emptier is the emptiest


@pytest.mark.parametrize("between, peak, n", [(0, 14, 150), (1, 40, 600), (7, 95, 2000), (30, 45, 600), (12, 900, 20000)])
def test_odds_of_strays_are_the_ratio_of_two_integrals_over_the_filling(between, peak, n):
    """The counts at pass and peak are Poisson with rates f r and r; r counts alike on a logarithmic scale, and the peak has one cell more than counted."""
    def likelihood(f):
        return np.exp(gammaln(between + peak + 1) - gammaln(between + 1) - gammaln(peak + 1) + between * np.log(f) - (between + peak + 1) * np.log1p(f))
    split = [1e-3, 1e-2, 0.1, 0.5]
    way = quad(likelihood, 0, 1, points=split, epsabs=0)[0]
    stray = quad(lambda u: likelihood(np.exp(u)), -np.log(n), 0, points=np.log([v for v in split if v > 1 / n]), epsabs=0)[0] / np.log(n)
    assert abs(_strays(between, peak, n) - np.log(stray / way)) < 1e-6


def test_links_between_groups_are_the_minimum_spanning_tree():
    from scipy.sparse.csgraph import minimum_spanning_tree
    from scipy.spatial.distance import cdist

    rng = np.random.default_rng(5)
    for count, dim in ((2, 3), (12, 2), (60, 6)):
        label = np.r_[np.arange(count), rng.integers(0, count, 900 - count)]
        x = rng.standard_normal((count, dim))[label] * 4 + 0.3 * rng.standard_normal((900, dim))
        d = cdist(x, x, "sqeuclidean")
        between = np.array([[d[np.ix_(label == a, label == b)].min() for b in range(count)] for a in range(count)])
        np.fill_diagonal(between, 0.0)
        links = _bridges(x, label)
        assert len(links) == count - 1
        np.testing.assert_allclose(sum(v[0] for v in links), minimum_spanning_tree(between).data.sum(), rtol=1e-12)


def _tree(rng, leaves):
    """Random groups: pieces joined two by two, the surest way first."""
    cells = rng.integers(4, 200, leaves)
    size, left, right, free = cells.tolist(), [], [], list(range(leaves))
    while len(free) > 1:
        a, b = sorted(free.pop(int(rng.integers(len(free)))) for _ in range(2))
        free.append(len(size))
        left.append(a)
        right.append(b)
        size.append(size[a] + size[b])
    return Groups(np.repeat(np.arange(leaves), cells), np.array(left, dtype=int), np.array(right, dtype=int), np.sort(rng.random(leaves - 1))[::-1],
                  np.array(size, dtype=float))


def _literal(trees, bits, share):
    """The evidence as it is defined: at every level the groups, at every group the best x F(x), and the average over the levels."""
    cut = np.unique(np.concatenate([[0.0, 1.0], *[t.way for t in trees]]))
    out = np.zeros(sum(t.leaves for t in trees))
    for low, high in zip(cut[:-1], cut[1:]):
        x, first = np.empty(len(out)), 0
        for tree, b in zip(trees, bits):
            group = np.arange(tree.leaves)
            for v in range(tree.leaves, len(tree.size)):
                if tree.way[v - tree.leaves] >= high:
                    group[tree.pieces(v)] = v
            x[first:first + tree.leaves] = 2.0**b[group] - 1
            first += tree.leaves
        for i, own in enumerate(x):
            out[i] += (high - low) * np.log2(1 + max(v * share[x >= v].sum() for v in x if v <= own))
    return out


def test_the_shared_evidence_is_the_average_over_levels_that_its_text_defines():
    rng = np.random.default_rng(9)
    for leaves in ([1], [5], [12], [1, 1, 1], [4, 7, 1], [9, 3]):
        trees = [_tree(rng, m) for m in leaves]
        bits = [np.minimum(rng.gamma(0.7, 1.5, len(t.size)), np.log2(t.size)) for t in trees]
        forest = together(trees)
        node = np.concatenate([b[:t.leaves] for t, b in zip(trees, bits)] + [b[t.leaves:] for t, b in zip(trees, bits)])
        share = np.concatenate([t.size[:t.leaves] for t in trees])
        share /= share.sum()
        literal, width, looks = _literal(trees, bits, share), np.full(len(node), 4.0), []

        def closer(v):
            width[v] /= 4
            looks.append(v)
            return node[v] - width[v], node[v] + width[v], node[v]

        assert np.array_equal(forest.label, np.concatenate([t.label + a for t, a in zip(trees, np.cumsum([0] + leaves))]))
        for decide in (np.median(literal), 1.0):
            lower, upper, best = averaged(forest, share, closer, decide=decide)
            assert np.all(lower <= literal + 1e-9) and np.all(upper >= literal - 1e-9) and np.all((lower <= best) & (best <= upper))
            sure = np.abs(literal - decide) > 2.0 / len(forest.label)
            np.testing.assert_array_equal((lower >= decide)[sure], (literal >= decide)[sure])
        width[:] = 0
        exact = averaged(forest, share, lambda v: (node[v], node[v], node[v]), decide=np.inf)[0]
        assert np.all(exact <= literal + 1e-9)


def test_order_rotation_shift_and_scale_do_not_matter():
    rng = np.random.default_rng(4)
    x = _clusters(rng, 5, 6.0, 90, dim=8)
    p = project(x)
    label, base = p.inverse_rows(groups(p).likely()), certify(p, exact=True)
    assert base.groups > 1
    q = np.linalg.qr(rng.standard_normal((8, 8)))[0]
    mix = rng.permutation(len(x))
    for z, back in ((x[mix], np.argsort(mix)), (x @ q, slice(None)), (x + 1e3, slice(None)), (x * 1e-5, slice(None)), (-x, slice(None))):
        p = project(z)
        other, same = certify(p, exact=True), p.inverse_rows(groups(p).likely())[back]
        assert other.groups == base.groups == len(np.unique(np.c_[label, same], axis=0))
        np.testing.assert_allclose([other.lower, other.upper], [base.lower, base.upper], rtol=1e-9)


def test_atoms_and_tiny_inputs():
    rng = np.random.default_rng(6)
    for x in (np.repeat(rng.standard_normal((3, 5)), 60, axis=0), rng.standard_normal((5, 3)), rng.standard_normal((4, 6)), np.ones((30, 4)),
              np.repeat(rng.standard_normal((2, 5)), 50, axis=0), np.r_[rng.standard_normal((6, 3)), rng.standard_normal((6, 3)) + 50]):
        report = certify(project(x))
        assert np.isfinite(report.lower) and np.isfinite(report.upper) and not report.active


def test_static_mixture_abstains_through_fit():
    m = Rheon(device="cpu", random_state=0).fit(_clusters(np.random.default_rng(11), 5, 12.0, 120))
    assert m.abstained_ and np.isnan(m.pseudotime_).all() and np.all(m.evidence_ < 1)
    assert m.support_["groups"] == 5


def _path_beside_types(rng):
    """An arc of 300 cells and two mature types of 100 cells, each seven noise SD from it."""
    s = np.sort(rng.random(300))
    arc = np.c_[15 * np.sin(2.2 * (s - 0.5)), 15 * (1 - np.cos(2.2 * (s - 0.5))), np.zeros((300, 10))]
    types = [np.tile(arc[at] + 7.0 * np.eye(12)[2 + t], (100, 1)) for t, at in enumerate((75, 225))]
    return np.vstack([arc, *types]) + rng.standard_normal((500, 12)), s


def test_static_types_beside_a_path_keep_out_of_its_order():
    called = 0
    for seed in range(4):
        x, s = _path_beside_types(np.random.default_rng([33, seed]))
        m = Rheon(device="cpu", random_state=0).fit(x, root=0)
        path = ~m.is_static_[:300]
        assert not m.abstained_ and path.mean() > 0.9
        assert spearmanr(m.pseudotime_[:300][path], s[path])[0] > 0.97
        np.testing.assert_array_equal(np.isnan(m.pseudotime_), m.is_static_)
        np.testing.assert_array_equal(m.evidence_ >= 1, ~m.is_static_)
        assert np.all(m.fate_probs_[m.is_static_] == 0) and np.all(m.velocity_[m.is_static_] == 0)
        np.testing.assert_allclose(m.fate_probs_[~m.is_static_].sum(axis=1), 1.0)
        called += np.sum(~m.is_static_[300:])
    assert called <= 200


def test_an_order_begins_in_the_group_of_the_root_even_if_a_gap_follows():
    """The first stage of a path lies apart from the rest, but for two strays. It has no order of its own. A root there changes no evidence, but the order
    that the rest shows begins with it."""
    apart = 0
    for seed in range(4):
        rng = np.random.default_rng([34, seed])
        s = np.r_[np.zeros(40), [0.125, 0.125], rng.uniform(0.25, 1.0, 300)]
        x = np.c_[12 * np.cos(3 * s), 12 * np.sin(3 * s), np.zeros((342, 10))] + rng.standard_normal((342, 12))
        free, rooted = (Rheon(device="cpu", random_state=0).fit(x, root=root) for root in (None, 0))
        assert len(rooted.components_) == 1
        np.testing.assert_array_equal(free.evidence_, rooted.evidence_)
        assert not free.is_static_[42:].any() and not rooted.is_static_[:40].any() and not rooted.is_static_[42:].any()
        assert spearmanr(rooted.pseudotime_, s, nan_policy="omit")[0] > 0.97, seed
        apart += free.is_static_[:40].all()
    assert apart >= 3


def test_a_root_makes_no_order_of_separate_clusters():
    for seed in range(4):
        m = Rheon(device="cpu", random_state=0).fit(_clusters(np.random.default_rng([35, seed]), 5, 10.0, 120), root=0)
        assert m.abstained_, seed
