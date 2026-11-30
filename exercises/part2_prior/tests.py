"""
Tests for Part 2. The prior is random code, so there are no exact answers: tests check PROPERTIES
(always true) and seeded STATISTICS over many seeds with wide margins (never flaky: seeds are fixed).
"""

import re

import numpy as np

from tfs import prior as ref
from tfs.course import ok


def _max_children(fn, p, seeds, n=30):
    out = []
    for s in seeds:
        par = fn(np.random.default_rng(s), n, p, 0.0)
        out.append(np.bincount([q for ps in par.values() for q in ps], minlength=n).max())
    return float(np.mean(out))


def test_sample_gnr_dag(fn):
    for s in range(30):
        par = fn(np.random.default_rng(s), 20, 0.3, 0.1)
        assert sorted(par) == list(range(20)), f"keys must be the nodes 0..19, got {sorted(par)[:5]}..."
        assert par[0] == [], "node 0 must be the root (no parents)"
        for c, ps in par.items():
            assert all(p < c for p in ps), (
                f"node {c} has a parent that is not older: {ps} (edges must go old -> new, else cycles)"
            )
            assert list(ps) == sorted(set(ps)), f"parents of {c} must be a sorted list without duplicates: {ps}"
            assert c == 0 or len(ps) >= 1, f"node {c} must have at least one parent"
    par = fn(np.random.default_rng(0), 25, 0.5, 0.0)
    assert all(len(ps) == 1 for c, ps in par.items() if c > 0), (
        "with extra_edge_p = 0 every non-root has exactly one parent (a tree)"
    )
    par = fn(np.random.default_rng(0), 12, 0.0, 1.0)
    assert all(par[c] == list(range(c)) for c in range(12)), (
        "with extra_edge_p = 1 every node has ALL older nodes as parents"
    )
    lo, hi = _max_children(fn, 0.0, range(200)), _max_children(fn, 1.0, range(200))
    assert hi >= 2 * lo, (
        f"redirection should create hubs: mean biggest hub is {hi:.1f} with redirect_p=1 vs {lo:.1f} with 0 over 200 seeds "
        "(expected at least 2x; check that you redirect to parents[t][0] with probability redirect_p)"
    )
    ok(f"2.1 sample_gnr_dag: valid DAGs; hubs grow with redirection ({lo:.1f} -> {hi:.1f} children)")


def test_make_tree_edge(fn):
    x = np.random.default_rng(0).normal(size=(300, 3))
    n_distinct = []
    for s in range(60):
        name, f = fn(np.random.default_rng(s), 3)
        m = re.fullmatch(r"tree\[depth=(\d+)\]", name)
        assert m, f"name must look like 'tree[depth=2]', got {name!r}"
        depth = int(m.group(1))
        assert 1 <= depth <= 4, f"depth must be in 1..4, got {depth}"
        out = f(x)
        assert out.shape == (300, 3), f"f(x) must have shape (n, d) = (300, 3), got {out.shape}"
        assert np.isfinite(out).all(), "f(x) must be finite"
        k = len(np.unique(out, axis=0))
        assert k <= 2**depth, f"a depth-{depth} tree has at most {2**depth} leaves but f gave {k} distinct output rows"
        assert np.array_equal(out, f(x)), "f must be deterministic"
        n_distinct.append(k)
    assert max(n_distinct) >= 4, (
        f"trees seem to output almost one value (max distinct rows over 60 trees: {max(n_distinct)})"
    )
    assert np.mean(np.array(n_distinct) >= 2) > 0.8, "most trees should split the data into at least 2 leaves"
    ok("2.2 make_tree_edge: piecewise-constant with at most 2^depth distinct outputs")


def test_make_discretise_edge(fn):
    x = np.random.default_rng(1).normal(size=(400, 3))
    ks = []
    for s in range(60):
        name, f = fn(np.random.default_rng(s), 3)
        m = re.fullmatch(r"discretise\[K=(\d+)\]", name)
        assert m, f"name must look like 'discretise[K=5]', got {name!r}"
        K = int(m.group(1))
        assert K >= 2, f"K = round(Gamma(2, 2)) + 2 is at least 2, got {K}"
        out = f(x)
        assert out.shape == (400, 3), f"f(x) must have shape (n, d) = (400, 3), got {out.shape}"
        k = len(np.unique(out, axis=0))
        assert k <= K, f"at most K={K} distinct outputs expected, got {k}"
        assert np.array_equal(f(x[:50]), out[:50]), (
            "the map must act on each row independently: f(x[:50]) should equal f(x)[:50]"
        )
        ks.append(k)
    assert np.mean(np.array(ks) >= 2) > 0.7, "most edges should send different points to different outputs"
    ok("2.3 make_discretise_edge: at most K outputs, row-wise deterministic map")


def test_mix_prototypes(fn):
    rng = np.random.default_rng(0)
    eps = rng.normal(size=(400, 2))
    protos = eps[:5]
    out = fn(np.random.default_rng(1), eps, protos, 0.01)
    assert out.shape == eps.shape, f"expected shape {eps.shape}, got {out.shape}"
    assert np.isfinite(out).all()
    near = np.linalg.norm(out[:, None] - protos[None], axis=-1).min(1)
    assert np.mean(near < 0.5) > 0.85, (
        f"with temp=0.01 rows should sit next to ONE prototype (found {np.mean(near < 0.5):.0%} within 0.5)"
    )
    out_hi = fn(np.random.default_rng(1), eps, protos, 100.0)
    spread = np.linalg.norm(out_hi - protos.mean(0), axis=1)
    assert np.mean(spread < 0.6) > 0.98, (
        f"with temp=100 weights are nearly uniform: rows should cluster at the prototypes' mean ({np.mean(spread < 0.6):.0%} within 0.6)"
    )
    assert 0.03 < out_hi.std(0).mean() < 0.4, (
        "a little noise (std 0.1) should remain, so rows are not exactly identical"
    )
    assert not np.allclose(out[0], out[1]), "rows must differ (draw one weight vector PER ROW: size=n)"
    ok("2.4 mix_prototypes: tight clusters at low temperature, one blob at high temperature")


def _chain_edges(parents, f):
    return {(p, c): ("id", f) for c, ps in parents.items() for p in ps}


def test_propagate(fn):
    parents = {0: [], 1: [0], 2: [0, 1], 3: [1]}
    n, d = 300, 3
    edges = _chain_edges(parents, lambda x: x)
    vals = fn(np.random.default_rng(0), parents, edges, n, d, 0.0, False)
    assert sorted(vals) == [0, 1, 2, 3], f"values must have one entry per node, got keys {sorted(vals)}"
    for node, v in vals.items():
        assert v.shape == (n, d), f"node {node}: expected {(n, d)}, got {v.shape}"
        assert np.isfinite(v).all(), f"node {node} has non-finite values"
        assert np.abs(v.mean(0)).max() < 1e-6 and np.abs(v.std(0) - 1).max() < 1e-3, (
            f"node {node} must be standardised (mean 0, std 1 per column)"
        )
    assert np.allclose(vals[1], vals[0], atol=1e-3), (
        "with identity edges and no edge noise a child equals its (standardised) parent"
    )
    assert np.allclose(vals[2], vals[0], atol=1e-3), "node 2 = standardise(v0 + v1) = v0 here: sum over ALL parents"
    noisy = fn(np.random.default_rng(0), parents, edges, n, d, 1.0, False)
    c = np.corrcoef(noisy[0][:, 0], noisy[1][:, 0])[0, 1]
    assert 0.3 < c < 0.9, (
        f"with edge noise 1 a child should be correlated with, but not equal to, its parent (corr {c:.2f})"
    )
    blow = fn(np.random.default_rng(0), {0: [], 1: [0]}, {(0, 1): ("bad", lambda x: x / 0.0)}, n, d, 0.1, False)
    assert np.isfinite(blow[1]).all(), "inf/NaN from an edge function must be cleaned (nan_to_num) before standardising"
    a = fn(np.random.default_rng(5), parents, edges, n, d, 0.3, True)
    b = fn(np.random.default_rng(5), parents, edges, n, d, 0.3, True)
    assert all(np.array_equal(a[i], b[i]) for i in a), "same rng seed must give the same values"
    ok("2.5a propagate: shapes, standardised nodes, parents drive children, bad edges are cleaned")


def test_read_off(fn):
    g = np.random.default_rng(0)
    values = {i: (lambda v: (v - v.mean(0)) / v.std(0))(g.normal(size=(100, 3))) for i in range(5)}  # 15 cells
    for s in range(40):
        X, z, tgt, fc = fn(np.random.default_rng(s), values, 6)
        assert X.shape == (100, 6) and z.shape == (100,), f"expected X (100, 6) and z (100,), got {X.shape}, {z.shape}"
        assert tuple(tgt) not in {tuple(c) for c in fc}, "the target cell must not also be a feature (leak)"
        assert np.array_equal(z, values[tgt[0]][:, tgt[1]]), "z must be the target cell's column"
        assert all(np.array_equal(X[:, i], values[nd][:, j]) for i, (nd, j) in enumerate(fc)), (
            "X columns must be the feature cells' columns"
        )
    X, z, tgt, fc = fn(np.random.default_rng(0), values, 20)
    assert X.shape == (100, 20), "with more features than cells, sample with replacement"
    seen = {tuple(fn(np.random.default_rng(s), values, 2)[2]) for s in range(60)}
    assert len(seen) >= 8, f"the target cell should vary with the rng (saw only {len(seen)} different ones in 60 seeds)"
    ok("2.5b read_off: shapes, target not among the features, columns taken from the right nodes")


def test_classification_target(fn):
    first_lowest, K = [], 4
    for s in range(200):
        g = np.random.default_rng(s)
        z = g.normal(size=300)
        y = fn(g, z, K)
        assert y.shape == z.shape, f"y must have shape {z.shape}, got {y.shape}"
        assert np.issubdtype(y.dtype, np.integer), f"class ids must be integers, got {y.dtype}"
        u = np.unique(y)
        assert list(u) == list(range(len(u))) and len(u) <= K, f"ids must be dense 0..K'-1 with K' <= {K}, got {u}"
        flips = (np.diff(y[np.argsort(z)]) != 0).sum()
        assert flips <= K - 1, (
            f"classes must be intervals of z (cuts at quantiles): found {flips} label changes along sorted z"
        )
        if len(u) == K:
            first_lowest.append(int(np.argmin([z[y == c].mean() for c in range(K)])) == 0)
    frac = float(np.mean(first_lowest))
    assert 0.05 < frac < 0.6, (
        f"class 0 holds the lowest z in {frac:.0%} of datasets; with permuted ids it should be about 1/{K}. "
        "(100% means you forgot to permute the class ids)"
    )
    ok(f"2.6a classification_target: dense ids, classes are z-intervals, ids permuted (class 0 lowest in {frac:.0%})")


def test_is_degenerate(fn):
    good = np.array([0, 0, 1, 1, 2, 2, 2])
    assert not fn(good, "classification"), "a 3-class dataset with >= 2 rows each is fine"
    assert fn(np.array([0, 0, 0, 0]), "classification"), "one class only -> degenerate"
    assert fn(np.array([0, 0, 0, 1]), "classification"), "a class with a single row -> degenerate"
    assert fn(good, "classification", n_classes=2), "asked for 2 classes but got 3 -> degenerate"
    assert not fn(good, "classification", n_classes=3)
    assert fn(np.ones(10), "regression"), "constant regression target -> degenerate"
    assert not fn(np.arange(10.0), "regression")
    ok("2.6b is_degenerate: rejection rules")


def test_sample_dataset(sample_dataset, get_batch):
    D = sample_dataset(np.random.default_rng(0), n_rows=200, n_features=5, task="classification", n_classes=3)
    assert D["X"].shape == (200, 5) and D["X"].dtype == np.float32, (
        f"X should be (200, 5) float32, got {D['X'].shape} {D['X'].dtype}"
    )
    assert len(D["y"]) == 200 and list(np.unique(D["y"])) == [0, 1, 2], "y should hold exactly the classes 0, 1, 2"
    assert np.bincount(D["y"]).min() >= 2, "every class needs at least 2 rows"
    assert not np.isinf(D["X"]).any(), "X may contain NaN (missing) but not inf"
    assert {"knobs", "parents", "edge_kinds", "target_cell", "feature_cells"} <= set(D["trace"])
    R = sample_dataset(np.random.default_rng(1), n_rows=150, n_features=3, task="regression")
    assert R["task"] == "regression" and R["y"].dtype == np.float64 and R["y"].std() > 1e-6
    a = sample_dataset(np.random.default_rng(2), n_rows=100, n_features=4, task="classification")
    b = sample_dataset(np.random.default_rng(2), n_rows=100, n_features=4, task="classification")
    assert np.array_equal(a["X"], b["X"], equal_nan=True) and np.array_equal(a["y"], b["y"]), (
        "same seed -> same dataset"
    )
    ks = [sample_dataset(np.random.default_rng(s), n_rows=120, task="classification")["X"].shape[1] for s in range(20)]
    assert len(set(ks)) > 3, "when n_features is None the width should be random (paper: Beta(0.95, 8) * 160)"
    x, y, n_train = get_batch(np.random.default_rng(3), batch_size=4, n_rows=64, max_features=5)
    assert x.shape[:2] == (64, 4) and x.shape[2] <= 5 and y.shape == (64, 4), (
        f"bad batch shapes {tuple(x.shape)}, {tuple(y.shape)}"
    )
    assert 8 <= n_train < 56 and str(y.dtype) == "torch.float32"
    ok("2.5-2.6 sample_dataset / get_batch compose your pieces into a working prior (usable as USE_MY_PRIOR in Part 3)")
    # reference comparison is informational only: the two priors are different random programs
    _ = ref
