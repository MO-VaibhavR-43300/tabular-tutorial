"""
Tests for Part 3. Exact comparisons against `tfs.train` / `tfs.toy_priors`; property or seeded-statistical
checks for the random code; a 60-step smoke test for the training loop.
"""

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

import tfs.train as ref_train
from tfs import course
from tfs import toy_priors as ref_toy
from tfs.course import ok
from tfs.model import Config


def test_densify_like_model(fn):
    y = torch.tensor(
        [
            [2.0, 0.0],
            [9.0, 1.0],
            [5.0, 1.0],
            [5.0, 0.0],  # train (N=4)
            [9.0, 1.0],
            [3.0, 0.0],
            [2.0, 2.0],
        ]
    )  # test: label 3 / 2 not in train for datasets 0 / 1
    y0 = y.clone()
    out = fn(y, 4)
    assert out.shape == y.shape and out.dtype == torch.int64, (
        f"expected an int64 tensor of shape {tuple(y.shape)}, got {out.dtype} {tuple(out.shape)}"
    )
    assert torch.equal(y, y0), "densify_like_model modified its input in place"
    assert out[:, 0].tolist() == [0, 2, 1, 1, 2, -100, 0], (
        f"dataset 0 (train labels {{2,5,9}}): expected ranks [0,2,1,1,2,-100,0] (label 3 is unseen -> -100), got {out[:, 0].tolist()}"
    )
    assert out[:, 1].tolist() == [0, 1, 1, 0, 1, 0, -100], (
        f"dataset 1: expected [0,1,1,0,1,0,-100], got {out[:, 1].tolist()}"
    )
    g = torch.Generator().manual_seed(0)
    for n_train in (5, 20):
        yy = torch.randint(0, 6, (30, 4), generator=g).float() * 2
        assert torch.equal(fn(yy, n_train), ref_train.densify_like_model(yy, n_train)), (
            "differs from the reference on random labels"
        )
    ok("3.1 densify_like_model: ranks among train labels, unseen test classes ignored (-100)")


def test_pfn_classification_loss(fn, Model):
    cfg = Config(emsize=32, nlayers=2, nhead=4, n_out=5)
    torch.manual_seed(0)
    model = Model(cfg)
    course.randomise_(model, 3, 0.1)
    g = torch.Generator().manual_seed(1)
    x = torch.randn(40, 3, 4, generator=g, dtype=torch.float64)
    y = torch.randint(0, 4, (40, 3), generator=g).double()
    model = model.double()
    with torch.no_grad():
        got = fn(model, x, y, 25)
        want = ref_train.pfn_classification_loss(model, x, y, 25)
        assert got.ndim == 0, f"the loss must be a scalar, got shape {tuple(got.shape)}"
        assert torch.allclose(got, want, atol=1e-9), f"loss {got.item():.6f} != reference {want.item():.6f}"
        # unseen test class: changing the label of a test row whose class is unseen must not change the loss
        y2 = y.clone()
        y2[:25] = y2[:25] % 3  # train labels in {0,1,2}
        y3 = y2.clone()
        y2[30, 0] = 3
        y3[30, 0] = 4  # test row with classes never seen in train
        assert torch.allclose(fn(model, x, y2, 25), fn(model, x, y3, 25), atol=1e-12), (
            "test rows with an unseen class must be ignored by the loss"
        )
        # no label leakage: the loss may not depend on the test labels beyond the targets (model only gets y[:n_train])
        y4 = y.clone()
        y4[25:] = (y4[25:] + 1) % 4
        la, lb = fn(model, x, y, 25), fn(model, x, y4, 25)
        assert not torch.allclose(la, lb), "the loss should change when the test targets change"
    ok("3.2 pfn_classification_loss: matches the reference, ignores unseen classes")


def test_logreg_prior_batch(fn):
    rng = np.random.default_rng(0)
    x, y, n_train = fn(rng, B=16)
    assert x.shape == (64, 16, 2) and y.shape == (64, 16), (
        f"expected x (64, 16, 2) and y (64, 16), got {tuple(x.shape)}, {tuple(y.shape)}"
    )
    assert x.dtype == torch.float32 and y.dtype == torch.float32, "x and y must be float32 tensors"
    assert set(y.unique().tolist()) <= {0.0, 1.0}, "labels must be in {0, 1}"
    assert 2 <= n_train < 40 and isinstance(n_train, int), f"n_train must be an int in [2, 40), got {n_train!r}"
    xs, ys, ns = [], [], []
    for _ in range(100):
        a, b, n = fn(rng, B=16)
        xs.append(a)
        ys.append(b)
        ns.append(n)
    X, Y = torch.cat(xs), torch.cat(ys)
    assert abs(X.mean().item()) < 0.05 and abs(X.std().item() - 1) < 0.05, "x should be N(0, 1)"
    assert 0.44 < Y.mean().item() < 0.56, f"labels should be roughly balanced over many tasks (rate {Y.mean():.3f})"
    assert len(set(ns)) > 10, "n_train should vary between batches"
    x, y, _ = fn(np.random.default_rng(1), B=40, n_rows=200)
    accs = []
    for b in range(40):
        yy = y[:, b].numpy()
        if len(np.unique(yy)) == 2:
            accs.append(LogisticRegression(C=1e3, max_iter=500).fit(x[:, b].numpy(), yy).score(x[:, b].numpy(), yy))
    assert np.mean(accs) > 0.75, (
        f"labels should depend on x through a per-dataset logistic model: linear fits reach only {np.mean(accs):.2f} accuracy. "
        "Is y drawn from sigmoid(w.x + b) with a different (w, b) for each of the B datasets?"
    )
    a, b = fn(np.random.default_rng(5), B=4)[:2], fn(np.random.default_rng(5), B=4)[:2]
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]), "same seed -> same batch"
    ok("3.3 logreg_prior_batch: shapes, balanced labels, labels follow a per-dataset logistic model")


def test_exact_posterior_predictive(fn):
    rng = np.random.default_rng(0)
    for n_train in (3, 10, 25):
        xtr, xte = rng.normal(size=(n_train, 2)), rng.normal(size=(30, 2))
        w, b = rng.normal(0, 2, 2), rng.normal()
        ytr = (rng.random(n_train) < 1 / (1 + np.exp(-(xtr @ w + b)))).astype(float)
        got = fn(xtr, ytr, xte, seed=2)
        want = ref_toy.exact_posterior_predictive(xtr, ytr, xte, seed=1)
        assert got.shape == (30,), f"expected (M,) = (30,), got {got.shape}"
        assert np.isfinite(got).all() and ((got >= 0) & (got <= 1)).all(), "probabilities must be finite and in [0, 1]"
        err = np.abs(got - want).max()
        assert err < 0.02, (
            f"n_train={n_train}: max |difference| to the reference posterior is {err:.3f} (should be < 0.02, "
            "Monte Carlo noise only). Typical bugs: weighting by the posterior, a missing max-subtraction (underflow), wrong log-sigmoid."
        )
    p0 = fn(np.zeros((0, 2)), np.zeros(0), rng.normal(size=(20, 2)), seed=3)
    assert np.abs(p0 - 0.5).max() < 0.03, (
        f"with no training data the answer is the prior predictive (~0.5 everywhere), got range [{p0.min():.2f}, {p0.max():.2f}]"
    )
    xtr, xte = rng.normal(size=(8, 2)), rng.normal(size=(15, 2))
    ytr = (rng.random(8) < 0.5).astype(float)
    flip = fn(xtr, 1 - ytr, xte, seed=4) + fn(xtr, ytr, xte, seed=4)
    assert np.abs(flip - 1).max() < 0.03, (
        "flipping all labels must flip the predictive: p(y=1 | flipped data) = 1 - p(y=1 | data) (the prior is symmetric)"
    )
    ok(
        "3.4 exact_posterior_predictive: agrees with the reference (different seed), prior predictive and label-flip symmetry hold"
    )


def test_training_smoke(Model, loss_fn, batch_fn, train):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    model = Model(Config(emsize=32, nlayers=2, nhead=4, n_out=2))
    hist = train(
        model, lambda: batch_fn(rng, B=32), steps=60, lr=3e-3, warmup=10, device="cpu", log_every=10, loss_fn=loss_fn
    )
    first, last = hist[0][1], hist[-1][1]
    assert np.isfinite(last), "the loss became NaN/inf"
    assert last < first - 0.03, (
        f"loss did not fall in 60 steps ({first:.3f} -> {last:.3f}). Check 3.2 (loss) and 3.3 (is y really predictable from x?)"
    )
    ok(f"3.5 smoke test: loss fell {first:.3f} -> {last:.3f} in 60 steps")
