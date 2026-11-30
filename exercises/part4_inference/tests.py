"""Tests for Part 4. Reference: tfs/inference.py."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # exercises/utils.py

import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.datasets import load_iris, load_wine  # noqa: E402
from sklearn.metrics import log_loss  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from tfs import inference as ref  # noqa: E402
from utils import ok  # noqa: E402


def test_clip_outliers(fn):
    rng = np.random.default_rng(0)
    Xtr, Xte = rng.normal(0, 1, (200, 4)), rng.normal(0, 1, (50, 4))
    Xtr[0, 0], Xte[0, 1], Xte[1, 2] = 1e6, -1e6, 1e6
    Xtr[3, 3] = np.nan
    a, b = fn(Xtr.copy(), Xte.copy(), n_std=3.0)
    ra, rb = ref.clip_outliers(Xtr, Xte, n_std=3.0)
    assert a.shape == Xtr.shape and b.shape == Xte.shape, "keep the shapes"
    assert np.isnan(a[3, 3]), "NaNs must stay NaN (use np.nanmean / np.nanstd, and np.clip leaves NaN alone)"
    assert np.allclose(np.nan_to_num(a), np.nan_to_num(ra)), "train clipping differs: bounds are mean +- n_std*std of the TRAIN rows (NaN-aware)"
    assert np.allclose(b, rb), ("test clipping differs from the reference: the bounds must come from the train rows only, "
                               "not from train+test or from the test rows")
    const = np.ones((10, 1))
    c1, c2 = fn(const, const + 1)
    assert np.isfinite(c2).all(), "a constant column must not produce NaN (add 1e-12 to the std)"
    ok("4.1 clip_outliers")


def test_fingerprint(fn):
    rng = np.random.default_rng(0)
    X = rng.normal(0, 1, (50, 5))
    X[10] = X[3]
    f = fn(X)
    assert f.shape == (50, 1), f"shape must be (n, 1), got {f.shape}"
    assert (f >= 0).all() and (f < 1).all(), "values must be in [0, 1)"
    assert f[10, 0] == f[3, 0], "identical rows must get identical fingerprints"
    assert len(np.unique(f)) == 49, "different rows should (almost surely) get different fingerprints"
    assert np.array_equal(f, fn(X.copy())), "must be deterministic"
    Q = rng.integers(-40, 40, (20, 3)) / 8.0            # exactly representable, far from any 12-decimal rounding boundary
    assert np.array_equal(fn(Q + 1e-14), fn(Q)), "round to 12 decimals first, so float noise doesn't change the hash"
    assert np.allclose(f, ref.fingerprint(X)), "use sha256 of row.tobytes(), first 8 bytes little-endian / 2**64 (like the reference)"
    ok("4.2 fingerprint")


class _PrefersSlot0(torch.nn.Module):
    """Fake network: ignores its input, always puts most mass on output slot 0."""

    def forward(self, x, y):
        M = x.shape[0] - y.shape[0]
        logits = torch.zeros(M, x.shape[1], 10)
        logits[..., 0] = 5.0
        return logits


def test_class_shuffle(fn, net):
    X, y = load_iris(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
    p_id = fn(net, Xtr, ytr, Xte, 3, np.arange(3))
    assert p_id.shape == (len(Xte), 3), f"shape must be (M, n_classes), got {p_id.shape}"
    assert np.allclose(p_id, ref.forward_probs(net, Xtr, ytr, Xte, 3), atol=1e-6), "with the identity permutation you must get forward_probs exactly"
    perm = np.array([1, 2, 0])
    fake = fn(_PrefersSlot0(), Xtr, ytr, Xte, 3, perm)
    want = int(np.argmax(perm == 0))       # the original class that was renamed to 0
    got = int(fake[0].argmax())
    assert got == want, (f"the fake network always prefers output slot 0. With perm={perm.tolist()} slot 0 holds original class {want}, "
                         f"but your result puts the mass on class {got}: you are un-permuting in the wrong direction")
    p = fn(net, Xtr, ytr, Xte, 3, perm)
    assert np.allclose(p.sum(1), 1, atol=1e-5), "rows must still sum to 1"
    assert (p.argmax(1) == yte).mean() > 0.9, "with the real network and a shuffled labelling, accuracy should stay > 0.9"
    ok("4.3 class shuffle undone correctly")


def test_ensemble_predict(fn, net):
    X, y = load_iris(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
    off = dict(use_quantile_view=False, use_fingerprint=False, shuffle_features=False, shuffle_classes=False)
    p1 = fn(net, Xtr, ytr, Xte, 3, n_estimators=1, **off)
    a, b = ref.clip_outliers(Xtr.astype(float), Xte.astype(float))
    assert np.allclose(p1, ref.forward_probs(net, a, ytr, b, 3), atol=1e-6), (
        "with every switch off and n_estimators=1 you must reproduce ONE forward pass on the clipped data. "
        "Check that you clip first and honour the use_*/shuffle_* switches")
    for name, loader in [("iris", load_iris), ("wine", load_wine)]:
        X, y = loader(return_X_y=True)
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
        K = len(np.unique(y))
        p = fn(net, Xtr, ytr, Xte, K)
        assert p.shape == (len(Xte), K) and np.allclose(p.sum(1), 1, atol=1e-5), "output must be (M, K) probabilities"
        ll = log_loss(yte, np.clip(p, 1e-7, 1), labels=range(K))
        ll_ref = log_loss(yte, np.clip(ref.ensemble_predict(net, Xtr, ytr, Xte, K), 1e-7, 1), labels=range(K))
        assert abs(ll - ll_ref) < 0.02, f"{name}: your ensemble log-loss {ll:.4f} vs reference {ll_ref:.4f} (tolerance 0.02)"
    ok("4.5 ensemble_predict: exact single-pass limit, and log-loss within 0.02 of the reference on iris and wine")
