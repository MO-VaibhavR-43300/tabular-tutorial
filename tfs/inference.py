"""
Inference-time helpers around the TabPFN network (lesson 04): what `TabPFNClassifier`
does before and after the forward pass. Simplified versions of Prior Labs' preprocessing.

`forward_probs` takes the network as an argument (a `TabPFNFromScratch`), so the same
helpers work with the released weights, our mini model, or a learner's own model.
"""
from __future__ import annotations

import hashlib

import numpy as np
import torch
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import QuantileTransformer


def forward_probs(net, Xtr, ytr, Xte, n_classes, T=0.9):
    """One pass of the network. Returns (M, n_classes) probabilities."""
    x = torch.tensor(np.concatenate([Xtr, Xte]), dtype=torch.float32)[:, None]
    y = torch.tensor(ytr, dtype=torch.float32)[:, None]
    with torch.no_grad():
        return (net(x, y)[:, 0, :n_classes] / T).softmax(-1).numpy()


def clip_outliers(Xtr, Xte, n_std=12.0):
    m, s = np.nanmean(Xtr, 0), np.nanstd(Xtr, 0) + 1e-12
    lo, hi = m - n_std * s, m + n_std * s
    return np.clip(Xtr, lo, hi), np.clip(Xte, lo, hi)


def fingerprint(X):
    """Deterministic hash of each row -> number in [0, 1)."""
    out = np.empty(len(X))
    for i, row in enumerate(np.round(X, 12)):
        h = hashlib.sha256(row.tobytes()).digest()
        out[i] = int.from_bytes(h[:8], "little") / 2**64
    return out[:, None]


def view_quantile_svd(Xtr, Xte, rng):
    n = len(Xtr)
    qt = QuantileTransformer(n_quantiles=max(n // 10, 2), output_distribution="uniform",
                             random_state=int(rng.integers(1 << 31))).fit(Xtr)
    Qtr, Qte = qt.transform(Xtr), qt.transform(Xte)
    parts_tr, parts_te = [Xtr, Qtr], [Xte, Qte]           # append original + quantiled
    k = min(max(1, Xtr.shape[1] // 2), Xtr.shape[1] - 1)   # simplified choice of #components
    if k >= 1 and Xtr.shape[1] > 1:
        svd = TruncatedSVD(k, random_state=0).fit(Qtr)
        parts_tr.append(svd.transform(Qtr)); parts_te.append(svd.transform(Qte))
    return np.hstack(parts_tr), np.hstack(parts_te)


def ensemble_predict(net, Xtr, ytr, Xte, n_classes, n_estimators=8, seed=0):
    rng = np.random.default_rng(seed)
    Xtr, Xte = clip_outliers(Xtr.astype(float), Xte.astype(float))
    probs = np.zeros((len(Xte), n_classes))
    for e in range(n_estimators):
        A, B = view_quantile_svd(Xtr, Xte, rng) if e % 2 == 0 else (Xtr, Xte)
        A = np.hstack([A, fingerprint(A)]); B = np.hstack([B, fingerprint(B)])
        cols = rng.permutation(A.shape[1])                 # feature shuffle
        perm = rng.permutation(n_classes)                  # class shuffle: c -> perm[c]
        p = forward_probs(net, A[:, cols], perm[ytr], B[:, cols], n_classes)
        probs += p[:, perm]                                # un-shuffle: column perm[c] is class c
    return probs / n_estimators
