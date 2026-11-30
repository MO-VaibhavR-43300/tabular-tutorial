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
from jaxtyping import Float
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import QuantileTransformer
from torch import Tensor, nn


def table_to_tensors(
    Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, device: torch.device | str = "cpu"
) -> tuple[Float[Tensor, "R 1 C"], Float[Tensor, "N 1"]]:
    """One table as model input (a batch of B = 1 dataset): all rows, train first, and the train labels; float32."""
    x = torch.tensor(np.concatenate([Xtr, Xte]), dtype=torch.float32, device=device)[:, None]
    y = torch.tensor(ytr, dtype=torch.float32, device=device)[:, None]
    return x, y


def forward_probs(
    net: nn.Module, Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, n_classes: int, T: float = 0.9
) -> Float[np.ndarray, "M n_classes"]:
    """One forward pass: class probabilities of the test rows at softmax temperature T (0.9 is the v2 default)."""
    device = next((p.device for p in net.parameters()), "cpu")  # a parameter-free stand-in net runs on CPU
    x, y = table_to_tensors(Xtr, ytr, Xte, device=device)
    with torch.no_grad():
        return (net(x, y)[:, 0, :n_classes] / T).softmax(-1).cpu().numpy()


def clip_outliers(
    Xtr: Float[np.ndarray, "N C"], Xte: Float[np.ndarray, "M C"], n_std: float = 12.0
) -> tuple[Float[np.ndarray, "N C"], Float[np.ndarray, "M C"]]:
    """Clip every column to mean +- n_std * std of the TRAIN rows (NaN-aware); NaNs stay NaN."""
    m, s = np.nanmean(Xtr, 0), np.nanstd(Xtr, 0) + 1e-12
    lo, hi = m - n_std * s, m + n_std * s
    return np.clip(Xtr, lo, hi), np.clip(Xte, lo, hi)


def fingerprint(X: Float[np.ndarray, "n C"]) -> Float[np.ndarray, "n 1"]:
    """Deterministic hash of each row -> number in [0, 1)."""
    out = np.empty(len(X))
    for i, row in enumerate(np.round(X, 12)):
        h = hashlib.sha256(row.tobytes()).digest()
        out[i] = int.from_bytes(h[:8], "little") / 2**64
    return out[:, None]


def view_quantile_svd(
    Xtr: Float[np.ndarray, "N C"], Xte: Float[np.ndarray, "M C"], rng: np.random.Generator
) -> tuple[Float[np.ndarray, "N C2"], Float[np.ndarray, "M C2"]]:
    """The 'quantile' view: originals + coarse quantile transform to U(0,1) + SVD components of the quantiled table."""
    n = len(Xtr)
    qt = QuantileTransformer(
        n_quantiles=max(n // 10, 2), output_distribution="uniform", random_state=int(rng.integers(1 << 31))
    ).fit(Xtr)
    Qtr, Qte = qt.transform(Xtr), qt.transform(Xte)
    parts_tr, parts_te = [Xtr, Qtr], [Xte, Qte]  # append original + quantiled
    k = min(max(1, Xtr.shape[1] // 2), Xtr.shape[1] - 1)  # simplified choice of #components
    if k >= 1 and Xtr.shape[1] > 1:
        svd = TruncatedSVD(k, random_state=0).fit(Qtr)
        parts_tr.append(svd.transform(Qtr))
        parts_te.append(svd.transform(Qte))
    return np.hstack(parts_tr), np.hstack(parts_te)


def ensemble_predict(
    net: nn.Module,
    Xtr: np.ndarray,
    ytr: np.ndarray,
    Xte: np.ndarray,
    n_classes: int,
    n_estimators: int = 8,
    seed: int = 0,
) -> Float[np.ndarray, "M n_classes"]:
    """Average of n_estimators forward passes over randomised views of the table (simplified v2 TabPFNClassifier)."""
    rng = np.random.default_rng(seed)
    Xtr, Xte = clip_outliers(Xtr.astype(float), Xte.astype(float))
    probs = np.zeros((len(Xte), n_classes))
    for e in range(n_estimators):
        A, B = view_quantile_svd(Xtr, Xte, rng) if e % 2 == 0 else (Xtr, Xte)
        A = np.hstack([A, fingerprint(A)])
        B = np.hstack([B, fingerprint(B)])
        cols = rng.permutation(A.shape[1])  # feature shuffle
        perm = rng.permutation(n_classes)  # class shuffle: c -> perm[c]
        p = forward_probs(net, A[:, cols], perm[ytr], B[:, cols], n_classes)
        probs += p[:, perm]  # un-shuffle: column perm[c] is class c
    return probs / n_estimators
