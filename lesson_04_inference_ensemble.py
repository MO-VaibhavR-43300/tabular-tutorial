# %% [markdown]
# # Lesson 04 — What TabPFNClassifier adds around the network
#
# The network (lesson 02) is only half of what you get from `TabPFNClassifier`.
# At prediction time v2 runs an ENSEMBLE of 8 forward passes, each on a differently
# preprocessed "view" of the same table, and averages the probabilities:
#
#   view A (estimators 0,2,4,..): quantile-transform features to U(0,1) (coarse: n/10
#       quantiles), append the original features, add SVD components of the table
#   view B (estimators 1,3,5,..): raw features
#   every estimator also:
#     * shuffles the feature order        (the network is not perfectly permutation-invariant)
#     * shuffles the class ids            (so no class id is systematically favoured)
#     * adds a "fingerprint" feature      (hash of the row -> tells apart duplicate rows)
#     * clips outliers beyond 12 std      (classification default)
#   final: softmax(logits / 0.9) per estimator, then average   (temperature 0.9)
#
# Source: src/tabpfn/preprocessing/presets.py, inference_config.py (v2 settings).
# We rebuild a SIMPLIFIED version and compare: raw single pass vs our ensemble vs official.
#
# Run:  .venv/bin/python lesson_04_inference_ensemble.py

# %%
import hashlib
import time
import warnings

import numpy as np
import torch
from sklearn.datasets import load_breast_cancer, load_digits, load_iris, load_wine, make_classification
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import QuantileTransformer

from tfs.model import Config, TabPFNFromScratch

warnings.filterwarnings("ignore")
torch.set_grad_enabled(False)
ck = torch.load("weights/tabpfn-v2-classifier.ckpt", map_location="cpu", weights_only=False)
net = TabPFNFromScratch(Config()).load_official_checkpoint(ck["state_dict"]).eval()


# %% [markdown]
# ## The pieces, one function each

# %%
def forward_probs(Xtr, ytr, Xte, n_classes, T=0.9):
    """One pass of the network. Returns (M, n_classes) probabilities."""
    x = torch.tensor(np.concatenate([Xtr, Xte]), dtype=torch.float32)[:, None]
    y = torch.tensor(ytr, dtype=torch.float32)[:, None]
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


def ensemble_predict(Xtr, ytr, Xte, n_classes, n_estimators=8, seed=0):
    rng = np.random.default_rng(seed)
    Xtr, Xte = clip_outliers(Xtr.astype(float), Xte.astype(float))
    probs = np.zeros((len(Xte), n_classes))
    for e in range(n_estimators):
        A, B = view_quantile_svd(Xtr, Xte, rng) if e % 2 == 0 else (Xtr, Xte)
        A = np.hstack([A, fingerprint(A)]); B = np.hstack([B, fingerprint(B)])
        cols = rng.permutation(A.shape[1])                 # feature shuffle
        perm = rng.permutation(n_classes)                  # class shuffle: c -> perm[c]
        p = forward_probs(A[:, cols], perm[ytr], B[:, cols], n_classes)
        probs += p[:, perm]                                # un-shuffle: column perm[c] is class c
    return probs / n_estimators


# %% [markdown]
# ## Compare on a few datasets
# official = Prior Labs' TabPFNClassifier loading the SAME checkpoint file.

# %%
from tabpfn import TabPFNClassifier

def datasets():
    for name, loader in [("iris", load_iris), ("wine", load_wine), ("breast_cancer", load_breast_cancer)]:
        yield name, *loader(return_X_y=True)
    X, y = load_digits(return_X_y=True)
    yield "digits(900)", X[:900], y[:900]
    X, y = make_classification(600, 20, n_informative=6, n_redundant=4, n_classes=3, flip_y=0.05, random_state=0)
    X[:, 0] = np.round(X[:, 0])             # a discrete column
    X[::7, 3] = X[::7, 3] * 50              # heavy outliers
    yield "synthetic_messy", X, y

print(f"{'dataset':16s} | {'raw 1 pass':>17s} | {'ours: 8-ensemble':>17s} | {'official n=1':>17s} | {'official n=8':>17s}")
print(f"{'':16s} | {'acc   logloss':>17s} | {'acc   logloss':>17s} | {'acc   logloss':>17s} | {'acc   logloss':>17s}")
for name, X, y in datasets():
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
    K = len(np.unique(y))
    res = []
    res.append(forward_probs(Xtr, ytr, Xte, K))
    res.append(ensemble_predict(Xtr, ytr, Xte, K))
    for n_est in (1, 8):
        clf = TabPFNClassifier(model_path="weights/tabpfn-v2-classifier.ckpt", n_estimators=n_est,
                               device="cpu", random_state=0)
        res.append(clf.fit(Xtr, ytr).predict_proba(Xte))
    cells = [f"{accuracy_score(yte, p.argmax(1)):.3f}  {log_loss(yte, np.clip(p, 1e-7, 1), labels=range(K)):.3f}" for p in res]
    print(f"{name:16s} | " + " | ".join(f"{c:>17s}" for c in cells))

# %% [markdown]
# **What to notice:** the raw single pass is already strong; ensembling mainly improves
# log-loss (calibration) and robustness on messy features (outliers, discrete columns).
# Our simplified ensemble should land close to the official one; differences come from
# details we skipped (categorical detection, exact SVD size, feature subsampling).
#
# ## Exercises
# 1. Turn off one ingredient at a time in `ensemble_predict` (no class shuffle, no
#    quantile view, no fingerprint). Which matters most for log-loss?
# 2. Feature-shuffle only: run 8 passes on raw data with different column orders and
#    measure how much the predictions vary. That variance = how far the trained network
#    is from perfect permutation invariance.
