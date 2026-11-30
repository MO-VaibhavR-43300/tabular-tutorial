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
import warnings

import numpy as np
import torch
from sklearn.datasets import load_breast_cancer, load_digits, load_iris, load_wine, make_classification
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import train_test_split

from tfs.inference import ensemble_predict, forward_probs
from tfs.model import Config, TabPFNFromScratch

warnings.filterwarnings("ignore")
torch.set_grad_enabled(False)
ck = torch.load("weights/tabpfn-v2-classifier.ckpt", map_location="cpu", weights_only=False)
net = TabPFNFromScratch(Config()).load_official_checkpoint(ck["state_dict"]).eval()


# %% [markdown]
# ## The pieces, one function each

# %%
# (they live in tfs/inference.py; each takes the network as its first argument)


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
    res.append(forward_probs(net, Xtr, ytr, Xte, K))
    res.append(ensemble_predict(net, Xtr, ytr, Xte, K))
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
