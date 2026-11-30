# %% [markdown]
# # Part 4 - What `TabPFNClassifier` adds around the network
#
# > Part 4 of 5. Time: about 1.5 hours. Needs the released classifier weights (Part 0).
#
# In Part 1 you rebuilt the network and got strong accuracy from **one forward pass**. That is not what `TabPFNClassifier`
# does. At prediction time v2 runs an **ensemble of forward passes**, each on a differently preprocessed *view* of the same
# table, and averages the probabilities. Nothing is trained: the ensemble is pure test-time augmentation.
#
# Why bother, if one pass is already good? Because the network is only *approximately* invariant to things that should
# not matter (column order, which class is called "0"), and only *approximately* calibrated. Averaging over random
# choices of those nuisances removes the part of the error that comes from one arbitrary choice. Whether that helps depends
# on the data: you will measure it in 4.6, and the answer is less flattering than you might expect.
#
# What one estimator does in v2 (source: `src/tabpfn/preprocessing/presets.py`, `inference_config.py`):
#
# | Step | What | Why |
# |---|---|---|
# | clip | clip features beyond 12 std of the train rows | one extreme value would dominate the z-scoring inside the network |
# | view | even estimators: quantile-transform + append originals + SVD components; odd: raw features | different marginal shapes give the network different "looks" at the same data |
# | fingerprint | add a hash of each row as one more feature | tells exact duplicate rows apart |
# | feature shuffle | random column order | the network is not exactly permutation-invariant over columns |
# | class shuffle | random relabelling of class ids, undone afterwards | no class id is systematically favoured |
# | temperature | `softmax(logits / 0.9)` | v2's default calibration |
#
# We rebuild a **simplified** version and compare it with the official one.
#
# ## Learning objectives
#
# - implement the preprocessing pieces and the permutation bookkeeping that makes class shuffling correct;
# - assemble them into an ensemble whose log-loss is within ~0.02 of the official `TabPFNClassifier(n_estimators=8)`;
# - measure how far the trained network is from being invariant to column order, and which ingredient matters most.
#
# ## How the exercises work
#
# Stubs have fixed signatures; each is followed by a test call that prints a green check or raises an `AssertionError`
# saying what is wrong. **Run the cell, read the error, think, then open the hints** (the last hint is nearly the answer).
# Reference code: `tfs/inference.py`.

# %%
import hashlib
import time
import warnings
from collections.abc import Iterator

import matplotlib.pyplot as plt
import numpy as np
import torch
from jaxtyping import Float, Int
from sklearn.datasets import load_breast_cancer, load_iris, load_wine, make_classification
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import train_test_split
from torch import nn

import tests
from tfs import course
from tfs.inference import forward_probs, view_quantile_svd

warnings.filterwarnings("ignore")
SEED = 0
course.set_seed(SEED)
torch.set_grad_enabled(False)

net, _ = course.released_model()
print("released classifier loaded into tfs.model.TabPFNFromScratch (float32, CPU)")

# %% [markdown]
# `forward_probs(net, Xtr, ytr, Xte, n_classes, T=0.9)` from `tfs.inference` is **one** forward pass: it stacks train and test
# rows, runs the network, keeps the first `n_classes` logits and applies the temperature. Every exercise below builds on it.

# %%
X, y = load_iris(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
print(f"iris X {X.shape}; train {Xtr.shape}, test {Xte.shape} (70/30, stratified)")
p = forward_probs(net, Xtr, ytr, Xte, 3)
print(
    f"one pass: probs {p.shape}, rows sum to 1: {np.allclose(p.sum(1), 1)}, accuracy {accuracy_score(yte, p.argmax(1)):.3f}"
)

# %% [markdown]
# ## 4.1 Clip outliers
#
# > ##### Difficulty: 🔴⚪⚪⚪⚪
# > ##### Importance: 🔵⚪⚪⚪⚪
# >
# > You should spend up to ~5 minutes on this exercise.
#
# Clip every column of **both** train and test to `[mean - n_std*std, mean + n_std*std]`, where mean and std come from the
# **train rows only** and ignore NaNs (`np.nanmean`, `np.nanstd`). Add `1e-12` to the std so a constant column doesn't give an empty interval.
#
# *Failure mode:* computing the statistics on train + test leaks test information into preprocessing. Here the leak would be
# small, but the habit matters: every statistic TabPFN uses comes from the training rows.


# %%
def clip_outliers(
    Xtr: Float[np.ndarray, "N C"], Xte: Float[np.ndarray, "M C"], n_std: float = 12.0
) -> tuple[Float[np.ndarray, "N C"], Float[np.ndarray, "M C"]]:
    """Returns (Xtr_clipped, Xte_clipped). Bounds from train rows only, NaN-aware. NaNs stay NaN."""
    # EXERCISE
    raise NotImplementedError("4.1: implement clip_outliers")
    # SOLUTION
    m, s = np.nanmean(Xtr, 0), np.nanstd(Xtr, 0) + 1e-12
    lo, hi = m - n_std * s, m + n_std * s
    return np.clip(Xtr, lo, hi), np.clip(Xte, lo, hi)
    # END


tests.test_clip_outliers(clip_outliers)

# %% [markdown]
# HINT
# `np.clip(X, lo, hi)` broadcasts per-column bounds of shape `(C,)` over `(n, C)` and leaves NaN untouched.

# %% [markdown]
# ## 4.2 Row fingerprint
#
# > ##### Difficulty: 🔴🔴⚪⚪⚪
# > ##### Importance: 🔵🔵⚪⚪⚪
# >
# > You should spend up to ~10 minutes on this exercise.
#
# Item attention treats rows as a **set**. Two identical rows produce identical tokens, so the network cannot tell
# "one row seen twice" from "one row". v2 appends a *fingerprint* feature: a deterministic hash of each row mapped to `[0, 1)`.
# Identical rows still get identical fingerprints (that is fine, they *are* the same point), but the feature lets the model
# use the multiplicity, and it is stable across runs.
#
# Implement `fingerprint(X) -> (n, 1)`:
# 1. round each row to 12 decimals (`np.round(X, 12)`) so float noise doesn't change the hash;
# 2. hash `row.tobytes()` with `hashlib.sha256`;
# 3. read the first 8 bytes as a little-endian unsigned int and divide by `2**64`.
#
# *Why not Python's `hash()`?* It is salted per process for strings/bytes (`PYTHONHASHSEED`), so the feature would change
# between runs and your predictions would not be reproducible.


# %%
def fingerprint(X: Float[np.ndarray, "n C"]) -> Float[np.ndarray, "n 1"]:
    """(n, C) -> (n, 1) float in [0, 1), deterministic per row."""
    # EXERCISE
    raise NotImplementedError("4.2: implement fingerprint")
    # SOLUTION
    out = np.empty(len(X))
    for i, row in enumerate(np.round(X, 12)):
        h = hashlib.sha256(row.tobytes()).digest()
        out[i] = int.from_bytes(h[:8], "little") / 2**64
    return out[:, None]
    # END


tests.test_fingerprint(fingerprint)

# %% [markdown]
# HINT
# `int.from_bytes(h[:8], "little") / 2**64` where `h = hashlib.sha256(row.tobytes()).digest()`.

# %% [markdown]
# ## 4.3 Class shuffling, and undoing it
#
# > ##### Difficulty: 🔴🔴🔴⚪⚪
# > ##### Importance: 🔵🔵🔵🔵⚪
# >
# > You should spend up to ~20 minutes on this exercise.
#
# The network re-indexes classes by rank (Part 1, `encode_targets`), so class "0" is always the smallest label. If it learned
# any preference for output slot 0, that preference would always land on the same real class. The fix: before each pass,
# **rename** the classes with a random permutation `perm` (class `c` becomes `perm[c]`), run the network, then **rename back**.
#
# Implement `forward_probs_class_shuffled(net, Xtr, ytr, Xte, n_classes, perm)` that returns probabilities whose column
# `c` is the probability of the **original** class `c`.
#
# This is the classic silent bug of test-time augmentation. If you un-permute with the inverse permutation where you
# needed the forward one (or the other way round), everything still runs, the rows still sum to 1, accuracy on balanced
# data may even look fine, and the ensemble quietly averages the wrong columns together. The test uses a fake network that
# always prefers output slot 0, so the two directions give different answers.
#
# Before writing code: after renaming, original class `c` is called `perm[c]`. Which column of the network's output
# holds its probability?


# %%
def forward_probs_class_shuffled(
    net: nn.Module,
    Xtr: np.ndarray,
    ytr: np.ndarray,
    Xte: np.ndarray,
    n_classes: int,
    perm: Int[np.ndarray, " n_classes"],
) -> Float[np.ndarray, "M n_classes"]:
    """One pass with classes renamed c -> perm[c]. Returns (M, n_classes), column c = P(original class c)."""
    # EXERCISE
    raise NotImplementedError("4.3: implement forward_probs_class_shuffled")
    # SOLUTION
    p = forward_probs(net, Xtr, perm[ytr], Xte, n_classes)
    return p[:, perm]
    # END


tests.test_class_shuffle(forward_probs_class_shuffled, net)

# %% [markdown]
# HINT
# Renaming the labels is `perm[ytr]` (fancy indexing with an integer array).

# %% [markdown]
# HINT
# Original class `c` is now called `perm[c]`, so its probability is in column `perm[c]` of the output. Collecting column `perm[c]`
# for every `c` is `p[:, perm]`. (Not `p[:, np.argsort(perm)]`, that is the inverse permutation.)

# %% [markdown]
# ## 4.4 The quantile + SVD view (given)
#
# Even-numbered estimators see a transformed table: each column mapped to `U(0, 1)` by a coarse quantile transform
# (`n_train // 10` quantiles), the **original** columns appended, and `k` SVD components of the quantiled table appended
# too. Quantiles make heavy-tailed or skewed columns look uniform; SVD components give the network a few global
# directions it would otherwise have to discover. This is `tfs.inference.view_quantile_svd(Xtr, Xte, rng)`; read it, then move on.

# %%
rng = np.random.default_rng(SEED)
A, B = view_quantile_svd(Xtr, Xte, rng)
print(
    f"raw iris train {Xtr.shape} -> view {A.shape}  (4 original + 4 quantiled + {A.shape[1] - 8} SVD components); test {B.shape}"
)

# %% [markdown]
# ## 4.5 Assemble the ensemble
#
# > ##### Difficulty: 🔴🔴🔴⚪⚪
# > ##### Importance: 🔵🔵🔵⚪⚪
# >
# > You should spend up to ~25 minutes on this exercise.
#
# Implement `ensemble_predict`. With all switches on, for each estimator `e = 0 .. n_estimators-1`:
#
# 1. (once, before the loop) clip outliers, after casting to float;
# 2. view: if `use_quantile_view` and `e` is even, `A, B = view_quantile_svd(Xtr, Xte, rng)`; else the raw (clipped) tables;
# 3. if `use_fingerprint`: append `fingerprint(A)` to `A` and `fingerprint(B)` to `B`;
# 4. if `shuffle_features`: `cols = rng.permutation(A.shape[1])` and reorder the columns of both;
# 5. if `shuffle_classes`: `perm = rng.permutation(n_classes)`, else the identity; call your `forward_probs_class_shuffled`;
# 6. average the probabilities over estimators.
#
# Use one `rng = np.random.default_rng(seed)` for everything, drawn in the order above. The switches exist for the ablation
# in 4.6. The test checks two things: with everything off and one estimator you must reproduce a single forward pass on the
# clipped data **exactly**, and with everything on your log-loss must be within 0.02 of the reference ensemble on iris and wine.


# %%
def ensemble_predict(
    net: nn.Module,
    Xtr: np.ndarray,
    ytr: np.ndarray,
    Xte: np.ndarray,
    n_classes: int,
    n_estimators: int = 8,
    seed: int = 0,
    use_quantile_view: bool = True,
    use_fingerprint: bool = True,
    shuffle_features: bool = True,
    shuffle_classes: bool = True,
) -> Float[np.ndarray, "M n_classes"]:
    """Average of n_estimators passes over randomised views. Returns (M, n_classes) probabilities."""
    rng = np.random.default_rng(seed)
    # EXERCISE
    raise NotImplementedError("4.5: implement ensemble_predict")
    # SOLUTION
    Xtr, Xte = clip_outliers(Xtr.astype(float), Xte.astype(float))
    probs = np.zeros((len(Xte), n_classes))
    for e in range(n_estimators):
        A, B = view_quantile_svd(Xtr, Xte, rng) if (use_quantile_view and e % 2 == 0) else (Xtr, Xte)
        if use_fingerprint:
            A, B = np.hstack([A, fingerprint(A)]), np.hstack([B, fingerprint(B)])
        if shuffle_features:
            cols = rng.permutation(A.shape[1])
            A, B = A[:, cols], B[:, cols]
        perm = rng.permutation(n_classes) if shuffle_classes else np.arange(n_classes)
        probs += forward_probs_class_shuffled(net, A, ytr, B, n_classes, perm)
    return probs / n_estimators
    # END


tests.test_ensemble_predict(ensemble_predict, net)

# %% [markdown]
# HINT
# Keep the loop body in the order of the list: the rng is shared, so drawing the class permutation before the column
# permutation gives a different (still valid) ensemble. That alone won't fail the test, but it makes comparing with the reference harder.

# %% [markdown]
# HINT
# Skeleton: `Xtr, Xte = clip_outliers(...)`, `probs = np.zeros((len(Xte), n_classes))`, loop, `probs += forward_probs_class_shuffled(net, A, ytr, B, n_classes, perm)`, return `probs / n_estimators`.

# %% [markdown]
# ## 4.6 Compare with the official ensemble, then take it apart
#
# **Predict before you run:** on clean datasets (iris, wine) will the ensemble change *accuracy* much compared with one pass?
# What about *log-loss*? And on a messy synthetic table with a discrete column and heavy outliers?
#
# "official" is Prior Labs' `TabPFNClassifier` loading the **same checkpoint file**. Splits: 70/30, stratified, `random_state=0`.


# %%
def datasets() -> Iterator[tuple[str, np.ndarray, np.ndarray]]:
    """The comparison datasets: three clean sklearn tables and one messy synthetic one."""
    for name, loader in [("iris", load_iris), ("wine", load_wine), ("breast_cancer", load_breast_cancer)]:
        yield name, *loader(return_X_y=True)
    Xm, ym = make_classification(600, 20, n_informative=6, n_redundant=4, n_classes=3, flip_y=0.05, random_state=0)
    Xm[:, 0] = np.round(Xm[:, 0])  # a discrete column
    Xm[::7, 3] = Xm[::7, 3] * 50  # heavy outliers
    yield "synthetic_messy", Xm, ym


try:
    from tabpfn import TabPFNClassifier
except Exception:
    TabPFNClassifier = None
    course.skip("tabpfn not importable: the official column will be empty")


def score(p: Float[np.ndarray, "M K"], yte: np.ndarray, K: int) -> str:
    """'accuracy  log-loss' of probabilities p."""
    return f"{accuracy_score(yte, p.argmax(1)):.3f}  {log_loss(yte, np.clip(p, 1e-7, 1), labels=range(K)):.3f}"


print(f"{'dataset':16s} | {'1 pass':>13s} | {'yours, n=8':>13s} | {'official n=8':>13s}     (acc  logloss)")
for name, X, y in datasets():
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
    K = len(np.unique(y))
    t = time.time()
    cells = [
        score(forward_probs(net, Xtr, ytr, Xte, K), yte, K),
        score(ensemble_predict(net, Xtr, ytr, Xte, K), yte, K),
    ]
    if TabPFNClassifier is not None:
        clf = TabPFNClassifier(model_path=str(course.CLF_CKPT), n_estimators=8, device="cpu", random_state=0)
        cells.append(score(clf.fit(Xtr, ytr).predict_proba(Xte), yte, K))
    print(f"{name:16s} | " + " | ".join(f"{c:>13s}" for c in cells) + f"   ({time.time() - t:.0f}s)")

# %% [markdown]
# **What to notice.** On the clean datasets (iris, wine, breast cancer) one pass is already about as good as eight; the
# ensemble can even be slightly *worse* in log-loss, because averaging over views pulls very confident correct predictions
# towards less extreme probabilities. The ensemble earns its cost on the messy table (outliers, a discrete column), where it
# lowers log-loss by a few hundredths. Its main job is robustness on awkward data, not a uniform gain.
#
# Your simplified ensemble should land close to the official one; remaining differences come from details we skipped
# (categorical-feature detection, the exact SVD size, feature subsampling for wide tables, polynomial features in some presets).
#
# ### Ablation: which ingredient matters?
#
# Turn off one ingredient at a time on the messy table and on breast cancer. **Predict before you run** which one costs the most log-loss.

# %%
ABLATIONS = {
    "all on": {},
    "no quantile view": dict(use_quantile_view=False),
    "no fingerprint": dict(use_fingerprint=False),
    "no feature shuffle": dict(shuffle_features=False),
    "no class shuffle": dict(shuffle_classes=False),
}
logloss = {}  # dataset -> ablation -> log-loss
for name, X, y in datasets():
    if name not in ("breast_cancer", "synthetic_messy"):
        continue
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
    K = len(np.unique(y))
    logloss[name] = {}
    for ablation, switches in ABLATIONS.items():
        probs = ensemble_predict(net, Xtr, ytr, Xte, K, **switches)
        logloss[name][ablation] = log_loss(yte, np.clip(probs, 1e-7, 1), labels=range(K))
print(f"{'log-loss':20s}" + "".join(f"{name:>18s}" for name in logloss))
for ablation in ABLATIONS:
    print(f"{ablation:20s}" + "".join(f"{logloss[name][ablation]:>18.4f}" for name in logloss))

# %% [markdown]
# **What to notice.** On the messy table, feature shuffling is the ingredient that matters: without it the log-loss is clearly
# worse. The other switches move log-loss by less than a hundredth, and removing one can even help a little. Differences that
# small are noise from a single 8-member ensemble on 180 test rows. Re-run with a few `seed` values before you believe any ranking
# among them. That is the general lesson about ablations on small test sets.

# %% [markdown]
# ### How permutation-invariant is the network over columns?
#
# A perfectly column-permutation-invariant network would give the **same** probabilities for every column order. Run 8
# passes on the raw breast-cancer table with 8 random column orders and look at the spread of the predicted probability of the
# true class. That spread is exactly what feature shuffling averages away.

# %%
X, y = load_breast_cancer(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
rng = np.random.default_rng(SEED)
p_true_class = []  # one row per column order: P(true class) for every test row
for _ in range(8):
    cols = rng.permutation(X.shape[1])
    probs = forward_probs(net, Xtr[:, cols], ytr, Xte[:, cols], n_classes=2)
    p_true_class.append(probs[np.arange(len(yte)), yte])
p_true_class = np.stack(p_true_class)  # (8, M)
spread = p_true_class.std(0)
flips = ((p_true_class > 0.5).any(0) & (p_true_class < 0.5).any(0)).sum()  # right under one order, wrong under another
print(
    f"P(true class) over 8 column orders: mean per-row std {spread.mean():.4f}, max {spread.max():.4f}; "
    f"{flips} of {len(yte)} test rows change their predicted class"
)

fig, ax = plt.subplots(figsize=(6, 4))
ax.hist(spread, bins=30)
ax.set_xlabel("std of P(true class) across 8 column orders (probability units)")
ax.set_ylabel("number of test rows")
ax.set_title("Breast cancer: sensitivity to column order")

course.save_fig(fig, "4_6_column_order")

# %% [markdown]
# **What to notice.** The released network is only *nearly* invariant to column order. Two things in Part 1 depend on order:
# features are paired into groups of two (which two share a token depends on the order), and the column-identity vector of
# group `g` is row `g` of a fixed `randn` draw, so reordering changes which random vector each column gets. Training on
# randomly ordered columns taught the network to mostly ignore both, so most rows barely move, but a few borderline rows flip.
# The ensemble averages those flips away.
#
# Next: Part 5 swaps the 10-way classification head for a 5000-bucket histogram and gets full predictive distributions for regression.
