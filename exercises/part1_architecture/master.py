# %% [markdown]
# # Part 1 - The architecture: rebuilding TabPFN v2 token by token
#
# > Part 1 of 5. Time: about 2h45m. You need PyTorch and multi-head attention; nothing else.
#
# Prior Labs released the *weights* and the *inference code* of TabPFN v2, but a released
# checkpoint is only a pile of tensors. In this part you will write the network that gives those
# tensors meaning, function by function, and at the end check that **your model reproduces the
# official model's logits to 1e-9 in float64**. If it does, you understand the architecture
# well enough to reimplement it.
#
# ## Table of contents
#
# - 1.1 `nan_inf_indicator` - telling the model what was missing
# - 1.2 `impute` and `standardise` - statistics from the train rows only
# - 1.3 `encode_targets` - the label column, with test labels hidden
# - 1.4 `attend` - plain attention, with a shared key/value head
# - 1.5 `FeatureAttention` - columns talk to each other, one row at a time
# - 1.6 `ItemAttention` - rows talk to rows, with the train/test rule
# - 1.7 `Block` - one layer of the model
# - 1.8 `TabPFNFromScratch` - tokens, 12 blocks, a decoder head
# - 1.9 Loading the released weights and checking against the official model
# - 1.10 Payoff: look inside your model (no code to write)
#
# ## Learning objectives
#
# After this part you should be able to:
#
# - explain how a table of any shape becomes a fixed grid of 192-d tokens (feature groups of 2, one extra
#   token for the label, one random "column identity" vector per group);
# - state the **train/test attention rule** and say why it makes each test prediction independent of the
#   other test rows (and what that buys: caching the training keys/values once);
# - explain why TabPFN does attention in *two directions* (across columns inside a row, across rows
#   inside a column) and why that, not a flattened token sequence, is what lets it eat tables of any size;
# - account for every one of the 7.2M parameters;
# - verify a from-scratch reimplementation against a reference numerically, in a way that fails
#   when the logic is wrong rather than when the rounding is.
#
# ## Setup and how the exercises work
#
# Each exercise is a stub with the **exact signature of the reference code in `tfs/model.py`** (the answer key). Fill it in, then
# run the test cell right below it. A test either prints a green check or raises an `AssertionError` that says what
# is wrong (shape, value, max difference). Until you implement a stub, its test raises `NotImplementedError`.
#
# Rules of the game:
#
# - Exact comparisons run in **float64 on CPU** (Apple's MPS backend has no float64). Float32 would
#   only tell you the rounding differs; float64 tells you the *logic* differs. Everything in this part runs on CPU.
# - Later exercises use *your* earlier functions, so do them in order. If you get stuck, the hints are collapsed
#   in `exercises.ipynb` (and written out below each exercise in `exercises.py`).
# - Shape letters (same as the official code): `R` rows (train + test), `N` train rows, `M` test rows,
#   `B` batch of datasets, `C` feature columns, `G` feature groups, `F` features per group (2),
#   `T` tokens per row (`G + 1`: the feature groups plus the label), `E` embedding size (192), `H` heads (6), `D` head size (32).
#
# ## Introduction: the whole model in one picture
#
# ```
# table (R x C) --> group features in pairs --> encode each cell-group to a 192-d token
# y_train (N)   --> encode targets (test rows get "missing") --> one extra token per row
#                                  |
#                    grid of tokens: R rows x (G + 1) columns
#                                  |
#          +------- repeat 12 times (one "block") -------+
#          | 1. attention ACROSS COLUMNS within each row   |  features talk to each other and to
#          |    + residual, LayerNorm                       |  this row's label token
#          | 2. attention ACROSS ROWS within each column    |  test rows read train rows;
#          |    + residual, LayerNorm                       |  train rows never read test rows
#          | 3. MLP on every token + residual, LayerNorm    |
#          +------------------------------------------------+
#                                  |
#           take the label-column token of each TEST row --> MLP --> logits
# ```
#
# There is no "fit" step. The training table goes into the *same forward pass* as the test rows, and the weights
# were learned once, in pretraining, on millions of synthetic tables (Parts 2 and 3). Classification
# at test time is therefore a function of the whole labelled table: **in-context learning on tabular data**.
#
# The grid is why one network handles any table: it has one token per (row, feature group), so a table with more
# rows or columns gives a bigger grid, and the same weights are applied at every cell and every row.

# %%


import math

import einops
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from jaxtyping import Bool, Float
from sklearn.datasets import load_breast_cancer, load_wine
from sklearn.model_selection import train_test_split
from torch import Tensor

import tests
from tfs import course
from tfs.inference import forward_probs
from tfs.model import Config, count_params  # `Config` is plain bookkeeping, so we reuse it

SEED = 0
course.set_seed(SEED)
torch.set_grad_enabled(False)  # inference only in this part
print("torch", torch.__version__, "| the exercises run on CPU in float32; the tests switch to float64 themselves")

# %% [markdown]
# ## 1.1 `nan_inf_indicator`: telling the model what was missing
#
# > ##### Difficulty: 🔴⚪⚪⚪⚪
# > ##### Importance: 🔵🔵⚪⚪⚪
# >
# > You should spend up to ~5 minutes on this exercise.
#
# Real tables have holes (NaN) and sometimes infinities. A neural network cannot eat NaN, so TabPFN does two
# things to each cell: it **replaces** the bad value with the column's training mean (exercise 1.2), and it
# **records what was wrong** in a parallel channel. This exercise builds that channel.
#
# For every cell produce a number of the same shape and dtype as `x`:
#
# | cell is | indicator |
# |---|---|
# | NaN | `NAN_INDICATOR = -2.0` |
# | +inf | `POS_INF_INDICATOR = 2.0` |
# | -inf | `NEG_INF_INDICATOR = 4.0` |
# | anything else | `0.0` |
#
# *Why this matters:* once NaN is replaced by the mean, "this value is missing" and "this value happens to be
# average" look identical. Without the flag the model could not learn that missingness itself is informative
# (and in the prior, missingness is generated at random, so it must learn to *ignore* it where it is noise).
# The three distinct values keep NaN, +inf and -inf apart.
#
# *Failure mode:* comparisons with NaN are always False (`nan > 0` is False, `nan == nan` is False), so test NaN with
# `torch.isnan`, and test the sign of an infinity only after you know the cell *is* infinite.

# %%
NAN_INDICATOR, POS_INF_INDICATOR, NEG_INF_INDICATOR = -2.0, 2.0, 4.0


def nan_inf_indicator(x: Float[Tensor, "*shape"]) -> Float[Tensor, "*shape"]:
    """Extra channel telling the model which cells were NaN / +inf / -inf (else 0). Same dtype as x."""
    # EXERCISE
    # TODO: combine torch.isnan, torch.isinf and the sign of x with the three constants above
    raise NotImplementedError("1.1: implement nan_inf_indicator")
    # SOLUTION
    return (
        torch.isnan(x) * NAN_INDICATOR
        + (torch.isinf(x) & (x > 0)) * POS_INF_INDICATOR
        + (torch.isinf(x) & (x < 0)) * NEG_INF_INDICATOR
    ).to(x.dtype)
    # END


tests.test_nan_inf_indicator(nan_inf_indicator)

# %% [markdown]
# HINT
# Each of the three terms is a boolean tensor times a constant. Booleans multiply like 0/1, and you can add the three
# terms (a cell can only be one of the three). Finish with `.to(x.dtype)`.

# %% [markdown]
# ## 1.2 `impute` and `standardise`: statistics from the train rows only
#
# > ##### Difficulty: 🔴🔴⚪⚪⚪
# > ##### Importance: 🔵🔵🔵🔵⚪
# >
# > You should spend up to ~15 minutes on this exercise.
#
# The network has a single learned linear layer for *all* feature cells, so the numbers it receives must be free of NaN and on a
# common scale. Two small functions do that, and both follow one rule: **every statistic is measured on the train rows**
# (`x[:n_train]`) and then applied to all rows.
#
# - **`impute(x, n_train) -> (x, flags)`.** Compute `flags = nan_inf_indicator(x)` (1.1) *first*, then replace every NaN/inf
#   by the mean of the *finite train* values of its column (a column with no finite train value gets 0).
# - **`standardise(x, n_train)`.** `(x - mean) / (std + eps)` with the train mean and the unbiased train std (`.std(0)`).
#   Two guards: a column whose train std is 0 gets std 1, and with a single train row (std undefined) use std 1.
#   `eps = torch.finfo(x.dtype).eps` is tiny, but the official code adds it, so the 1e-9 check at the end needs it.
#
# Both take `x` with the rows first, `(R, ...)`, and reduce over axis 0 only, so the axes that follow (datasets, feature
# groups) never mix. You will reuse `impute` for the labels in 1.3.
#
# *Why train rows only?* The test rows are supposed to be unseen. Using their mean or variance would leak them into every
# train token, break the independence of test rows (1.6), and make predictions depend on what else is in the query batch.
#
# *Failure modes:* (1) computing the flags *after* imputation (they would all be zero); (2) using the test rows in the mean
# or std; (3) `std` of a single value is NaN; (4) dividing a constant column by 0 and producing NaN.


# %%
def impute(x: Float[Tensor, "R ..."], n_train: int) -> tuple[Float[Tensor, "R ..."], Float[Tensor, "R ..."]]:
    """Replace NaN/inf by the column's mean over its finite TRAIN values. Also returns the flags, taken before."""
    # EXERCISE
    # TODO: flags first; then the per-column mean of the finite train values; then replace the non-finite cells by it
    raise NotImplementedError("1.2: implement impute")
    # SOLUTION
    flags = nan_inf_indicator(x)
    train = x[:n_train]
    finite = torch.isfinite(train)
    mean = torch.where(finite, train, 0).sum(0) / finite.sum(0).clamp(min=1)
    return torch.where(torch.isfinite(x), x, mean), flags
    # END


def standardise(x: Float[Tensor, "R ..."], n_train: int) -> Float[Tensor, "R ..."]:
    """Zero mean, unit (unbiased) std per column, both measured on the TRAIN rows only."""
    # EXERCISE
    # TODO: train mean and unbiased train std over axis 0 (std = 1 where it is 0, or when n_train == 1)
    # TODO: return (x - mean) / (std + torch.finfo(x.dtype).eps)
    raise NotImplementedError("1.2: implement standardise")
    # SOLUTION
    train = x[:n_train]
    std = train.std(0) if n_train > 1 else torch.ones_like(train[0])
    std = std.masked_fill(std == 0, 1)
    return (x - train.mean(0)) / (std + torch.finfo(x.dtype).eps)
    # END


tests.test_impute(impute)
tests.test_standardise(standardise)

# %% [markdown]
# HINT
# `impute` is a masked mean: with `finite = torch.isfinite(train)`, sum `torch.where(finite, train, 0)` over axis 0 and divide by
# `finite.sum(0)` (clamped to at least 1). `torch.where(torch.isfinite(x), x, mean)` then broadcasts `mean` (shape `x.shape[1:]`)
# over the rows.

# %% [markdown]
# HINT
# In `standardise`, check `n_train > 1` *before* calling `.std(0)` (which would return NaN for one row), and
# `std.masked_fill(std == 0, 1)` replaces the zero stds.

# %% [markdown]
# ### The rest of the feature encoder (given)
#
# What remains is TabPFN-specific bookkeeping rather than an idea to rediscover, so it is given. Read it once:
#
# - `group_features` zero-pads the column count to a multiple of `F` and cuts the columns into **groups of `F = 2`**; each group
#   becomes one token, so a 20-column table has 10 feature tokens per row, not 20. Inside a group, a column that is constant over
#   *all* rows carries no information: it is zeroed and the live column moves to the front.
# - `rescale_groups`: a group with one live column out of two would carry half the energy of a full one, so it is multiplied
#   by `sqrt(F / used)`.
# - `encode_features` chains them with *your* two functions and returns `(R, B, G, 2F)`: per group, the `F` standardised
#   values, then their `F` flags.
#
# The test runs the whole pipeline, built on your `impute` and `standardise`, against the reference on awkward tables
# (NaN, inf, constant and train-constant columns, odd column counts, a single train row).


# %%
def nonconstant_mask(x: Float[Tensor, "R ..."]) -> Bool[Tensor, "..."]:
    """True where a column is NOT constant over all rows (train + test)."""
    return ~(x[1:] == x[0]).all(0)


def group_features(x_RBC: Float[Tensor, "R B C"], F: int) -> Float[Tensor, "R B G F"]:
    """GIVEN (official detail): zero-pad C to a multiple of F, cut into groups of F, and inside each group
    move the non-constant columns to the front and zero the constant ones."""
    x = Fn.pad(x_RBC, (0, -x_RBC.shape[-1] % F))
    x = einops.rearrange(x, "r b (g f) -> r b g f", f=F)
    keep = nonconstant_mask(x)  # (B, G, F)
    order = torch.argsort((~keep).to(torch.int8), dim=-1, stable=True)  # non-constant first
    x = torch.gather(x, -1, order[None].expand_as(x))
    slot_used = torch.arange(F, device=x.device) < keep.sum(-1, keepdim=True)  # the first n_keep slots
    return torch.where(slot_used, x, 0.0)


def rescale_groups(x: Float[Tensor, "R B G F"], F: int) -> Float[Tensor, "R B G F"]:
    """GIVEN (official detail): scale a group with `used` live columns by sqrt(F / used); zero constant columns."""
    keep = nonconstant_mask(x)
    used = keep.sum(-1, keepdim=True).clamp(min=1)
    return torch.where(keep, x * torch.sqrt(F / used), 0.0)


def encode_features(x_RBC: Float[Tensor, "R B C"], n_train: int, F: int) -> Float[Tensor, "R B G twoF"]:
    """GIVEN: raw table -> [F standardised values, F NaN/inf flags] per (row, dataset, feature group)."""
    x = group_features(x_RBC, F)
    x, flags = impute(x, n_train)
    x = rescale_groups(standardise(x, n_train), F)
    return torch.cat([x, flags], -1)


tests.test_encode_features(encode_features)

# %% [markdown]
# ## 1.3 `encode_targets`: the label column, with test labels hidden
#
# > ##### Difficulty: 🔴🔴⚪⚪⚪
# > ##### Importance: 🔵🔵🔵⚪⚪
# >
# > You should spend up to ~15 minutes on this exercise.
#
# The label becomes one extra token per row. Train rows show their label; **test rows must not**, because the whole point is to predict it. The
# trick is that test rows use the same code path as missing values: `y` is padded with NaN for the `R - N` test rows, run
# through your `impute` from 1.2, and the model sees a flag of `-2` ("missing") with the
# train-mean value as a filler. So *missing label* is a first-class input the network learned to treat
# as "predict me".
#
# For **classification** there is one more step: **re-index the labels by rank among the train labels**. If the
# train labels are `{2, 5, 9}` they become `{0, 1, 2}`. Class ids carry no meaning to the network, so the dense ids
# `0..K-1` are what it was trained on, whatever the user's labels were.
#
# Implement `encode_targets(y_NB, R, is_classification)`, returning `(R, B, 2)`: `[value, flag]` per row.
#
# *Failure modes and consequences:*
#
# - A class that never occurs among the **train** rows gets no id, so the model cannot predict it, however obviously the test row
#   belongs to it. (Part 3's loss therefore ignores such test rows.)
# - The imputed value of a test row (the train mean, then re-indexed) is a meaningless number. That is fine: the flag tells the
#   model to ignore it. Do not "fix" it.
# - Do not modify `y_NB` in place; the caller still needs the original labels.


# %%
def encode_targets(y_NB: Float[Tensor, "N B"], R: int, is_classification: bool) -> Float[Tensor, "R B 2"]:
    """Train labels -> one [value, NaN flag] vector per row, train and test.

    Test rows are padded with NaN, so the model sees flag -2 ("missing") and the train-mean value.
    For classification the labels are re-indexed to 0..K-1 by rank among the train labels.
    """
    N, B = y_NB.shape
    # EXERCISE
    # TODO: pad y_NB with R - N rows of NaN (the test labels are "missing"), then impute (1.2)
    # TODO: if is_classification: per dataset b, replace every value by its rank among the unique TRAIN labels
    # TODO: return (R, B, 2): [value, flag] per row
    raise NotImplementedError("1.3: implement encode_targets")
    # SOLUTION
    y = Fn.pad(y_NB, (0, 0, 0, R - N), value=float("nan"))  # test labels are "missing"
    y, flags = impute(y, N)
    if is_classification:
        for b in range(B):  # datasets can have different label sets
            y[:, b] = torch.searchsorted(torch.unique(y[:N, b]), y[:, b].contiguous())
    return torch.stack([y, flags], -1)
    # END


tests.test_encode_targets(encode_targets)

# %% [markdown]
# HINT
# `Fn.pad(y_NB, (0, 0, 0, R - N), value=float("nan"))` appends `R - N` NaN rows (pad tuples list the *last* axis first);
# `torch.cat` with a `torch.full` block works too. Then `y, flags = impute(y, N)`.

# %% [markdown]
# HINT
# `torch.unique` returns the train labels sorted, `u`. The rank of a value `v` is the position where it would be inserted
# into `u`: `torch.searchsorted(u, v)`. Loop over the datasets (each has its own label set), and finish with
# `torch.stack([y, flags], -1)` to get `(R, B, 2)`.

# %% [markdown]
# ## 1.4 `attend`: plain attention, with a shared key/value head
#
# > ##### Difficulty: 🔴🔴⚪⚪⚪
# > ##### Importance: 🔵🔵⚪⚪⚪
# >
# > You should spend up to ~10 minutes on this exercise.
#
# You know multi-head attention. The only twists here are **layout** and **a shared head**:
#
# - `q` has shape `(batch, Lq, H, D)`; `k` and `v` have shape `(batch, Lk, Hk, D)` with `Hk` either `H` (normal) or `1`.
#   When `Hk = 1`, all `H` query heads read the *same* key/value head (**multi-query attention**). The released model uses this
#   for test rows (1.6), so that only 1/6 of the keys and values has to be cached.
# - No masks, no dropout, no biases. (The train/test rule in 1.6 is done by *choosing which rows go in as keys*, not by a mask.)
#
# Implement `MultiHeadAttention.attend`, returning `(batch, Lq, H*D)` (heads concatenated). Use the standard scaled
# dot-product: `softmax(q k^T / sqrt(D)) v`, with the softmax over the **keys** axis.
#
# *Failure modes:* softmax over the wrong axis (queries instead of keys) gives outputs that look plausible and
# train badly; forgetting `1/sqrt(D)` flattens attention to near one-hot as `D` grows (the logits' variance is `D`).
# You may use your own matmuls or `F.scaled_dot_product_attention`; the test compares against the latter.


# %%
class MultiHeadAttention(nn.Module):
    """Plain multi-head attention, no biases (as in TabPFN)."""

    def __init__(self, E: int, H: int):
        super().__init__()
        self.H, self.D = H, E // H
        self.Wq = nn.Linear(E, E, bias=False)
        self.Wk = nn.Linear(E, E, bias=False)
        self.Wv = nn.Linear(E, E, bias=False)
        self.Wo = nn.Linear(E, E, bias=False)

    def attend(
        self,
        q: Float[Tensor, "batch q_pos H D"],
        k: Float[Tensor, "batch k_pos Hk D"],
        v: Float[Tensor, "batch k_pos Hk D"],
    ) -> Float[Tensor, "batch q_pos E"]:
        """softmax(q k^T / sqrt(D)) v per head, heads merged at the end. Hk is H, or 1 for a K/V head shared by all heads."""
        # EXERCISE
        # TODO: broadcast a single k/v head to H heads, scores = q k^T / sqrt(D) per head, softmax over k_pos, weight v, merge heads
        raise NotImplementedError("1.4: implement MultiHeadAttention.attend")
        # SOLUTION
        k, v = k.expand(-1, -1, self.H, -1), v.expand(-1, -1, self.H, -1)
        scores = einops.einsum(q, k, "batch q_pos h d, batch k_pos h d -> batch h q_pos k_pos") / math.sqrt(self.D)
        out = einops.einsum(scores.softmax(-1), v, "batch h q_pos k_pos, batch k_pos h d -> batch q_pos h d")
        return einops.rearrange(out, "batch q_pos h d -> batch q_pos (h d)")
        # END

    def split(self, t: Float[Tensor, "... E"]) -> Float[Tensor, "... H D"]:
        """Split the last axis into heads."""
        return einops.rearrange(t, "... (h d) -> ... h d", h=self.H)


tests.test_attend(MultiHeadAttention)

# %% [markdown]
# HINT
# `k.expand(-1, -1, H, -1)` turns a size-1 head axis into `H` views of the same memory. With named axes the rest reads like the maths:
# `einops.einsum(q, k, "batch q_pos h d, batch k_pos h d -> batch h q_pos k_pos")`, divide by `sqrt(D)`, softmax over `k_pos`, a second
# `einsum` with `v`, and `einops.rearrange(out, "batch q_pos h d -> batch q_pos (h d)")` to merge the heads. (Plain `transpose` and `@` work too.)

# %% [markdown]
# ## 1.5 `FeatureAttention.forward`: columns talk to each other, one row at a time
#
# > ##### Difficulty: 🔴🔴⚪⚪⚪
# > ##### Importance: 🔵🔵🔵⚪⚪
# >
# > You should spend up to ~10 minutes on this exercise.
#
# Step 1 of every block. Fix a single row. It has `G` feature tokens and one label token (`T = G + 1` tokens in total). Every
# token attends to every other token **in that row**, so the features can combine (this feature pair interacts with
# that one) and the label token (train rows) can read the features. A row never looks at other rows here, so rows
# are independent and we fold them into the batch dimension: input `(B*R, T, E)`.
#
# Implement `forward`: project to q, k, v with `Wq, Wk, Wv`, split into heads (`self.split`), call `self.attend`, project with `Wo`.
#
# *Notice what is missing:* there is no positional encoding and no mask. The attention treats the tokens as a **set**. How can the
# model tell column 3 from column 5, then? Only through the "column identity" vector that 1.8 adds to each token. Delete that and the
# model is blind to column order (it is *equivariant*: permuting the columns permutes the outputs). The test checks this equivariance too.


# %%
class FeatureAttention(MultiHeadAttention):
    """Step 1 of a block: within ONE row, every column-token attends to every other
    (including the label token). Rows are independent -> rows go into the batch dim."""

    def forward(self, x: Float[Tensor, "batch T E"]) -> Float[Tensor, "batch T E"]:
        """`batch` = B*R: every row of every table, each attended over independently."""
        # EXERCISE
        # TODO: q, k, v = split(Wq(x)), split(Wk(x)), split(Wv(x)); out = Wo(attend(q, k, v))
        raise NotImplementedError("1.5: implement FeatureAttention.forward")
        # SOLUTION
        q, k, v = self.split(self.Wq(x)), self.split(self.Wk(x)), self.split(self.Wv(x))
        return self.Wo(self.attend(q, k, v))
        # END


tests.test_feature_attention(FeatureAttention)

# %% [markdown]
# HINT
# Three linear projections, each followed by `self.split` (to `(batch, T, H, D)`), then `self.attend(q, k, v)` and finally
# `self.Wo` on the concatenated heads.

# %% [markdown]
# ## 1.6 `ItemAttention.forward`: rows talk to rows, with the train/test rule
#
# > ##### Difficulty: 🔴🔴🔴🔴⚪
# > ##### Importance: 🔵🔵🔵🔵🔵
# >
# > You should spend up to ~30 minutes on this exercise.
#
# This is the heart of TabPFN: the place where test rows *read the training set*. Fix a single column of the grid. It has `R`
# tokens (one per row) and they attend to each other, subject to **the rule**:
#
# 1. **Train rows (0..N-1) attend to all train rows**, including themselves. They never see a test row.
# 2. **Test rows (N..R-1) attend only to train rows**, never to themselves and never to other test rows.
# 3. **Multi-query (v2 detail):** train queries use all `H` key/value heads as normal, but test queries use all `H` *query* heads
#    that all read the **same single key/value head, head 0**.
#
# We implement the rule without a mask matrix, simply by choosing what goes in as keys and values: keys/values are computed
# from `x[:, :N]` only. Then train queries and test queries each call `attend` on those train-only keys.
#
# *Why this rule?* Three reasons, in order of importance:
#
# - **Test rows are independent.** Prediction *i* does not depend on the other test rows (or on how many there are), so
#   there is no information leak between test points and the answer for a row does not change if you predict it alone or in a batch of 10,000.
#   (The test checks exactly this: perturb test row *j*, and nothing but row *j*'s own output moves.)
# - **Train rows never depend on test rows**, so the train part of the forward pass is the same for any test set. That
#   is why the official code can **cache** the training keys and values once (a "KV cache") and answer new test rows cheaply.
# - **Multi-query** shrinks that cache by 6x: only one K/V head per layer needs to be stored.
#
# *Failure modes:* (1) computing keys/values from all `R` rows, so test rows can attend to other test rows (predictions then depend on the
# rest of the query batch, and the model was never trained that way); (2) letting train rows attend to test rows (the test features
# then change how the train labels are represented: leakage in the other direction); (3) using only head 0 for the test *queries* too,
# instead of all `H` query heads reading the one shared K/V head; (4) an off-by-one at the train/test boundary (`N`).
#
# Input `x` is `(B*T, R, E)` (token columns folded into the batch dimension), `N` is the number of train rows. Return `(B*T, R, E)`.


# %%
class ItemAttention(MultiHeadAttention):
    """Step 2 of a block: within ONE column, rows attend to rows.

    The train/test rule is implemented without a mask matrix:
      * train rows (0..N-1) attend to all train rows (including themselves);
      * test rows (N..R-1) attend ONLY to train rows - never to themselves or other test rows.
      * v2 detail ("multi-query" for test rows): test queries use all 6 heads but all
        read the SAME single key/value head (head 0). Only 1/6 of K/V needs caching.
    """

    def forward(self, x: Float[Tensor, "batch R E"], N: int) -> Float[Tensor, "batch R E"]:
        """`batch` = B*T: every token column of every table; the first N of the R rows are train rows."""
        # EXERCISE
        # TODO: q from ALL rows; k, v from the first N rows only
        # TODO: train queries attend to all heads of k, v; test queries to head 0 of k, v only
        # TODO: concatenate train and test outputs along the row dim, then Wo
        raise NotImplementedError("1.6: implement ItemAttention.forward")
        # SOLUTION
        q = self.split(self.Wq(x))
        k, v = self.split(self.Wk(x[:, :N])), self.split(self.Wv(x[:, :N]))
        out_train = self.attend(q[:, :N], k, v)
        out_test = self.attend(q[:, N:], k[:, :, :1], v[:, :, :1])  # head 0 only
        return self.Wo(torch.cat([out_train, out_test], 1))
        # END


tests.test_item_attention(ItemAttention)

# %% [markdown]
# HINT
# Compute `q = self.split(self.Wq(x))` for all rows but `k`, `v` only from `x[:, :N]`. After `split`, `k` is `(batch, N, H, D)`: use
# `q[:, :N]` with the full `k, v`, and `q[:, N:]` with `k[:, :, :1], v[:, :, :1]` (keep the dimension: slice, don't index).

# %% [markdown]
# HINT
# Your `attend` already accepts a single K/V head (`Hk = 1`), so the multi-query part is just `k[:, :, :1]`.
# Finally `torch.cat([out_train, out_test], 1)` restores the row order, and then apply `self.Wo` once to the whole thing.

# %% [markdown]
# ## 1.7 `Block.forward`: one layer of the model
#
# > ##### Difficulty: 🔴🔴🔴⚪⚪
# > ##### Importance: 🔵🔵🔵🔵⚪
# >
# > You should spend up to ~20 minutes on this exercise.
#
# One block chains three sublayers, each with a **residual connection followed by LayerNorm** (post-LN):
#
# ```
# h = LN1(h + FeatureAttention(h))      # within each row, across the G+1 tokens
# h = LN2(h + ItemAttention(h, N))      # within each column, across the R rows
# h = LN3(h + MLP(h))                   # per token
# ```
#
# The block's input is the grid `x: (B, R, T, E)`. The attentions want different folded layouts, so you have to **reshape**
# between them: `(B*R, T, E)` for feature attention (rows into the batch), then `(B*T, R, E)` for item attention (columns into the batch),
# then back to `(B, R, T, E)`. The reshapes are the whole difficulty: if you swap `R` and `T` somewhere
# the shapes still fit and the numbers are silently wrong, which is exactly what the float64 comparison catches.
#
# `__init__` is given. Look at it: **LayerNorms have no learnable parameters**, there are **no biases** inside the block,
# and every projection that writes back into the residual stream (`Wo` of both attentions, the MLP's second layer) is
# **initialised to zero**. So a freshly built block is just LayerNorm of its input and training *grows* the layer out of the
# identity. The test checks this property too.


# %%
class Block(nn.Module):
    """One TabPFN layer: feature-attn -> item-attn -> MLP, each with residual + post-LN."""

    def __init__(self, E: int, H: int):
        super().__init__()
        self.feat_attn = FeatureAttention(E, H)
        self.item_attn = ItemAttention(E, H)
        self.mlp = nn.Sequential(nn.Linear(E, 4 * E, bias=False), nn.GELU(), nn.Linear(4 * E, E, bias=False))
        self.ln1, self.ln2, self.ln3 = (nn.LayerNorm(E, elementwise_affine=False) for _ in range(3))
        # Xavier for q/k/v, ZERO for every projection that writes back into the residual stream
        for att in (self.feat_attn, self.item_attn):
            for W in (att.Wq, att.Wk, att.Wv):
                nn.init.xavier_uniform_(W.weight)
            nn.init.zeros_(att.Wo.weight)
        nn.init.zeros_(self.mlp[2].weight)

    def forward(self, x: Float[Tensor, "B R T E"], N: int) -> Float[Tensor, "B R T E"]:
        B = x.shape[0]
        # EXERCISE
        # TODO: feature attention with rows folded into the batch, (B*R, T, E); residual, ln1; unfold
        # TODO: item attention with token COLUMNS folded into the batch, (B*T, R, E); residual, ln2; unfold
        # TODO: MLP on every token, residual, ln3
        raise NotImplementedError("1.7: implement Block.forward")
        # SOLUTION
        rows = einops.rearrange(x, "b r t e -> (b r) t e")
        x = einops.rearrange(self.ln1(rows + self.feat_attn(rows)), "(b r) t e -> b r t e", b=B)

        cols = einops.rearrange(x, "b r t e -> (b t) r e")
        x = einops.rearrange(self.ln2(cols + self.item_attn(cols, N)), "(b t) r e -> b r t e", b=B)

        return self.ln3(x + self.mlp(x))
        # END


tests.test_block(Block)

# %% [markdown]
# HINT
# `einops.rearrange` names every axis, so folding is `rearrange(x, "b r t e -> (b r) t e")` for feature attention and
# `rearrange(x, "b r t e -> (b t) r e")` for item attention. Unfolding is the same pattern reversed, with `b=B` to tell einops how to split.

# %% [markdown]
# HINT
# With plain torch the trap is the unfolding after item attention: `.reshape(B, T, R, E).transpose(1, 2)` is right, a direct
# `.reshape(B, R, T, E)` silently mixes rows and columns. einops can't make that mistake: the pattern says where each axis goes.
# The MLP and `ln3` act on the last axis, so they need no folding.

# %% [markdown]
# ## 1.8 `TabPFNFromScratch`: tokens, 12 blocks, a decoder head
#
# > ##### Difficulty: 🔴🔴⚪⚪⚪
# > ##### Importance: 🔵🔵🔵⚪⚪
# >
# > You should spend up to ~15 minutes on this exercise.
#
# Time to assemble the model. `__init__` is given: three embedding layers (`x_embed`: 4 -> 192 for `[2 values, 2 flags]`, `y_embed`: 2 -> 192
# for `[label, flag]`, `col_embed`: 48 -> 192 for column identity), the stack of blocks and a 2-layer MLP head.
#
# **`column_identity(G, device, dtype)`**: because the attention treats tokens as a set (see 1.5), the model needs to be able to
# tell feature group 3 from group 5. Each group gets a random vector from `torch.randn` with a **fixed seed**
# (`cfg.column_embedding_seed`, generated on CPU and then moved, so the vectors are the same on every device), passed through the
# learned linear `col_embed`. The vectors are random rather than learned so the same weights work for tables with any number of
# columns (a learned table of 85 position embeddings could not extend to column 86). The fixed seed is essential:
# a *different* random vector at inference than in training would make the weights meaningless.
#
# **`embed(x_RBC, y_NB)`** builds the token grid `(B, R, T, E)`, with `T = G + 1`:
#
# 1. `encode_features` -> `x_embed` -> `(R, B, G, E)`; add `column_identity` (it is `(G, E)`, so it broadcasts over rows and datasets).
# 2. `encode_targets` -> `y_embed` -> `(R, B, E)`; add an axis to make it one token column, `(R, B, 1, E)`.
# 3. Concatenate with the label column **last**, then move the dataset axis first: `(B, R, T, E)`.
#
# **`forward(x_RBC, y_NB)`**: `embed`, run the blocks, and decode the **label token of each test row**, `h[:, N:, -1]`, with `head`.
# Return `(M, B, n_out)`. Keeping `embed` separate from `forward` lets you look at the grid before and after any block (1.10b does).
#
# The model's input and output keep the official `(rows, datasets, ...)` order, so it is a drop-in for the released code;
# the blocks inside work dataset-first.
#
# *Failure mode:* the label column goes **last** (the decoder reads `h[:, N:, -1]`). Put it first and the shapes still fit, but the head
# decodes a feature token: the test catches it.
#
# `load_official_checkpoint` calls the loader given in 1.9; leave it as is.


# %%
class TabPFNFromScratch(nn.Module):
    """TabPFN v2: encoders, `nlayers` blocks of feature + item attention, and a decoder head on the test rows' label tokens."""

    def __init__(self, cfg: Config | None = None):
        super().__init__()
        cfg = cfg or Config()
        E, F = cfg.emsize, cfg.features_per_group
        self.cfg = cfg
        self.x_embed = nn.Linear(2 * F, E, bias=False)  # [F values, F nan-flags] -> E
        self.y_embed = nn.Linear(2, E)  # [y value, nan-flag] -> E
        self.col_embed = nn.Linear(E // 4, E)  # random column identity -> E
        self.blocks = nn.ModuleList(Block(E, cfg.nhead) for _ in range(cfg.nlayers))
        self.head = nn.Sequential(nn.Linear(E, 4 * E), nn.GELU(), nn.Linear(4 * E, cfg.n_out))

    def column_identity(self, G: int, device: torch.device | str, dtype: torch.dtype) -> Float[Tensor, "G E"]:
        """A random (fixed-seed) vector per feature group, through the learned col_embed."""
        # EXERCISE
        # TODO: g = torch.Generator().manual_seed(cfg.column_embedding_seed); r = torch.randn((G, E // 4), generator=g, dtype=dtype)
        #       (drawn on CPU, THEN moved to `device`), return self.col_embed(r)
        raise NotImplementedError("1.8: implement column_identity")
        # SOLUTION
        g = torch.Generator().manual_seed(self.cfg.column_embedding_seed)
        r = torch.randn((G, self.cfg.emsize // 4), generator=g, dtype=dtype).to(device)
        return self.col_embed(r)
        # END

    def embed(self, x_RBC: Float[Tensor, "R B C"], y_NB: Float[Tensor, "N B"]) -> Float[Tensor, "B R T E"]:
        """The token grid: G feature tokens (+ column identity) and the label token LAST, per row.

        Args:
            x_RBC: all rows of B tables, the N train rows first.
            y_NB: the train labels.
        """
        R, N = x_RBC.shape[0], y_NB.shape[0]
        # EXERCISE
        # TODO: feature tokens: x_embed(encode_features(...)) + column_identity -> (R, B, G, E)
        # TODO: label tokens: y_embed(encode_targets(...)) with an extra token axis -> (R, B, 1, E)
        # TODO: concatenate (label LAST) and move the dataset axis first -> (B, R, T, E)
        raise NotImplementedError("1.8: implement TabPFNFromScratch.embed")
        # SOLUTION
        tok_x = self.x_embed(encode_features(x_RBC, N, self.cfg.features_per_group))  # (R, B, G, E)
        tok_x = tok_x + self.column_identity(tok_x.shape[2], x_RBC.device, tok_x.dtype)
        tok_y = self.y_embed(encode_targets(y_NB, R, self.cfg.is_classification))[:, :, None]  # (R, B, 1, E)
        return einops.rearrange(torch.cat([tok_x, tok_y], dim=2), "r b t e -> b r t e")
        # END

    def forward(self, x_RBC: Float[Tensor, "R B C"], y_NB: Float[Tensor, "N B"]) -> Float[Tensor, "M B n_out"]:
        """Logits for the M = R - N test rows: embed, run the blocks, decode the test rows' label tokens."""
        N = y_NB.shape[0]
        # EXERCISE
        # TODO: h = self.embed(...); every block with N; self.head on the test rows' label tokens; return (M, B, n_out)
        raise NotImplementedError("1.8: implement TabPFNFromScratch.forward")
        # SOLUTION
        h = self.embed(x_RBC, y_NB)
        for block in self.blocks:
            h = block(h, N)
        return einops.rearrange(self.head(h[:, N:, -1]), "b m o -> m b o")
        # END

    def load_official_checkpoint(self, state_dict: dict[str, Tensor]) -> "TabPFNFromScratch":
        """Translate Prior Labs' key names (and fused tensor layout) into ours (see 1.9)."""
        return load_official_checkpoint(self, state_dict)


tests.test_model(TabPFNFromScratch)

# %% [markdown]
# HINT
# `self.x_embed(encode_features(...))` is `(R, B, G, E)` and `column_identity(G, ...)` is `(G, E)`: just add them.
# `self.y_embed(encode_targets(...))[:, :, None]` is `(R, B, 1, E)`. `torch.cat` on axis 2, then
# `einops.rearrange(h, "r b t e -> b r t e")`.

# %% [markdown]
# HINT
# In `forward`, `h[:, N:, -1]` is `(B, M, E)`; `self.head` maps it to `(B, M, n_out)`, and the function must return
# `(M, B, n_out)`: `"b m o -> m b o"`.

# %% [markdown]
# ## 1.9 Loading the released weights and checking against the official model
#
# > ##### Difficulty: 🔴🔴⚪⚪⚪
# > ##### Importance: 🔵🔵⚪⚪⚪
# >
# > You should spend up to ~15 minutes on this exercise.
#
# The released checkpoint stores each attention layer's projections **fused** in a tensor with a different layout than our `nn.Linear` weights:
#
# | official tensor | shape | ours |
# |---|---|---|
# | `..._w_qkv` | `(3, H, D, E)`: Q, K, V stacked, heads split out | three `nn.Linear` weights, each `(H*D, E)` |
# | `..._w_out` | `(H, D, E)` | one `nn.Linear` weight `(E, H*D)` |
#
# (Head `h` of the official `q` is `einsum("... e, h d e -> ... h d", x, w_qkv[0])`; the output projection is
# `einsum("... h d, h d e -> ... e", heads, w_out)`.) Write the two small conversions:
#
# - `split_qkv(w_qkv) -> (Wq, Wk, Wv)`
# - `fold_w_out(w_out) -> Wo`
#
# The renaming of all the *other* keys (`transformer_encoder.layers.3.mlp.linear1.weight` -> `blocks.3.mlp.0.weight` and so on) is given
# just below, in `load_official_checkpoint`.
#
# Then the real test: the **final check of the whole part**. We load the official classifier weights into *your* model, load the same
# weights into **Prior Labs' own `TabPFNV2` module**, and compare logits on awkward tables (NaN, +inf, -inf, a constant column, odd column counts, batches) in float64. They must agree to `1e-9`.
#
# *Failure modes:* `reshape` instead of the right axis order (the shapes match, the numbers do not); for `w_out` forgetting that `nn.Linear`
# stores `(out, in)`, so the matrix must be transposed.


# %%
def split_qkv(
    w_qkv: Float[Tensor, "3 H D E"],
) -> tuple[Float[Tensor, "E E"], Float[Tensor, "E E"], Float[Tensor, "E E"]]:
    """The fused official Q/K/V weight -> Wq, Wk, Wv in nn.Linear layout (out_features, in_features)."""
    # EXERCISE
    # TODO: take w_qkv[0], w_qkv[1], w_qkv[2] and merge the (H, D) axes into one
    raise NotImplementedError("1.9: implement split_qkv")
    # SOLUTION
    wq, wk, wv = einops.rearrange(w_qkv, "three h d e -> three (h d) e")
    return wq, wk, wv
    # END


def fold_w_out(w_out: Float[Tensor, "H D E"]) -> Float[Tensor, "E E"]:
    """The official output projection -> Wo in nn.Linear layout (out_features=E, in_features=H*D)."""
    # EXERCISE
    # TODO: merge (H, D) into one axis, then transpose
    raise NotImplementedError("1.9: implement fold_w_out")
    # SOLUTION
    return einops.rearrange(w_out, "h d e -> e (h d)")
    # END


tests.test_split_qkv(split_qkv)
tests.test_fold_w_out(fold_w_out)

# %% [markdown]
# HINT
# `w_qkv[j]` is `(H, D, E)` for `j` = 0, 1, 2 (q, k, v). `nn.Linear(E, E).weight` is `(out, in) = (H*D, E)`, and head `h` owns rows `h*D .. (h+1)*D`, so merging `(H, D)` into one axis is right: `einops.rearrange(w_qkv, "three h d e -> three (h d) e")`, then unpack the three.

# %% [markdown]
# HINT
# For `w_out` of shape `(H, D, E)`: the input of `Wo` is the concatenated heads `(H*D)` and the output is `E`, so the `nn.Linear` weight is `(E, H*D)`: `einops.rearrange(w_out, "h d e -> e (h d)")` merges and transposes in one step.

# %% [markdown]
# **The key renaming (given).** Read it once: it is a map of what is in the checkpoint file. The `criterion.*` keys (the regression
# bar-distribution parameters, Part 5) are skipped, and `strict=True` guarantees that every one of our parameters was set exactly once.


# %%
def load_official_checkpoint(model: nn.Module, state_dict: dict[str, Tensor]) -> nn.Module:
    """GIVEN: key-name mapping from Prior Labs' checkpoint to our module names."""
    sd = {}
    for k, v in state_dict.items():
        if k.startswith("criterion."):
            continue
        if k.startswith("encoder.") and k.endswith(".layer.weight"):
            sd["x_embed.weight"] = v
        elif k.startswith("y_encoder."):
            sd["y_embed." + k.split(".")[-1]] = v
        elif k.startswith("feature_positional_embedding_embeddings."):
            sd["col_embed." + k.split(".")[-1]] = v
        elif k.startswith("decoder_dict.standard."):
            i, p = k.split(".")[2:]
            sd[f"head.{i}.{p}"] = v
        elif k.startswith("transformer_encoder.layers."):
            i, rest = k.split(".")[2], ".".join(k.split(".")[3:])
            pre = f"blocks.{i}."
            if rest == "mlp.linear1.weight":
                sd[pre + "mlp.0.weight"] = v
            elif rest == "mlp.linear2.weight":
                sd[pre + "mlp.2.weight"] = v
            else:
                name = "feat_attn" if "between_features" in rest else "item_attn"
                if rest.endswith("_w_qkv"):
                    for w, mat in zip("qkv", split_qkv(v), strict=True):
                        sd[f"{pre}{name}.W{w}.weight"] = mat
                else:
                    sd[f"{pre}{name}.Wo.weight"] = fold_w_out(v)
        else:
            raise KeyError(f"unexpected key {k}")
    model.load_state_dict(sd, strict=True)
    return model


# %% [markdown]
# **The final check:** your whole model against Prior Labs' official module, in float64 on CPU.

# %%
ck = course.load_ckpt()
ours = TabPFNFromScratch(course.config_from_ckpt(ck)).load_official_checkpoint(ck["state_dict"]).eval()
print(
    f"our model: {count_params(ours):,} parameters  (checkpoint: {sum(v.numel() for v in ck['state_dict'].values()):,})"
)
tests.test_matches_official(TabPFNFromScratch)

# %% [markdown]
# ## 1.10 Payoff: look inside your model
#
# > ##### Difficulty: no code to write
# > ##### Importance: 🔵🔵🔵🔵⚪
# >
# > You should spend up to ~25 minutes here.
#
# Your model *is* the released model now: same weights, same function. So we can use it to ask what the network does. For each cell below
# write down your **prediction first** (a number or a sentence), *then* run it. Being wrong is useful: it marks the part of
# the architecture you have not internalised yet.
#
# ### 1.10a Parameter budget
#
# **Predict before you run:** the model has 7.2M parameters. What fraction sits in the 12 blocks, and what fraction in the embeddings and the
# decoder head? Within a block, is more of it attention or MLP? (Hint: count matrices of size `192 x 192`.)

# %%
groups = {}
for name, p in ours.named_parameters():
    key = name.split(".")[0] if not name.startswith("blocks") else "blocks." + name.split(".")[2]
    groups[key] = groups.get(key, 0) + p.numel()
total = count_params(ours)
for k_, v_ in groups.items():
    print(f"  {k_:18s} {v_:>10,}  {100 * v_ / total:5.1f}%")
per_block = sum(p.numel() for p in ours.blocks[0].parameters())
attn_params = sum(p.numel() for p in ours.blocks[0].feat_attn.parameters()) + sum(
    p.numel() for p in ours.blocks[0].item_attn.parameters()
)
print(
    f"  one block = {per_block:,} = attention {attn_params:,} (8 x 192^2) + MLP {per_block - attn_params:,} (2 x 192 x 768)"
)
print(f"  12 blocks hold {100 * 12 * per_block / total:.1f}% of all parameters")

# %% [markdown]
# *What to notice:* the blocks hold ~98% of the parameters, split exactly 50/50 between attention (two attentions x four `192 x 192` matrices)
# and the MLP (`192 x 768` twice). The embeddings are almost free, which is the price of treating every
# cell the same way, and the whole 7M-parameter model is smaller than one layer of a mid-sized language model.
# (Part 0 derives this same number from the config alone, with no weights.)
#
# ### 1.10b Decoding after every block (a "logit lens")
#
# The decoder head only ever reads the *last* block's output. But nothing stops us from applying it to the label token after
# block 1, 2, ..., 12. Setup, as always stated: breast cancer (569 rows, 30 features), **400 train / 169 test, stratified**, `random_state=0`.
#
# **Predict before you run:** plot accuracy against the block index. Does it climb smoothly from block 1, or does it sit near chance and jump?
# Where would you put the jump? (For reference, always predicting the majority class scores ~0.63.)


# %%
course.set_seed(SEED)
X, Y = load_breast_cancer(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X, Y, train_size=400, random_state=0, stratify=Y)
x_RBC = torch.tensor(np.concatenate([Xtr, Xte]), dtype=torch.float32)[:, None]
y_NB = torch.tensor(ytr, dtype=torch.float32)[:, None]
N = len(ytr)
print(
    f"x_RBC {tuple(x_RBC.shape)} {x_RBC.dtype}, y_NB {tuple(y_NB.shape)}; train {N} / test {len(yte)}, stratified; "
    f"majority-class rate on test {max(yte.mean(), 1 - yte.mean()):.3f}"
)

states = [ours.embed(x_RBC, y_NB)]  # the token grid after the embeddings, then after each block
for block in ours.blocks:
    states.append(block(states[-1], N))
print(
    f"token grid after the embeddings: {tuple(states[0].shape)} = (datasets, rows, {states[0].shape[2] - 1} feature groups + 1 label, width)"
)
lens_acc = []
for i, h in enumerate(states[1:], 1):
    pred = ours.head(h[0, N:, -1])[:, :2].argmax(-1).numpy()
    lens_acc.append(float((pred == yte).mean()))
    print(f"  after block {i:>2}: test accuracy if we decoded here = {lens_acc[-1]:.3f}")

fig, ax = plt.subplots(figsize=(6, 3.8))
ax.plot(range(1, len(lens_acc) + 1), lens_acc, marker="o")
ax.axhline(max(yte.mean(), 1 - yte.mean()), color="gray", ls="--", label="majority-class rate")
ax.set_xlabel("decode after block (1-12)")
ax.set_ylabel("test accuracy (169 held-out rows)")
ax.set_title("Logit lens on the released TabPFN v2 (breast cancer)")
ax.legend()
course.save_fig(fig, "1_10_logit_lens")

# %% [markdown]
# *What to notice:* blocks 1-8 all give 0.373, which is exactly the rate of predicting the same class for every test row (class 0 is the
# minority class here): the readout of those blocks has collapsed to a constant. Accuracy then jumps to ~0.94 at block 9 and ends at 0.959 at block 12. The test rows
# do not "gradually" learn the answer: something they can read the label from is only assembled in the later blocks. (Caveat: the head was
# trained to read block 12 only, so a low score early says *this head cannot decode block 3*, not that block 3 holds nothing. A
# per-layer trained probe would be the careful version.)
#
# ### 1.10c Where does a test row look?
#
# Take the item attention of the **last block**, in the label column, head 0 (the head every test query reads, by multi-query). For
# each test row the softmax gives a distribution over the 400 train rows. We can ask how much of it lands on training rows that
# **have the same label as the test row**.
#
# **Predict before you run:** if attention were uniform it would put ~53% of its mass on same-label rows (the base rate on this split). What mass do you expect the real model to put on same-label rows? Also: what fraction of the 10 most attended rows are among the 10 nearest neighbours (in standardised feature space)? Random would give 10/400 = 0.025.

# %%
last = ours.blocks[-1]
rows = states[-2][0]  # input of the last block (output of block 11), dataset 0: (R, C, E)
after_feat_attn = last.ln1(rows + last.feat_attn(rows))  # step 1 of the block, so we are at item attention's input
label_col = after_feat_attn[:, -1]  # (R, E)
att = last.item_attn
q_test = att.split(att.Wq(label_col))[N:, 0]  # test queries, head 0: (M, D)
k_train = att.split(att.Wk(label_col))[:N, 0]  # train keys, head 0: (N, D)
w = (q_test @ k_train.T / math.sqrt(att.D)).softmax(-1)  # (M, N)
same = ytr[None, :] == yte[:, None]
print(f"attention weights {tuple(w.shape)} (test rows x train rows)")
print(
    f"attention mass on train rows WITH THE SAME LABEL: {(w.numpy() * same).sum(1).mean():.3f} (base rate {same.mean():.3f})"
)
nearest = np.linalg.norm((Xte[:, None] - Xtr[None]) / Xtr.std(0), axis=-1).argsort(1)[:, :10]
top = w.numpy().argsort(1)[:, ::-1][:, :10]
overlap = np.mean([len(set(a_) & set(b_)) / 10 for a_, b_ in zip(nearest, top, strict=True)])
print(f"overlap between top-10 attended rows and 10 nearest neighbours: {overlap:.2f} (random would be {10 / N:.3f})")

# %% [markdown]
# *What to notice:* about 95% of this head's attention lands on same-label training rows (base rate 53%), so by the last block the test row's
# token has already worked out which class it is and attends to rows that agree. The top-attended rows overlap with the geometric nearest neighbours
# about 4x more than chance (0.11 vs 0.025) but nowhere near fully, so this is **not plain kNN in the raw feature space**: it is a learned,
# label-aware similarity. (One head, one layer, one dataset: do not over-read it.)
#
# ### 1.10d Predict with your model alone
#
# A single forward pass, raw features, no ensembling, temperature 0.9 (the v2 default). Splits are **70/30, stratified**, `random_state=1`.
#
# **Predict before you run:** accuracy on breast cancer and on wine, with no gradient step at all?


# %%
course.set_seed(SEED)
for name, loader in [("breast_cancer", load_breast_cancer), ("wine", load_wine)]:
    X, Y = loader(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, Y, test_size=0.3, random_state=1, stratify=Y)
    p = forward_probs(ours, Xtr, ytr, Xte, len(np.unique(Y)))
    print(
        f"{name:14s} accuracy {np.mean(p.argmax(1) == yte):.3f}   ({len(ytr)} train rows, {len(yte)} test rows, "
        f"{X.shape[1]} features, probabilities {p.shape}, no gradient steps)"
    )

# %% [markdown]
# ## Summary
#
# - A table becomes a **grid of tokens**: one per (row, feature group of 2) plus one per row for the label. Standardisation uses train
#   statistics only, NaN/inf are imputed *and* flagged, and a fixed-seed random vector per group gives each column an identity.
# - Each block does attention **across columns within a row**, then **across rows within a column**, then an MLP, all post-LN
#   with zero-initialised output projections.
# - The **train/test rule** (train rows see train rows; test rows see train rows, and nothing else) makes every test row independent
#   and the train-side K/V cacheable; multi-query attention for test rows shrinks that cache 6x.
# - Your implementation matches the official one to 1e-9 in float64, so you can now trust everything you read out of it.
#
# **Where next:** the weights are the *what*; the *why* is the data they were trained on. Part 2 rebuilds the unreleased prior: random causal
# graphs that generate random tables.
#
# **Optional extensions:** (1) change `ItemAttention` so test rows can also read other test rows and see how accuracy and independence
# change (the test in 1.6 should now fail, which is the point); (2) feed 2 feature columns that are exact copies of each other and look at
# what the column identity vectors do; (3) time one forward pass as a function of `N`: quadratic in rows?
