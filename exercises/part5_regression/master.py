# %% [markdown]
# # Part 5 - Regression: a whole predictive distribution from 5000 buckets
#
# > Part 5 of 5. Time: about 1.5 hours. Needs the released regressor weights (Part 0).
#
# The TabPFN regressor is **the same network** as the classifier. Only two things change:
#
# - the label token carries a real number (z-normalised with the train mean and std), with no class re-indexing;
# - the head outputs **5000 logits**, one per bucket of a fixed grid over the z-normalised target axis.
#
# So regression *is* 5000-way classification. Softmax gives bucket probabilities `p_k`; inside bucket `k` (borders `b_k < b_{k+1}`)
# the density is flat:
#
# $$p(y) = \frac{p_k}{b_{k+1} - b_k} \quad \text{for } y \in [b_k, b_{k+1}).$$
#
# This is the **bar distribution** (Müller et al. 2022, "Riemann distribution"). It can represent any shape: skewed, heavy-tailed,
# multi-modal. A Gaussian head (predict a mean and a variance) can't do that, and under a PFN-style loss it would be forced to put
# its mass *between* two modes. The cost is resolution: the density is a histogram.
#
# **Full support.** With flat buckets, a target outside `[b_0, b_K]` would have density 0 and infinite loss. v2 replaces the two
# outer buckets with **half-normal tails**, so `p(y) > 0` for every real `y`.
#
# ## Learning objectives
#
# - implement the bar distribution's bucket lookup, log-density (with tails), mean and quantiles, and match Prior Labs' `FullSupportBarDistribution`;
# - run the released regressor through your Part 1 network and get RMSE equal to the official 8-member ensemble on diabetes;
# - read a predictive distribution: intervals, their coverage, and a multi-modal case a point predictor can't represent.
#
# ## How the exercises work
#
# Stubs have fixed signatures; each is followed by a test call that prints a green check or raises an `AssertionError`
# saying what is wrong. **Run the cell, read the error, think, then open the hints** (the last hint is nearly the answer).
# Reference: `tfs/bar_distribution.py`. Exact comparisons run in float64.

# %%
import warnings

import matplotlib.pyplot as plt
import numpy as np
import torch
from jaxtyping import Float, Int
from sklearn.datasets import load_diabetes
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from torch import Tensor, nn

import tests
from tfs import course
from tfs.model import count_params

warnings.filterwarnings("ignore")
SEED = 0
course.set_seed(SEED)
torch.set_grad_enabled(False)

net, ck = course.released_model("regressor")
borders = ck["state_dict"]["criterion.borders"].double()
print(f"regressor: {count_params(net):,} params, of which the 5000-way head's last layer is {768 * 5000 + 5000:,}")
print(
    f"borders: {len(borders)} values -> {len(borders) - 1} buckets, spanning [{borders[0]:.1f}, {borders[-1]:.1f}] (z units)"
)
bucket_widths = borders[1:] - borders[:-1]
print(f"bucket widths: middle {bucket_widths[2500]:.4f}, outer {bucket_widths[0]:.2f} / {bucket_widths[-1]:.2f}")

# %% [markdown]
# The borders are stored in the checkpoint. They are **not** uniform: narrow near 0, wide in the tails. They were chosen so that each
# bucket holds about the same share of targets drawn from the prior, so the resolution is spent where targets actually fall.
#
# The tails: the outer bucket of width `w` becomes a half-normal whose **median** is `w`, so half of that bucket's probability lies
# within the original bucket and half spills beyond it. A half-normal with scale `s` has median `s * Φ⁻¹(0.75)`, so `s = w / Φ⁻¹(0.75)`.
# This helper is given:


# %%
def tail_halfnormal(width: Float[Tensor, ""]) -> torch.distributions.HalfNormal:
    """Half-normal whose median equals `width` (the outer bucket's width)."""
    half = torch.distributions.HalfNormal(torch.tensor(1.0, dtype=torch.float64))
    return torch.distributions.HalfNormal(width / half.icdf(torch.tensor(0.5, dtype=torch.float64)))


# %% [markdown]
# ## 5.1 Which bucket is `y` in?
#
# > ##### Difficulty: 🔴🔴⚪⚪⚪
# > ##### Importance: 🔵🔵⚪⚪⚪
# >
# > You should spend up to ~10 minutes on this exercise.
#
# Implement `bucket_of(borders, y)`: the index `k` in `0..K-1` with `borders[k] < y <= borders[k+1]`, where `K = len(borders) - 1`.
# Two edge rules, both matching the official code:
#
# - `y == borders[0]` belongs to bucket 0 (the interval is closed on the left for the first bucket);
# - anything below `borders[0]` goes to bucket 0 and anything above `borders[-1]` to bucket `K-1` (clamp): the tails live there.
#
# *Failure mode:* `torch.searchsorted` has a `right=` flag, and the two choices differ exactly when `y` sits on a border. An off-by-one here
# shifts the density by a whole bucket for those targets, which is invisible in a plot and visible in the loss.


# %%
def bucket_of(borders: Float[Tensor, " K_plus_1"], y: Float[Tensor, "*batch"]) -> Int[Tensor, "*batch"]:
    """borders (K+1,), y (...) -> long tensor (...) of bucket indices in [0, K-1]."""
    # EXERCISE
    raise NotImplementedError("5.1: implement bucket_of")
    # SOLUTION
    y = y.double()
    idx = torch.searchsorted(borders, y, right=False) - 1
    idx[y == borders[0]] = 0
    return idx.clamp(0, len(borders) - 2)
    # END


tests.test_bucket_of(bucket_of, borders)

# %% [markdown]
# HINT
# `torch.searchsorted(borders, y, right=False)` returns the first `i` with `borders[i] >= y`. Subtract 1 to get the bucket whose right border is `borders[i]`.

# %% [markdown]
# HINT
# After `idx = searchsorted(...) - 1`: set `idx[y == borders[0]] = 0` (it would be -1), then `idx.clamp(0, K - 1)`.

# %% [markdown]
# ## 5.2 The log-density, including tails
#
# > ##### Difficulty: 🔴🔴🔴🔴⚪
# > ##### Importance: 🔵🔵🔵🔵⚪
# >
# > You should spend up to ~30 minutes on this exercise.
#
# `log_density(borders, logits, y)` returns `log p(y)`, the negative of the regression training loss. Logits have shape `(..., K)`, `y` has shape `(...)`.
#
# 1. `logp = log_softmax(logits)`; `k = bucket_of(borders, y)`;
# 2. **inner buckets:** `log p(y) = logp[k] - log(width[k])` (flat density inside the bucket);
# 3. **left tail** (`k == 0`): the bucket's mass `p_0` is spread as a half-normal going *left* from `borders[1]`:
#    `log p(y) = logp[0] + log HN_left.pdf(borders[1] - y)`;
# 4. **right tail** (`k == K-1`): same, going *right* from `borders[-2]`: `log p(y) = logp[K-1] + log HN_right.pdf(y - borders[-2])`.
#
# Clamp the half-normal argument at `1e-8` so `y` exactly on the inner border doesn't give `log 0`. Work in float64.
#
# Check your understanding of the tail first: the half-normal's density integrates to 1 over `[0, ∞)`, so `p_0 · HN.pdf` integrates to `p_0`,
# the same total mass the flat bucket had. Only its *shape* changes. That is why the result is still a normalised density.


# %%
def log_density(
    borders: Float[Tensor, " K_plus_1"], logits: Float[Tensor, "*batch K"], y: Float[Tensor, "*batch"]
) -> Float[Tensor, "*batch"]:
    """log p(y) under the bar distribution with half-normal tails. logits (..., K), y (...) -> (...) float64."""
    widths = borders[1:] - borders[:-1]
    K = len(widths)
    # EXERCISE
    raise NotImplementedError("5.2: implement log_density")
    # SOLUTION
    y = y.double()
    logp = torch.log_softmax(logits.double(), -1)
    k = bucket_of(borders, y)
    out = logp.gather(-1, k[..., None])[..., 0] - torch.log(widths[k])
    left, right = k == 0, k == K - 1
    hl, hr = tail_halfnormal(widths[0]), tail_halfnormal(widths[-1])
    out[left] = logp[..., 0][left] + hl.log_prob((borders[1] - y[left]).clamp(min=1e-8))
    out[right] = logp[..., -1][right] + hr.log_prob((y[right] - borders[-2]).clamp(min=1e-8))
    return out
    # END


tests.test_log_density(log_density, borders)

# %% [markdown]
# HINT
# Inner part: `logp.gather(-1, k[..., None])[..., 0] - torch.log(widths[k])`. Then *overwrite* the entries where `k == 0` or `k == K-1`.

# %% [markdown]
# HINT
# Left tail: `out[left] = logp[..., 0][left] + tail_halfnormal(widths[0]).log_prob((borders[1] - y[left]).clamp(min=1e-8))`; the right tail is symmetric with `borders[-2]` and `widths[-1]`.

# %% [markdown]
# ## 5.3 The mean
#
# > ##### Difficulty: 🔴🔴⚪⚪⚪
# > ##### Importance: 🔵🔵🔵⚪⚪
# >
# > You should spend up to ~10 minutes on this exercise.
#
# The mean of a mixture is the probability-weighted mean of its components. Inner buckets are uniform, so their mean is the midpoint.
# The tail buckets are half-normals, so their mean is **not** the midpoint: it is `borders[1] - HN.mean` on the left and
# `borders[-2] + HN.mean` on the right. Implement `mean(borders, logits) -> (...)`.
#
# *Why it matters:* the outer buckets are wide. Using their midpoint when the network puts mass there (outliers, heavy tails) shifts the mean noticeably.


# %%
def mean(borders: Float[Tensor, " K_plus_1"], logits: Float[Tensor, "*batch K"]) -> Float[Tensor, "*batch"]:
    """Mean of the predictive distribution. logits (..., K) -> (...) float64."""
    widths = borders[1:] - borders[:-1]
    # EXERCISE
    raise NotImplementedError("5.3: implement mean")
    # SOLUTION
    centres = borders[:-1] + widths / 2
    centres[0] = borders[1] - tail_halfnormal(widths[0]).mean
    centres[-1] = borders[-2] + tail_halfnormal(widths[-1]).mean
    return (torch.softmax(logits.double(), -1) * centres).sum(-1)
    # END


tests.test_mean(mean, borders)

# %% [markdown]
# HINT
# `centres = borders[:-1] + widths / 2`, then fix `centres[0]` and `centres[-1]`, then `(softmax(logits) * centres).sum(-1)`.

# %% [markdown]
# ## 5.4 Quantiles
#
# > ##### Difficulty: 🔴🔴🔴⚪⚪
# > ##### Importance: 🔵🔵🔵⚪⚪
# >
# > You should spend up to ~20 minutes on this exercise.
#
# Implement the inverse CDF `quantile(borders, logits, q)` for a scalar `q` in (0, 1), treating **every** bucket as flat (we ignore the tail shape here, as the reference does):
#
# 1. `cdf = softmax(logits).cumsum(-1)`;
# 2. `k` = the first bucket whose cumulative probability reaches `q` (`torch.searchsorted` on the last dim; clamp to `K-1`);
# 3. `prev` = cumulative probability *before* bucket `k` (0 if `k == 0`);
# 4. interpolate linearly inside the bucket: `borders[k] + (q - prev) / p[k] * widths[k]`, with the fraction clamped to `[0, 1]`.
#
# Quantiles give **prediction intervals**: `[quantile(0.1), quantile(0.9)]` is an 80% interval. 5.6 checks whether 80% intervals really cover 80% of test targets.


# %%
def quantile(
    borders: Float[Tensor, " K_plus_1"], logits: Float[Tensor, "*batch K"], q: float
) -> Float[Tensor, "*batch"]:
    """Inverse CDF at scalar q. logits (..., K) -> (...) float64."""
    widths = borders[1:] - borders[:-1]
    K = len(widths)
    # EXERCISE
    raise NotImplementedError("5.4: implement quantile")
    # SOLUTION
    p = torch.softmax(logits.double(), -1)
    cdf = p.cumsum(-1)
    k = torch.searchsorted(cdf, torch.full((*cdf.shape[:-1], 1), q, dtype=cdf.dtype))[..., 0].clamp(max=K - 1)
    prev = torch.where(
        k > 0, cdf.gather(-1, (k - 1).clamp(min=0)[..., None])[..., 0], torch.zeros_like(k, dtype=cdf.dtype)
    )
    frac = (q - prev) / p.gather(-1, k[..., None])[..., 0].clamp(min=1e-12)
    return borders[k] + frac.clamp(0, 1) * widths[k]
    # END


tests.test_quantile(quantile, borders)

# %% [markdown]
# HINT
# `torch.searchsorted` needs the values to search for to have the same leading dims as the sorted sequence: pass `torch.full((*cdf.shape[:-1], 1), q)` and take `[..., 0]`.

# %% [markdown]
# HINT
# `prev = torch.where(k > 0, cdf.gather(-1, (k - 1).clamp(min=0)[..., None])[..., 0], 0)`; `frac = (q - prev) / p_k`.

# %% [markdown]
# ## 5.5 Predict on real data
#
# > ##### Difficulty: 🔴⚪⚪⚪⚪
# > ##### Importance: 🔵🔵🔵⚪⚪
# >
# > You should spend up to ~10 minutes on this exercise.
#
# The network works in z-space. `TabPFNRegressor` z-normalises `y` with the **train** mean and std, runs the net, and maps the
# distribution back. Implement `predict_dist(net, Xtr, ytr, Xte)` returning `(logits, mu, sd)`: logits `(M, 5000)` for the test
# rows in z-space, and the train mean and std (`ytr.std()`, numpy's default `ddof=0`). Use float32 tensors and the `(R, 1, C)` /
# `(N, 1)` layout of Part 1.
#
# A prediction in original units is then `mean(borders, logits) * sd + mu`, and the same affine map applies to quantiles.
# Densities need one more factor: `p_y(y) = p_z(z) / sd`.


# %%
def predict_dist(
    net: nn.Module, Xtr: np.ndarray, ytr: Float[np.ndarray, " N"], Xte: np.ndarray
) -> tuple[Float[Tensor, "M K"], float, float]:
    """-> (logits (M, 5000) in z-space, mu, sd) with mu, sd from the train targets."""
    # EXERCISE
    raise NotImplementedError("5.5: implement predict_dist")
    # SOLUTION
    mu, sd = ytr.mean(), ytr.std()
    x = torch.tensor(np.concatenate([Xtr, Xte]), dtype=torch.float32)[:, None]
    y = torch.tensor((ytr - mu) / sd, dtype=torch.float32)[:, None]
    return net(x, y)[:, 0], mu, sd
    # END


tests.test_predict_dist(predict_dist, net, borders)

# %% [markdown]
# HINT
# `x = torch.tensor(np.concatenate([Xtr, Xte]), dtype=torch.float32)[:, None]`, `y = torch.tensor((ytr - mu) / sd, dtype=torch.float32)[:, None]`, return `net(x, y)[:, 0], mu, sd`.

# %% [markdown]
# ## 5.6 Read the distributions
#
# ### Point accuracy and interval coverage on diabetes
#
# Split 70/30 (not stratified: regression), `random_state=0`. **Predict before you run:** will one forward pass beat a random
# forest on 309 training rows? Will the 50/80/95% intervals cover 50/80/95% of the test targets, or be too narrow?

# %%
X, Y = load_diabetes(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X, Y, test_size=0.3, random_state=0)
print(f"diabetes X {X.shape}; train {Xtr.shape}, test {Xte.shape} (70/30, random)")
logits_z, mu, sd = predict_dist(net, Xtr, ytr, Xte)
pred_mean = mean(borders, logits_z).numpy() * sd + mu
pred_med = quantile(borders, logits_z, 0.5).numpy() * sd + mu


def rmse(p: Float[np.ndarray, " M"]) -> float:
    """Root mean squared error against the diabetes test targets."""
    return np.sqrt(np.mean((p - yte) ** 2))


print(
    f"RMSE  TabPFN mean {rmse(pred_mean):.1f} | TabPFN median {rmse(pred_med):.1f} | "
    f"ridge {rmse(Ridge().fit(Xtr, ytr).predict(Xte)):.1f} | RF {rmse(RandomForestRegressor(300, random_state=0).fit(Xtr, ytr).predict(Xte)):.1f}"
)
print(f"MAE   TabPFN mean {np.mean(np.abs(pred_mean - yte)):.1f} | TabPFN median {np.mean(np.abs(pred_med - yte)):.1f}")
for level in (0.5, 0.8, 0.95):
    a = (1 - level) / 2
    lo, hi = quantile(borders, logits_z, a).numpy() * sd + mu, quantile(borders, logits_z, 1 - a).numpy() * sd + mu
    print(
        f"  {int(level * 100)}% interval: covers {np.mean((yte >= lo) & (yte <= hi)):.2f} of test targets, mean width {np.mean(hi - lo):.0f}"
    )

# %% [markdown]
# In theory the mean minimises expected squared error and the median minimises expected absolute error. Here the mean wins on
# *both*: with 133 test points a difference of 0.6 in MAE is noise, and our median is computed with flat buckets, which is an
# approximation. Don't read a ranking into one small test set. Coverage close
# to the nominal level means the predictive distribution is **calibrated** on this data, which is something a point predictor
# can't even be asked about. (With 133 test points, coverage has a standard error of about ±0.035 at 80%.)
#
# ### A multi-modal target
#
# `y = ±2 sin(2x) + noise`, with the sign chosen at random for each row. For a given `x` there are two equally likely answers, and
# the conditional mean (≈ 0) is a value `y` almost never takes. **Predict before you run:** what does the predictive density at `x = 0.8` look like?

# %%
rng = np.random.default_rng(SEED)
xs = rng.uniform(-3, 3, 400)
ys = np.sign(rng.random(400) - 0.5) * np.sin(2 * xs) * 2 + rng.normal(0, 0.15, 400)
xq = np.array([-2.2, -0.8, 0.0, 0.8])
logits_z, mu, sd = predict_dist(net, xs[:, None], ys, xq[:, None])
print(f"train x {xs.shape}, y {ys.shape}; query x {xq.tolist()}; logits {tuple(logits_z.shape)}")

widths = borders[1:] - borders[:-1]
centres = (borders[:-1] + widths / 2).numpy()
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].scatter(xs, ys, s=5, c="0.5")
for xv in xq:
    axes[0].axvline(xv, ls="--", lw=0.8)
axes[0].set_xlabel("x")
axes[0].set_ylabel("y")
axes[0].set_title("Training data: y = ±2 sin(2x) + noise")
for i, xv in enumerate(xq):
    dens = (torch.softmax(logits_z[i].double(), -1) / widths).numpy()
    m = (centres > -4) & (centres < 4)
    axes[1].plot(centres[m] * sd + mu, dens[m] / sd, label=f"x = {xv}")
axes[1].set_xlim(-3.5, 3.5)
axes[1].set_xlabel("y")
axes[1].set_ylabel("predictive density p(y | x, D_train)")
axes[1].set_title("TabPFN predictive densities (one forward pass)")
axes[1].legend()
course.save_fig(fig, "5_6_multimodal")
for i, xv in enumerate(xq):
    print(
        f"x = {xv:+.1f}: mean {mean(borders, logits_z[i]).item() * sd + mu:+.2f}, true modes ±{abs(2 * np.sin(2 * xv)):.2f}"
    )

# %% [markdown]
# **What to notice.** Away from `x = 0` the density has **two peaks**, at `±2 sin(2x)`, and the mean sits between them, where there is
# almost no mass. At `x = 0` both branches meet and the density has one peak. A model that outputs one number would predict roughly the mean everywhere.
# The bar distribution got this from a forward pass on 400 points, with no notion of "mixture" built in anywhere.
#
# ## Where to go next
#
# - Coverage across datasets: repeat the interval check on `fetch_california_housing` (first 1000 rows; it needs internet once).
# - The bonus part: what breaks when rows are **not exchangeable**, as in time series.
