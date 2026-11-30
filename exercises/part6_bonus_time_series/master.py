# %% [markdown]
# # Bonus - When rows are not exchangeable: TabPFN on drifting, time-ordered data
#
# > Optional. Time: about 1 hour. Needs the released regressor weights (Part 0) and your Part 5 intuition.
#
# Everything TabPFN does rests on one assumption, visible in Part 1's item attention: **rows are a set**. Training rows attend to each
# other with no notion of order, and the prior (Part 2) generates i.i.d. rows (apart from the prototype-mixing option). So the model
# approximates the posterior predictive for **exchangeable** data.
#
# Financial data is the textbook violation: rows are time-ordered, relationships drift, and the future is not a reshuffle of the past.
# Two things go wrong:
#
# 1. **Evaluation:** a random train/test split puts future rows into the context. The model then interpolates between past and
#    future, which you can't do in production, so a random split is optimistic.
# 2. **Modelling:** even with an honest split, the model weights a row from two years ago the same as one from yesterday.
#
# This part measures both on a synthetic drifting market where we know the truth, then asks you to explore fixes.
#
# ## Learning objectives
#
# - implement walk-forward (rolling-origin) evaluation, the honest protocol for time-ordered data;
# - measure how optimistic a random split is under drift;
# - compare two cheap fixes, a recency window and a time feature, and reason about why each helps or doesn't.

# %%
import warnings
from collections.abc import Callable

import matplotlib.pyplot as plt
import numpy as np
import torch
from jaxtyping import Float, Int

import tests
from tfs import course
from tfs.bar_distribution import BarDistribution
from tfs.inference import table_to_tensors

warnings.filterwarnings("ignore")
SEED = 0
course.set_seed(SEED)
torch.set_grad_enabled(False)

net, ck = course.released_model("regressor")
borders = ck["state_dict"]["criterion.borders"].double()
bd = BarDistribution(borders)


def tabpfn_predict(Xtr: np.ndarray, ytr: Float[np.ndarray, " N"], Xte: np.ndarray) -> Float[np.ndarray, " M"]:
    """One forward pass of the released regressor; returns the predictive mean in original units."""
    mu, sd = ytr.mean(), ytr.std() + 1e-12
    x, y = table_to_tensors(Xtr, (ytr - mu) / sd, Xte)
    return bd.mean(net(x, y)[:, 0]).numpy() * sd + mu


# %% [markdown]
# ## A drifting market (given)
#
# 1200 "days". Four lagged signals `x_t` (think momentum, value, volatility, a macro factor). The next-day return is
# `y_t = β_t · x_t + noise` with **β drifting slowly** (a random walk), plus a regime switch at day 800 where one factor flips sign.
# The noise is heavy-tailed (Student-t, 4 degrees of freedom) because returns are. The signal-to-noise ratio is
# deliberately higher than in real markets, so the effects are visible on 1200 rows.


# %%
def make_market(
    n: int = 1200, d: int = 4, seed: int = 0
) -> tuple[Float[np.ndarray, "n d"], Float[np.ndarray, " n"], Float[np.ndarray, "n d"]]:
    """A synthetic drifting market: returns = drifting beta . signals + Student-t noise, with a regime switch at day 800."""
    r = np.random.default_rng(seed)
    X = r.normal(0, 1, (n, d))
    beta = np.cumsum(r.normal(0, 0.05, (n, d)), 0) + r.normal(0, 0.5, d)
    beta[800:, 0] *= -1  # regime switch
    y = (X * beta).sum(1) + 0.5 * r.standard_t(4, n)
    return X.astype(np.float32), y, beta


X, y, beta = make_market()
print(f"X {X.shape} {X.dtype}, y {y.shape}; beta path {beta.shape}")
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
ax[0].plot(beta)
ax[0].axvline(800, ls="--", c="k", lw=0.8)
ax[0].set_xlabel("day")
ax[0].set_ylabel("coefficient β (return per unit signal)")
ax[0].set_title("Drifting true coefficients (regime switch at day 800)")
ax[1].plot(y, lw=0.5)
ax[1].set_xlabel("day")
ax[1].set_ylabel("next-day return (arbitrary units)")
ax[1].set_title("Target")
course.save_fig(fig, "b_market")

# %% [markdown]
# ## B.1 Walk-forward evaluation
#
# > ##### Difficulty: 🔴🔴⚪⚪⚪
# > ##### Importance: 🔵🔵🔵🔵🔵
# >
# > You should spend up to ~15 minutes on this exercise.
#
# Implement `walk_forward(X, y, predict_fn, start, step, window=None)`:
#
# - for each origin `t = start, start+step, ...` while `t < len(y)`: the test block is rows `[t, min(t+step, n))`;
# - the training rows are **all rows before `t`**, or only the last `window` of them if `window` is given;
# - call `predict_fn(Xtr, ytr, Xte)` and collect predictions;
# - return `(pred, idx)`: the concatenated predictions and the row indices they belong to.
#
# The only rule is that **no row at or after `t` is ever in the training set for a prediction at `t`**. The test checks it with a `predict_fn` that inspects what it was given.


# %%
def walk_forward(
    X: np.ndarray,
    y: np.ndarray,
    predict_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
    start: int,
    step: int,
    window: int | None = None,
) -> tuple[np.ndarray, Int[np.ndarray, " n_test"]]:
    """Rolling-origin evaluation. Returns (pred (n_test,), idx (n_test,) int)."""
    # EXERCISE
    raise NotImplementedError("B.1: implement walk_forward")
    # SOLUTION
    preds, idx = [], []
    for t in range(start, len(y), step):
        lo = 0 if window is None else max(0, t - window)
        te = np.arange(t, min(t + step, len(y)))
        preds.append(predict_fn(X[lo:t], y[lo:t], X[te]))
        idx.append(te)
    return np.concatenate(preds), np.concatenate(idx)
    # END


tests.test_walk_forward(walk_forward)

# %% [markdown]
# HINT
# `for t in range(start, len(y), step)`: train on `X[lo:t]` with `lo = 0` or `max(0, t - window)`, test on `X[t:t + step]`.

# %% [markdown]
# ## B.2 How optimistic is a random split?
#
# **Predict before you run:** we compare (a) a random 70/30 split, (b) walk-forward with all past data, (c) walk-forward with only the
# last 200 days, (d) walk-forward with a time feature (the day index) appended, and (e) the random split again, with the time feature.
# Rank them by R². In particular: is (a) optimistic compared with (b)? Is (e) optimistic compared with (d)?
#
# R² is out-of-sample `1 - SSE / SS_tot` on the same rows (days 400-1199) for every method. Walk-forward refits every 50 days.


# %%
def r2(pred: Float[np.ndarray, " n"], target: Float[np.ndarray, " n"]) -> float:
    """Out-of-sample R^2 = 1 - SSE / SS_tot."""
    return 1 - np.sum((pred - target) ** 2) / np.sum((target - target.mean()) ** 2)


START, STEP = 400, 50
eval_rows = np.arange(START, len(y))
rng = np.random.default_rng(SEED)
results = {}

perm = rng.permutation(eval_rows)  # (a) random split among the evaluation rows, context drawn from ALL days
test_rows = perm[: int(0.3 * len(perm))]
train_rows = np.setdiff1d(np.arange(len(y)), test_rows)
results["(a) random 70/30 split"] = r2(tabpfn_predict(X[train_rows], y[train_rows], X[test_rows]), y[test_rows])

p, i = walk_forward(X, y, tabpfn_predict, START, STEP)
results["(b) walk-forward, all past"] = r2(p, y[i])
p, i = walk_forward(X, y, tabpfn_predict, START, STEP, window=200)
results["(c) walk-forward, last 200 days"] = r2(p, y[i])
Xt = np.hstack([X, np.arange(len(y), dtype=np.float32)[:, None] / len(y)])
p, i = walk_forward(Xt, y, tabpfn_predict, START, STEP)
results["(d) walk-forward, + time feature"] = r2(p, y[i])
results["(e) random 70/30 split, + time feature"] = r2(
    tabpfn_predict(Xt[train_rows], y[train_rows], Xt[test_rows]), y[test_rows]
)

for k, v in results.items():
    print(f"{k:40s} R² = {v:.3f}")

# %% [markdown]
# **What to notice.**
#
# - **(a) ≈ (b), and both are poor.** Without a time coordinate, the model can't tell which rows come from which regime, so it fits
#   one average relationship over all of them, and future rows in the context don't help it. To item attention a row is a row.
# - **(c) is far better.** A recency window throws away stale rows: a crude prior that "recent rows are more relevant". It trades
#   variance (fewer rows) for much less bias.
# - **(d) is better still.** With the day index as a feature, the model can weight rows by how close they are in time and fit a
#   time-varying relationship, all from the context, with no retraining. It still has to extrapolate (test days lie beyond every
#   training day), but slow drift makes "the most recent behaviour continues" a good guess.
# - **(e) is the leak.** Once rows carry a time coordinate, a random split lets the model interpolate between days on *both* sides of
#   each test day, so its R² is the most optimistic number on the list, and you can't get that number in production. The time feature that
#   makes (d) work is exactly what makes (e) misleading. So: **if your features encode time (or anything that drifts with it), only
#   walk-forward numbers mean anything.**
#
# Caveat: this market drifts smoothly and has a strong signal by design. Real returns have a much lower signal-to-noise ratio, where every
# one of these R² values would be near zero and the comparison would need many more days to be meaningful.
#
# ## Open exercises (no tests)
#
# 1. **Window size.** Sweep `window` over 50, 100, 200, 400 and plot R². Where is the bias-variance optimum, and does it move if you change the drift
#    speed in `make_market` (the `0.05`)?
# 2. **Calibration under drift.** Use Part 5's quantiles to compute 80% interval coverage under (b) and (c). Under drift, intervals built
#    from stale rows should be miscalibrated. Which way: too wide or too narrow?
# 3. **A drift prior (bigger project).** Add a "temporal drift" mechanism to your Part 2 prior: make root noise or edge weights change
#    smoothly with the row index, keep the rows **in order** (don't shuffle in `get_batch`), and always put the test rows at the end.
#    Pretrain with Part 3 (`USE_MY_PRIOR = True`) and compare with a mini model trained on the i.i.d. prior under walk-forward evaluation.
#    This is the paper's claim that *the prior is the model*, tested on the assumption that matters most for finance.
# 4. **Scale.** Run Part 3 with `FULL_RUN = True` and then longer (e.g. 20,000 steps). How close does the mini model get to the released one on iris, wine and breast cancer?
