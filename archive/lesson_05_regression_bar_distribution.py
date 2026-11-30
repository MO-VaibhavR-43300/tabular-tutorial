# %% [markdown]
# # Lesson 05 — Regression: predicting a whole distribution with 5000 buckets
#
# Same network as the classifier; only two things change:
#   * the label token encodes a real number (no class re-indexing), and
#   * the head outputs 5000 logits = a histogram over the z-normalised target
#     (see tfs/bar_distribution.py for the maths).
#
# Steps: (1) load the released REGRESSOR into our model and check it against the
# official architecture, (2) check our bar-distribution maths against the official one,
# (3) predict on real data, (4) look at a multi-modal predictive distribution.
#
# Run:  .venv/bin/python lesson_05_regression_bar_distribution.py      (figure -> figures/)

# %%
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.datasets import fetch_california_housing, load_diabetes
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split

from tfs.bar_distribution import BarDistribution
from tfs.model import Config, TabPFNFromScratch, count_params

warnings.filterwarnings("ignore")
torch.set_grad_enabled(False)
FIG = Path("figures"); FIG.mkdir(exist_ok=True)
ck = torch.load("weights/tabpfn-v2-regressor.ckpt", map_location="cpu", weights_only=False)
borders = ck["state_dict"]["criterion.borders"]
print(f"regressor checkpoint: {len(borders)-1} buckets, borders span "
      f"[{borders[0]:.1f}, {borders[-1]:.1f}] in z-normalised units; "
      f"middle bucket width {(borders[2501]-borders[2500]).item():.4f}, outer {(borders[1]-borders[0]).item():.2f}")

# %% [markdown]
# ## 1. Our model with the regressor weights == official architecture?

# %%
ours = TabPFNFromScratch(Config(n_out=5000, is_classification=False)).load_official_checkpoint(ck["state_dict"]).eval()
print(f"our regressor: {count_params(ours):,} params (5000-way head = "
      f"{768*5000+5000:,} of them)")

from tabpfn.architectures import tabpfn_v2 as om
c, _ = om.parse_config(ck["config"])
official = om.get_architecture(c)
official.load_state_dict({k: v for k, v in ck["state_dict"].items() if not k.startswith("criterion.")})
official.eval()
x = torch.randn(300, 2, 9, dtype=torch.float64); x[torch.rand_like(x) < 0.05] = float("nan")
y = torch.randn(200, 2, dtype=torch.float64)
d = (ours.double()(x, y) - official.double()(x, y)).abs().max().item()
print(f"max |ours - official| (float64) = {d:.1e}")
ours.float()

# %% [markdown]
# ## 2. Our bar-distribution maths == official FullSupportBarDistribution?

# %%
from tabpfn.architectures.shared.bar_distribution import FullSupportBarDistribution
bd, off_bd = BarDistribution(borders), FullSupportBarDistribution(borders.double())
logits = torch.randn(50, 5000, dtype=torch.float64) * 3
ys = torch.cat([torch.randn(45, dtype=torch.float64), torch.tensor([borders[0] - 1, borders[-1] + 3, borders[1] - 1e-3, 0.0, borders[-2] + 1e-3]).double()])
print(f"NLL max diff  {(-bd.log_density(logits, ys) - off_bd(logits[:, None], ys[:, None])[:, 0]).abs().max():.1e}")
print(f"mean max diff {(bd.mean(logits) - off_bd.mean(logits)).abs().max():.1e}")

# %% [markdown]
# ## 3. Real data
# TabPFNRegressor z-normalises y with the TRAIN mean/std, runs the net, then maps the
# distribution back. We do the same with a single forward pass.

# %%
def predict_dist(Xtr, ytr, Xte):
    mu, sd = ytr.mean(), ytr.std()
    xx = torch.tensor(np.concatenate([Xtr, Xte]), dtype=torch.float32)[:, None]
    yy = torch.tensor((ytr - mu) / sd, dtype=torch.float32)[:, None]
    return ours(xx, yy)[:, 0], mu, sd             # logits in z-space

from tabpfn import TabPFNRegressor
datasets = [("diabetes", *load_diabetes(return_X_y=True))]
try:
    Xc, yc = fetch_california_housing(return_X_y=True)
    datasets.append(("california(1000)", Xc[:1000], yc[:1000]))
except Exception as e:                        # needs internet the first time
    print("california housing unavailable:", type(e).__name__)

print(f"\n{'dataset':18s} {'ours 1-pass':>11s} {'official n=8':>12s} {'ridge':>7s} {'RF':>7s}   (RMSE)  | 80% interval coverage (ours)")
for name, X, Y in datasets:
    Xtr, Xte, ytr, yte = train_test_split(X, Y, test_size=0.3, random_state=0)
    lg, mu, sd = predict_dist(Xtr, ytr, Xte)
    pred = bd.mean(lg).numpy() * sd + mu
    lo, hi = bd.quantile(lg, 0.1).numpy() * sd + mu, bd.quantile(lg, 0.9).numpy() * sd + mu
    off = TabPFNRegressor(model_path="weights/tabpfn-v2-regressor.ckpt", n_estimators=8, device="cpu",
                          random_state=0).fit(Xtr, ytr).predict(Xte)
    rmse = lambda p: np.sqrt(np.mean((p - yte) ** 2))
    print(f"{name:18s} {rmse(pred):>11.3f} {rmse(off):>12.3f} {rmse(Ridge().fit(Xtr, ytr).predict(Xte)):>7.3f} "
          f"{rmse(RandomForestRegressor(300, random_state=0).fit(Xtr, ytr).predict(Xte)):>7.3f}"
          f"            | {np.mean((yte >= lo) & (yte <= hi)):.2f}")

# %% [markdown]
# ## 4. A multi-modal target: y = ±sin(2x) + noise, sign chosen at random
# A model that outputs one number (mean) would predict ~0 everywhere. TabPFN's histogram
# head can put mass on BOTH branches.

# %%
rng = np.random.default_rng(0)
xs = rng.uniform(-3, 3, 400)
ys_ = np.sign(rng.random(400) - 0.5) * np.sin(2 * xs) * 2 + rng.normal(0, 0.15, 400)
xq = np.array([-2.2, -0.8, 0.0, 0.8])
lg, mu, sd = predict_dist(xs[:, None], ys_, xq[:, None])
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
axes[0].scatter(xs, ys_, s=5, c="0.5")
for xv in xq:
    axes[0].axvline(xv, ls="--", lw=0.8)
axes[0].set_title("training data (x, y)")
for i, xv in enumerate(xq):
    gx, gd = bd.density_curve(lg[i])
    m = (gx > -4) & (gx < 4)
    axes[1].plot(gx[m] * sd + mu, gd[m] / sd, label=f"x = {xv}")
axes[1].set_xlim(-3.5, 3.5); axes[1].set_title("TabPFN predictive density p(y | x, D_train)")
axes[1].legend(); fig.tight_layout(); fig.savefig(FIG / "05_multimodal.png", dpi=120)
print("saved figures/05_multimodal.png")

# %% [markdown]
# ## Exercises
# 1. Replace the mean with the median (`bd.quantile(lg, 0.5)`). Which has lower RMSE? MAE?
# 2. Check calibration more carefully: compute coverage of the 50/80/95% intervals.
# 3. For finance: daily returns are heavy-tailed. Fit on 300 days of returns from one
#    stock with lagged features and plot the predictive density. Does it widen in
#    volatile periods? (Careful: the model assumes rows are exchangeable, not time-ordered.)
