# %% [markdown]
# # Lesson 01 — The prior: how TabPFN's training data is invented
#
# TabPFN never saw a real table during pretraining. It saw ~130M tables drawn from a
# PRIOR: a program that invents random causal worlds and samples tables from them.
# The network learns "given a training table from SOME world, predict the test labels",
# i.e. it learns to do Bayesian inference over that space of worlds (lesson 03).
#
# Our generator is `tfs/prior.py` (read it next to this lesson). It follows the paper's
# Methods section step by step; numbers the paper did not publish are marked # GUESS.
#
# Run:  .venv/bin/python lesson_01_prior_from_scratch.py      (figures -> figures/)

# %%
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

from tfs import prior as P

FIG = Path("figures"); FIG.mkdir(exist_ok=True)
rng = np.random.default_rng(7)

# %% [markdown]
# ## Step 0 — every dataset draws its own knobs

# %%
k = P.sample_knobs(rng, n_rows=400, n_features=6, task="classification")
for name, v in k.items():
    print(f"  {name:14s} {np.round(v, 3) if isinstance(v, (float, np.ndarray)) else v}")

# %% [markdown]
# ## Step 1 — a random causal graph (growing network with redirection)
# Old nodes cause new ones. Redirection makes hubs (a few nodes with many children).

# %%
def draw_dag(ax, parents, highlight=(), target=None, title=""):
    n = len(parents)
    depth = {}
    for i in range(n):
        depth[i] = 0 if not parents[i] else 1 + max(depth[p] for p in parents[i])
    by_depth = {}
    for i, dd in depth.items():
        by_depth.setdefault(dd, []).append(i)
    pos = {i: (j - len(v) / 2, -dd) for dd, v in by_depth.items() for j, i in enumerate(v)}
    for c, ps in parents.items():
        for p in ps:
            ax.annotate("", pos[c], pos[p], arrowprops=dict(arrowstyle="->", color="0.6", lw=0.8))
    for i, (x, y) in pos.items():
        col = "tab:red" if i == target else ("tab:blue" if i in highlight else "0.85")
        ax.scatter(x, y, s=120, c=col, zorder=3, edgecolors="k", linewidths=0.5)
        ax.text(x, y, str(i), ha="center", va="center", fontsize=6, zorder=4)
    ax.set_title(title, fontsize=9); ax.axis("off")

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for ax, p in zip(axes, [0.0, 0.3, 0.9]):
    par = P.sample_gnr_dag(np.random.default_rng(1), 25, redirect_p=p, extra_edge_p=0.0)
    indeg = np.bincount([q for ps in par.values() for q in ps], minlength=25)
    draw_dag(ax, par, title=f"redirect p={p}: max #children = {indeg.max()}")
fig.suptitle("GNR graphs: higher redirection -> bigger hubs"); fig.tight_layout()
fig.savefig(FIG / "01_gnr_graphs.png", dpi=120); plt.close(fig)
print("saved figures/01_gnr_graphs.png")

# %% [markdown]
# ## Steps 2-6 — sample whole datasets and look at the trace

# %%
D = P.sample_dataset(rng, n_rows=400, n_features=6, task="classification", n_classes=3)
t = D["trace"]
print(f"graph: {len(t['parents'])} nodes; target = node {t['target_cell'][0]} (dim {t['target_cell'][1]})")
print("features come from (node, dim):", t["feature_cells"])
print("first edges:", list(t["edge_kinds"].items())[:6])
fig, ax = plt.subplots(figsize=(8, 6))
draw_dag(ax, t["parents"], highlight={c[0] for c in t["feature_cells"]}, target=t["target_cell"][0],
         title="blue = nodes we read features from, red = target node")
fig.savefig(FIG / "01_dataset_graph.png", dpi=120); plt.close(fig)

# %% [markdown]
# ## What do prior datasets look like? (first two features, colour = class)

# %%
fig, axes = plt.subplots(3, 4, figsize=(14, 10))
for ax in axes.flat:
    D = P.sample_dataset(rng, n_rows=400, n_features=2, task="classification", n_classes=3)
    kinds = sorted(set(v.split("[")[0] for v in D["trace"]["edge_kinds"].values()))
    ax.scatter(D["X"][:, 0], D["X"][:, 1], c=D["y"], s=6, cmap="viridis")
    ax.set_title(f"{len(D['trace']['parents'])} nodes; {'/'.join(kinds)}"
                 + ("; non-iid" if D["trace"]["knobs"]["non_iid"] else ""), fontsize=8)
    ax.set_xticks([]); ax.set_yticks([])
fig.suptitle("12 random worlds from the prior"); fig.tight_layout()
fig.savefig(FIG / "01_prior_samples.png", dpi=120); plt.close(fig)
print("saved figures/01_prior_samples.png")

# %% [markdown]
# ## Non-i.i.d. rows (prototype mixing)
# With a small temperature, every row is close to one of a few prototype rows ->
# clustered data. This is how the prior teaches the model that rows can be related.

# %%
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
for ax, temp in zip(axes, [0.05, 0.5, 5.0]):
    r = np.random.default_rng(3)
    eps = r.normal(0, 1, (500, 2))
    protos = eps[r.choice(500, 6, replace=False)]
    w = r.dirichlet(np.full(6, temp), size=500)
    ax.scatter(*(w @ protos).T, s=5); ax.scatter(*protos.T, c="r", marker="x")
    ax.set_title(f"Dirichlet temperature {temp}")
fig.tight_layout(); fig.savefig(FIG / "01_non_iid.png", dpi=120); plt.close(fig)

# %% [markdown]
# ## Is the prior diverse? Fit two classic models on 150 prior datasets
# If every dataset were linear, logistic regression would always win; if all were
# step-like, random forests would. A good prior covers both (and harder cases).

# %%
lr_acc, rf_acc = [], []
for _ in range(150):
    D = P.sample_dataset(rng, n_rows=300, n_features=int(rng.integers(2, 10)), task="classification", max_classes=4)
    X = np.nan_to_num(D["X"])
    lr_acc.append(cross_val_score(LogisticRegression(max_iter=500), X, D["y"], cv=3).mean())
    rf_acc.append(cross_val_score(RandomForestClassifier(50, random_state=0), X, D["y"], cv=3).mean())
lr_acc, rf_acc = np.array(lr_acc), np.array(rf_acc)
print(f"logistic regression wins on {np.mean(lr_acc > rf_acc + 0.02):.0%} of datasets, "
      f"random forest on {np.mean(rf_acc > lr_acc + 0.02):.0%}, ties {np.mean(abs(lr_acc - rf_acc) <= 0.02):.0%}")
fig, ax = plt.subplots(figsize=(5, 5))
ax.scatter(lr_acc, rf_acc, s=10); ax.plot([0, 1], [0, 1], "k--", lw=0.8)
ax.set_xlabel("logistic regression CV accuracy"); ax.set_ylabel("random forest CV accuracy")
ax.set_title("Each dot = one synthetic dataset"); fig.tight_layout()
fig.savefig(FIG / "01_prior_diversity.png", dpi=120); plt.close(fig)
print("saved figures/01_prior_diversity.png")

# %% [markdown]
# ## Exercises
# 1. Set `edge_kind_p` to [1, 0, 0] (only NN edges) inside `sample_knobs` and re-run the
#    diversity plot. What happens to the random-forest wins?
# 2. Make `missing_rate` always 0.3. Which classic model suffers more?
# 3. The Nature prior caps classes at 10. Where in this code would you change that,
#    and what else in the MODEL (tfs/model.py) would have to change?
