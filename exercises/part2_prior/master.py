# %% [markdown]
# # Part 2 - The prior: how TabPFN's training data is invented
#
# > Part 2 of 5. Time: about 2 hours. Needs NumPy; no deep-learning code in this part.
#
# TabPFN never saw a real table while it was being pretrained. It saw on the order of 130 million tables drawn from a **prior**:
# a program that invents a random causal world and samples a table from it. The released model comes with weights and inference code,
# but **not** with this program. The paper (Methods, "Details on the causal generative process") describes every step and gives few
# numbers, so what you build here is a faithful *reconstruction*, with the numbers that are our own choices marked `# GUESS` in the reference code.
#
# ## Table of contents
#
# - 2.1 `sample_gnr_dag` - a random causal graph
# - 2.2 `make_tree_edge` - a step-like edge function (a worked example, `make_nn_edge`, comes first)
# - 2.3 `make_discretise_edge` - an edge that creates categories
# - 2.4 `mix_prototypes` - rows that are not independent
# - 2.5 `propagate` and `read_off` - push noise through the graph, read a table off it
# - 2.6 `classification_target` and `is_degenerate` - from a number to classes, and when to throw a dataset away
# - 2.7 Explore: how diverse is the prior? Change a knob and predict the effect
#
# ## Learning objectives
#
# - explain a **structural causal model (SCM)**: a DAG where every node is a function of its parents plus independent noise, sampled in topological order;
# - explain *why* a PFN needs a prior at all, and why **diversity** (many kinds of dependence, noise, missingness, class structure) matters more than any single realism detail;
# - implement the stages of the generator and test random code with **property tests** (statistics over many seeds) when exact outputs do not exist;
# - end with a function that has the same interface as the reference `tfs.prior.sample_dataset` / `get_batch`, so Part 3 can pretrain on *your* prior.
#
# ## Background: SCMs and DAGs in five lines
#
# - A **DAG** (directed acyclic graph) has nodes and arrows with no cycles. Here an arrow `p -> c` means "`p` is a cause (parent) of `c`".
# - An **SCM** attaches to each node `c` a rule `value_c = f_c(values of its parents) + noise_c`. Nodes without parents (**roots**) are pure noise.
# - To **sample** from it you visit the nodes in *topological order* (parents before children) and apply the rules. One pass gives one row; we do it for all rows at once with arrays.
# - A table is read off by choosing some nodes as **features** and one as the **target**. Which node is the target decides everything: a feature may be a cause, an effect or a
#   spurious correlate of it. That variety is exactly what a model meant to work on arbitrary tables should have seen.
# - Why this prior: the PFN loss (Part 3) makes the network approximate the Bayesian posterior predictive *under the prior it was trained on*. The prior is the model's assumptions, written as a program.
#
# ## How the exercises work
#
# Work in this order: **run the test cell, read the error, think, and only then open the hints** (the last hint of an exercise is nearly the answer). Each stub keeps the **exact signature of `tfs/prior.py`** (the answer key). Randomness is the new difficulty: your function will not reproduce
# the reference sample-for-sample (you may call the rng in a different order), so the tests check **properties**, sometimes over many seeds, with wide margins. The reference lives in
# `tfs/prior.py`; in Part 3 you can set `USE_MY_PRIOR = True` to pretrain on the prior you build here.
#
# Conventions: `rng` is always a `numpy.random.Generator`; `n` rows, `d` = width of each node's vector (2 to 6 numbers per node, so one node can supply several columns).

# %%
import warnings
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
from jaxtyping import Float, Int
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from torch import Tensor

import tests
from tfs import course
from tfs.prior import (  # post-processing + knobs are GIVEN
    Cell,
    Edge,
    Parents,
    kumaraswamy_warp,
    quantise,
    sample_knobs,
    standardise,
)

warnings.filterwarnings("ignore")  # sklearn complains about rare classes in tiny CV folds
SEED = 0
course.set_seed(SEED)

# %% [markdown]
# ## Step 0 (given): every dataset draws its own knobs
#
# Each synthetic dataset first samples its own hyperparameters: how many nodes, how much noise, how many tree edges, whether rows are i.i.d., how much is missing.
# So the prior is a **mixture over many kinds of data**, which is the "Bayesian ensemble over hyperparameters". Values marked `GUESS` in `tfs/prior.py` are ours, not the paper's.

# %%
knobs = sample_knobs(np.random.default_rng(SEED), n_rows=400, n_features=6, task="classification")
for name, v in knobs.items():
    print(f"  {name:14s} {np.round(v, 3) if isinstance(v, (float, np.ndarray)) else v}")

# %% [markdown]
# ## 2.1 `sample_gnr_dag`: a random causal graph
#
# > ##### Difficulty: 🔴🔴⚪⚪⚪
# > ##### Importance: 🔵🔵🔵⚪⚪
# >
# > You should spend up to ~15 minutes on this exercise.
#
# The paper grows the graph as a **growing network with redirection** (Krapivsky and Redner, 2001), which gives scale-free graphs: a few **hub** nodes with many children, as in real causal systems.
#
# Node `i` arrives (nodes are numbered `0..n-1` in arrival order; node 0 is the root) and:
#
# 1. picks a uniformly random **older** node `t` among `0..i-1`;
# 2. with probability `redirect_p` it **redirects**: if `t` has a parent, it attaches to `t`'s first parent instead (`parents[t][0]`);
# 3. additionally, every *other* older node `j != t` becomes a parent with probability `extra_edge_p` (our addition: pure GNR gives a tree, one parent per node, and the paper does not say how nodes get several parents).
#
# Return `parents`: a dict `{node: sorted list of parent nodes}` with `parents[0] == []`.
#
# *Why redirection makes hubs:* choosing the parent of a random node is "preferential attachment in disguise", since a node with many children is the parent of many of the nodes you might pick.
# With `redirect_p = 1` *every* new node attaches to node 0 (a star); with 0 you get a random recursive tree with mild degrees.
#
# *Failure modes:* edges that point from new to old create cycles; `rng.integers(0, i)` excludes `i`; forgetting to guard `parents[t]` when `t` is the root (it has no parent).


# %%
def sample_gnr_dag(rng: np.random.Generator, n: int, redirect_p: float, extra_edge_p: float) -> Parents:
    """Growing network with redirection. Edges go old -> new, so node order is a topological order."""
    # EXERCISE
    # TODO: parents = {0: []}; for each new node i: pick t, maybe redirect to parents[t][0], add extra parents
    raise NotImplementedError("2.1: implement sample_gnr_dag")
    # SOLUTION
    parents = {0: []}
    for i in range(1, n):
        t = int(rng.integers(0, i))
        if parents[t] and rng.random() < redirect_p:
            t = parents[t][0]
        node_parents = {t} | {j for j in range(i) if j != t and rng.random() < extra_edge_p}
        parents[i] = sorted(node_parents)
    return parents
    # END


tests.test_sample_gnr_dag(sample_gnr_dag)

# %% [markdown]
# HINT
# Use a set for each node's parents: start with `{t}` and add the extra ones with a comprehension `{j for j in range(i) if j != t and rng.random() < extra_edge_p}`. Convert to a sorted list at the end.

# %% [markdown]
# Let us look at what redirection does (given plotting code; `max #children` is the size of the biggest hub).


# %%
def draw_dag(
    ax: plt.Axes, parents: Parents, highlight: tuple[int, ...] = (), target: int | None = None, title: str = ""
) -> None:
    """Draw a DAG with parents above children; highlight some nodes and mark the target."""
    n = len(parents)
    depth = {}
    for i in range(n):
        depth[i] = 0 if not parents[i] else 1 + max(depth[p] for p in parents[i])
    by_depth = {}
    for i, dd in depth.items():
        by_depth.setdefault(dd, []).append(i)
    pos = {i: (j - len(v) / 2, -dd) for dd, v in by_depth.items() for j, i in enumerate(v)}
    for c, node_parents in parents.items():
        for p in node_parents:
            ax.annotate("", pos[c], pos[p], arrowprops=dict(arrowstyle="->", color="0.6", lw=0.8))
    for i, (x, y) in pos.items():
        col = "tab:red" if i == target else ("tab:blue" if i in highlight else "0.85")
        ax.scatter(x, y, s=120, c=col, zorder=3, edgecolors="k", linewidths=0.5)
        ax.text(x, y, str(i), ha="center", va="center", fontsize=6, zorder=4)
    ax.set_title(title, fontsize=9)
    ax.axis("off")


fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
for ax, p in zip(axes, [0.0, 0.3, 0.9], strict=True):
    graph = sample_gnr_dag(np.random.default_rng(1), 25, redirect_p=p, extra_edge_p=0.0)
    n_children = np.bincount([q for node_parents in graph.values() for q in node_parents], minlength=25)
    draw_dag(ax, graph, title=f"redirect_p = {p}: biggest hub has {n_children.max()} children")
fig.suptitle("Growing network with redirection: arrows point from cause to effect (25 nodes)")
course.save_fig(fig, "2_1_gnr_graphs")

# %% [markdown]
# ## 2.2 `make_tree_edge`: a step-like edge function
#
# > ##### Difficulty: 🔴🔴⚪⚪⚪
# > ##### Importance: 🔵🔵⚪⚪⚪
# >
# > You should spend up to ~20 minutes on this exercise.
#
# Every arrow `p -> c` gets a random function from a **mix of three kinds** ("computational modules" in the paper). Smooth functions alone would teach the model that the world is smooth; real tables
# are full of thresholds and categories. The three kinds:
#
# - **NN edge** - a random linear map plus a random elementwise nonlinearity (worked example below, given);
# - **tree edge** - a random axis-aligned decision tree: sharp, step-like dependence (you write it);
# - **discretise edge** - snap to the nearest of K prototypes (you write it in 2.3).
#
# An edge function maps the parent's values `x` of shape `(n, d)` to an array `(n, d)`. The `make_*` functions *draw the random function* and return `(name, f)`.
#
# **Worked example: the NN edge** (read it, it is the template for the other two). `W ~ N(0, 2/(d+d))` is Xavier-style so outputs keep a sane scale; `b` shifts; the activation is drawn from `ACTIVATIONS`, which includes
# some non-smooth ones (`step`, `abs`, `mod`, `rank`).

# %%
ACTIVATIONS = {
    "identity": lambda x: x,
    "tanh": np.tanh,
    "sigmoid": lambda x: 1 / (1 + np.exp(-x)),
    "abs": np.abs,
    "sin": np.sin,
    "square": lambda x: np.clip(x, -5, 5) ** 2,
    "softplus": lambda x: np.logaddexp(0, x),
    "relu": lambda x: np.maximum(x, 0),
    "step": lambda x: (x > 0).astype(float),
    "mod": lambda x: np.mod(x, 1.0),
    "rank": lambda x: (np.argsort(np.argsort(x, 0), 0) + 0.5) / len(x),
}


def make_nn_edge(rng: np.random.Generator, d: int) -> Edge:
    """Random linear map (Xavier init) followed by a random elementwise nonlinearity."""
    W = rng.normal(0, np.sqrt(2.0 / (d + d)), (d, d))
    b = rng.normal(0, 0.5, d)
    name = str(rng.choice(list(ACTIVATIONS)))
    return f"nn[{name}]", lambda x: ACTIVATIONS[name](x @ W + b)


# %% [markdown]
# **Your turn: the tree edge.** Draw a random tree of depth `depth ~ U{1,...,4}` (`rng.integers(1, 5)`). At each of the `depth` levels, the tree tests *one* input coordinate `feats[l]` (`rng.integers(0, d, depth)`)
# against a threshold set at the quantile `q[l]` of that coordinate (`q ~ U(0.1, 0.9)`, so thresholds follow the data and never split off nothing). Each of the `2**depth` leaves holds a random output vector
# `N(0,1)` of length `d` (`leaves` has shape `(2**depth, d)`). A row's leaf index is the binary number formed by its `depth` test outcomes.
#
# Return `(f"tree[depth={depth}]", f)`; the name format matters, the test reads the depth from it. (As in the reference, one level of the tree = one test; the tests at all levels are evaluated for every row, not nested.)
#
# *What this buys:* sharp jumps and **piecewise-constant** outputs. The test checks that the function has at most `2**depth` distinct output rows.
# *Failure mode:* thresholds from fixed numbers instead of quantiles break when `x` has an unusual scale; using `>` vs `>=` is irrelevant for continuous data but be consistent.


# %%
def make_tree_edge(rng: np.random.Generator, d: int) -> Edge:
    """Random axis-aligned decision tree: sharp, step-like dependence."""
    # EXERCISE
    # TODO: depth, feats, q, leaves as described; f(x): thresholds from quantiles of x's columns, leaf index from the test outcomes
    raise NotImplementedError("2.2: implement make_tree_edge")
    # SOLUTION
    depth = int(rng.integers(1, 5))
    feats = rng.integers(0, d, depth)
    q = rng.uniform(0.1, 0.9, depth)
    leaves = rng.normal(0, 1, (2**depth, d))

    def f(x: Float[np.ndarray, "n d"]) -> Float[np.ndarray, "n d"]:
        thr = np.array([np.quantile(x[:, j], qq) for j, qq in zip(feats, q, strict=True)])
        leaf = ((x[:, feats] > thr) * (2 ** np.arange(depth))).sum(1)
        return leaves[leaf]

    return f"tree[depth={depth}]", f
    # END


tests.test_make_tree_edge(make_tree_edge)

# %% [markdown]
# HINT
# Inside `f`: `thr[l] = np.quantile(x[:, feats[l]], q[l])`. The outcomes `x[:, feats] > thr` have shape `(n, depth)`; weight them by `2 ** np.arange(depth)` and sum over axis 1 to get an integer leaf id in `[0, 2**depth)`, then `leaves[leaf]` has shape `(n, d)`.

# %% [markdown]
# ## 2.3 `make_discretise_edge`: an edge that creates categories
#
# > ##### Difficulty: 🔴🔴⚪⚪⚪
# > ##### Importance: 🔵🔵⚪⚪⚪
# >
# > You should spend up to ~15 minutes on this exercise.
#
# Real data contain categories hidden in numbers (a market regime, a product type). The discretisation edge builds them *inside* the graph: draw `K` random **prototype points**
# `protos ~ N(0, I)` of shape `(K, d)` and a random **embedding** for each, `embeds ~ N(0, I)` of shape `(K, d)`; map every input row to the embedding of its **nearest** prototype (squared Euclidean distance).
# The paper draws `K` as a rounded Gamma plus 2; use `K = int(np.round(rng.gamma(2.0, 2.0))) + 2` (the Gamma parameters are our `# GUESS`).
#
# Return `(f"discretise[K={K}]", f)`. Two properties to respect (both tested): at most `K` distinct outputs, and the map acts on **each row independently** (unlike the tree edge, whose
# thresholds depend on the whole batch's quantiles): `f(x[:50])` must equal `f(x)[:50]`.
#
# *Failure mode:* `argmin` over the wrong axis, or comparing in the wrong broadcast shape: `x[:, None]` is `(n, 1, d)`, `protos[None]` is `(1, K, d)`.


# %%
def make_discretise_edge(rng: np.random.Generator, d: int) -> Edge:
    """Snap each point to the nearest of K random prototypes and emit that prototype's embedding."""
    # EXERCISE
    # TODO: K, protos, embeds as described; f(x) = embeds[index of the nearest prototype of each row]
    raise NotImplementedError("2.3: implement make_discretise_edge")
    # SOLUTION
    K = int(np.round(rng.gamma(2.0, 2.0))) + 2  # paper: rounded Gamma + 2; GUESS params
    protos, embeds = rng.normal(0, 1, (K, d)), rng.normal(0, 1, (K, d))

    def f(x: Float[np.ndarray, "n d"]) -> Float[np.ndarray, "n d"]:
        return embeds[((x[:, None] - protos[None]) ** 2).sum(-1).argmin(1)]

    return f"discretise[K={K}]", f
    # END


tests.test_make_discretise_edge(make_discretise_edge)

# %% [markdown]
# HINT
# Squared distances: `((x[:, None] - protos[None]) ** 2).sum(-1)` is `(n, K)`. `.argmin(1)` gives each row's nearest prototype; index `embeds` with it.

# %%
EDGE_MAKERS = [make_nn_edge, make_tree_edge, make_discretise_edge]

# %% [markdown]
# ## 2.4 `mix_prototypes`: rows that are not independent
#
# > ##### Difficulty: 🔴🔴⚪⚪⚪
# > ##### Importance: 🔵🔵🔵⚪⚪
# >
# > You should spend up to ~15 minutes on this exercise.
#
# Standard tabular ML assumes rows are i.i.d. Real tables often are not (clusters of similar customers, repeated measurements). The paper's prior sometimes makes the **root noise non-i.i.d.**: rows become **convex mixtures of a few prototype rows**.
#
# Given the base noise `eps (n, d)` and `protos (M, d)` (a few rows of `eps`), build for each row `i` a weight vector `w_i ~ Dirichlet(temp, ..., temp)` over the `M` prototypes
# and output `w_i @ protos + 0.1 * N(0, 1)`. The **temperature** `temp` controls the clustering:
#
# - small `temp` (e.g. 0.05): the Dirichlet puts almost all mass on one prototype, so each row is nearly one prototype: **tight clusters**;
# - large `temp` (e.g. 100): weights are nearly uniform, so every row is near the *mean* of the prototypes: **one blob**.
#
# *Why this matters for the model:* it must learn that rows can carry information about each other (a test row close to a cluster inherits its label), which is what in-context learning is for.
# *Failure mode:* `rng.dirichlet(np.full(M, temp), size=n)` returns `(n, M)`; forgetting `size=n` gives you one weight vector for all rows.


# %%
def mix_prototypes(
    rng: np.random.Generator, eps: Float[np.ndarray, "n d"], protos: Float[np.ndarray, "M d"], temp: float
) -> Float[np.ndarray, "n d"]:
    """Non-i.i.d. rows: Dirichlet(temp) mixtures of the prototype rows plus a little noise. Returns (n, d)."""
    # EXERCISE
    # TODO: weights ~ Dirichlet(temp * ones(M)) for every row; return weights @ protos + 0.1 * standard normal noise of eps's shape
    raise NotImplementedError("2.4: implement mix_prototypes")
    # SOLUTION
    weights = rng.dirichlet(np.full(len(protos), temp), size=len(eps))
    return weights @ protos + 0.1 * rng.normal(0, 1, eps.shape)
    # END


tests.test_mix_prototypes(mix_prototypes)

# %% [markdown]
# HINT
# `weights = rng.dirichlet(np.full(len(protos), temp), size=len(eps))` has shape `(n, M)`; `weights @ protos` is `(n, d)`.


# %%
def sample_root_noise(rng: np.random.Generator, n: int, d: int, non_iid: bool) -> Float[np.ndarray, "n d"]:
    """GIVEN. Base noise (Gaussian or uniform, unit variance); sometimes made non-i.i.d. by `mix_prototypes`."""
    if rng.random() < 0.5:
        eps = rng.normal(0, 1, (n, d))
    else:
        eps = rng.uniform(-np.sqrt(3), np.sqrt(3), (n, d))
    if non_iid:
        M = int(rng.integers(2, 12))
        protos = eps[rng.choice(n, M, replace=False)]
        temp = np.exp(rng.uniform(np.log(0.05), np.log(5)))  # log-uniform temperature
        eps = mix_prototypes(rng, eps, protos, temp)
    return eps


fig, axes = plt.subplots(1, 3, figsize=(12, 4))
for ax, temp in zip(axes, [0.05, 0.5, 5.0], strict=True):
    rng = np.random.default_rng(3)
    eps = rng.normal(0, 1, (500, 2))
    protos = eps[rng.choice(500, 6, replace=False)]
    mixed = mix_prototypes(rng, eps, protos, temp)
    ax.scatter(*mixed.T, s=5)
    ax.scatter(*protos.T, c="r", marker="x")
    ax.set_title(f"Dirichlet temperature {temp}")
    ax.set_xlabel("noise dim 0")
    ax.set_ylabel("noise dim 1")
fig.suptitle("Non-i.i.d. root noise: 500 rows mixed from 6 prototypes (red x)")
course.save_fig(fig, "2_4_non_iid")

# %% [markdown]
# ## 2.5 `propagate` and `read_off`: push noise through the graph, read a table off it
#
# > ##### Difficulty: 🔴🔴🔴⚪⚪
# > ##### Importance: 🔵🔵🔵🔵🔵
# >
# > You should spend up to ~30 minutes on this exercise.
#
# This is the SCM itself. Two functions.
#
# **`propagate(rng, parents, edges, n, d, edge_noise, non_iid)`** returns `values = {node: array (n, d)}`. Visit nodes `0..n_nodes-1` in order (which is topological, by 2.1):
#
# - a **root** (no parents): `values[node] = sample_root_noise(rng, n, d, non_iid)`;
# - otherwise: `v = sum over parents p of f_(p,node)(values[p])`, where `edges[(p, node)] = (name, f)`; then **add noise** `N(0, edge_noise^2)` of the same shape;
# - then **standardise**: `values[node] = standardise(np.nan_to_num(v, posinf=0, neginf=0))` (zero mean, unit variance per column). Edge functions can blow up (squares, tree leaves, mods), and without this rescaling scales would compound
#   along long paths. Wrap the loop in `np.errstate(all="ignore")` so overflow in one edge does not spam warnings.
#
# **`read_off(rng, values, nf)`** turns the graph into a table. Every `(node, dim)` pair is a candidate column (`n_nodes * d` of them). Pick the **target cell** uniformly at random, then pick `nf` **feature cells** uniformly from
# the *other* cells (with replacement only if there are fewer than `nf` others). Return `X (n, nf)`, `z (n,)` (the target column), the target cell, and the list of feature cells.
#
# *Why standardise every node, and why can the target be anything:* features that are the target's causes, effects, siblings or unrelated nodes all occur, in different proportions, in different datasets. That is the point.
# *Failure modes:* using a parent's values before they are computed (iterate in order); `sum(...)` over an empty generator for a root; letting the target also appear among the features (a leak that makes the task trivial: the test checks it).


# %%
def propagate(
    rng: np.random.Generator,
    parents: Parents,
    edges: dict[tuple[int, int], Edge],
    n: int,
    d: int,
    edge_noise: float,
    non_iid: bool,
) -> dict[int, Float[np.ndarray, "n d"]]:
    """Steps 3+4: noise at the roots, then every other node = sum of its parents' edge functions + noise.
    Every node standardised. Returns {node: (n, d) array}."""
    # EXERCISE
    # TODO: for node in topological order: root -> sample_root_noise; else sum of edge functions of the parents + N(0, edge_noise) noise
    # TODO: store standardise(np.nan_to_num(v, posinf=0, neginf=0)); use np.errstate(all="ignore")
    raise NotImplementedError("2.5: implement propagate")
    # SOLUTION
    values = {}
    with np.errstate(all="ignore"):
        for node in range(len(parents)):
            if not parents[node]:
                v = sample_root_noise(rng, n, d, non_iid)
            else:
                v = sum(edges[(p, node)][1](values[p]) for p in parents[node])
                v = v + rng.normal(0, edge_noise, v.shape)
            values[node] = standardise(np.nan_to_num(v, posinf=0, neginf=0))
    return values
    # END


tests.test_propagate(propagate)

# %% [markdown]
# HINT
# `sum(generator)` works on arrays. The edge function of arrow `p -> node` is `edges[(p, node)][1]` (the `[0]` entry is its name). The number of nodes is `len(parents)`.


# %%
def read_off(
    rng: np.random.Generator, values: dict[int, Float[np.ndarray, "n d"]], nf: int
) -> tuple[Float[np.ndarray, "n nf"], Float[np.ndarray, " n"], Cell, list[Cell]]:
    """Step 5: pick a target cell and nf feature cells. Returns X (n, nf), z (n,), target cell, feature cells."""
    d = values[0].shape[1]
    # EXERCISE
    # TODO: cells = all (node, dim) pairs; target_cell = a random one; others = the rest; pick nf of others
    # TODO: X = columns of the picked cells, z = the target cell's column
    raise NotImplementedError("2.5: implement read_off")
    # SOLUTION
    cells = [(node, j) for node in values for j in range(d)]
    target_cell = cells[rng.integers(len(cells))]
    others = [c for c in cells if c != target_cell]
    pick = rng.choice(len(others), nf, replace=len(others) < nf)
    feature_cells = [others[i] for i in pick]
    X = np.stack([values[node][:, j] for node, j in feature_cells], 1)
    z = values[target_cell[0]][:, target_cell[1]]
    return X, z, target_cell, feature_cells
    # END


tests.test_read_off(read_off)

# %% [markdown]
# HINT
# `rng.choice(len(others), nf, replace=len(others) < nf)` draws indices into `others`; `np.stack([values[node][:, j] for node, j in feature_cells], 1)` is `(n, nf)`.

# %% [markdown]
# ## 2.6 `classification_target` and `is_degenerate`
#
# > ##### Difficulty: 🔴🔴⚪⚪⚪
# > ##### Importance: 🔵🔵🔵⚪⚪
# >
# > You should spend up to ~15 minutes on this exercise.
#
# For a classification task the real-valued target column `z` becomes class labels. TabPFN v1's recipe, which we follow:
#
# 1. draw `K - 1` **cut points**: sort `K-1` uniform quantile levels in `[0.05, 0.95]` and take those quantiles of `z` (so class sizes vary, from balanced to very imbalanced);
# 2. `np.digitize(z, cuts)` gives ordered class ids `0..K-1`;
# 3. **randomly permute the ids** (`rng.permutation(K)[ids]`) so that class 0 is not always "the smallest `z`". Without this the network could learn "class 0 means low values" as a shortcut, which is false for real labels;
# 4. relabel to dense ids `0..K'-1` with `np.unique(..., return_inverse=True)` (a class may be empty after the cuts, so `K' <= K`).
#
# Then **rejection**: `is_degenerate(y, task, n_classes)` is true if a classification dataset has fewer than 2 classes, **any class with fewer than 2 rows** (it could not even appear in both train and test),
# or (when `n_classes` is requested) not exactly that many classes; for regression, if `std(y) < 1e-6` (a constant target).
# Why throw such data away? A dataset where the label is unlearnable by construction teaches the network nothing and wastes a training step; but note this is also a *prior choice*: you are saying "the world contains no constant targets".


# %%
def classification_target(rng: np.random.Generator, z: Float[np.ndarray, " n"], K: int) -> Int[np.ndarray, " n"]:
    """Quantile cuts -> ordered ids -> permuted ids -> dense ids 0..K'-1."""
    # EXERCISE
    # TODO: cuts at sorted random quantile levels in [0.05, 0.95]; digitize; permute ids; make them dense
    raise NotImplementedError("2.6: implement classification_target")
    # SOLUTION
    cuts = np.quantile(z, np.sort(rng.uniform(0.05, 0.95, K - 1)))
    y = np.digitize(z, cuts)
    y = rng.permutation(K)[y]
    _, y = np.unique(y, return_inverse=True)
    return y
    # END


def is_degenerate(y: np.ndarray, task: str, n_classes: int | None = None) -> bool:
    """Rejection rule: True if this dataset should be thrown away."""
    # EXERCISE
    # TODO: classification: < 2 classes, any class with < 2 rows, or a wrong class count; regression: constant target
    raise NotImplementedError("2.6: implement is_degenerate")
    # SOLUTION
    if task == "classification":
        counts = np.bincount(y)
        return bool(len(counts) < 2 or counts.min() < 2 or (n_classes and len(counts) != n_classes))
    return bool(np.std(y) < 1e-6)
    # END


tests.test_classification_target(classification_target)
tests.test_is_degenerate(is_degenerate)

# %% [markdown]
# HINT
# `np.quantile(z, levels)` with `levels = np.sort(rng.uniform(0.05, 0.95, K - 1))` gives the cuts. `rng.permutation(K)[y]` applies the random relabelling `c -> perm[c]` to every row at once.

# %% [markdown]
# ## Putting it together (given)
#
# The glue below is the reference `sample_dataset` / `get_batch` **calling your functions**: knobs, graph, edges, propagation, read-off, target, post-processing (warp / quantise / missing values, all given), rejection.
# Its interface is identical to `tfs.prior`, so Part 3 can import it for `USE_MY_PRIOR`. One extra optional argument, `overrides`, lets you replace knobs, which 2.7 uses.


# %%
def build_edges(
    rng: np.random.Generator, parents: Parents, d: int, edge_kind_p: Float[np.ndarray, " 3"]
) -> dict[tuple[int, int], Edge]:
    """One random function per edge (p -> c), drawn from the mix of edge kinds."""
    edges = {}
    for c, node_parents in parents.items():
        for p in node_parents:
            maker = EDGE_MAKERS[rng.choice(3, p=edge_kind_p)]
            edges[(p, c)] = maker(rng, d)
    return edges


def sample_dataset(
    rng: np.random.Generator,
    n_rows: int = 512,
    n_features: int | None = None,
    task: str | None = None,
    max_classes: int = 10,
    n_classes: int | None = None,
    max_tries: int = 50,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Draw ONE synthetic dataset. Returns dict(X, y, task, trace)."""
    for _ in range(max_tries):
        nf = n_features or int(np.clip(rng.beta(0.95, 8.0) * 160, 1, 160))  # paper's Beta(0.95, 8)
        knobs = sample_knobs(rng, n_rows, nf, task)
        knobs.update(overrides or {})
        n, d = knobs["n_rows"], knobs["d"]
        parents = sample_gnr_dag(rng, knobs["n_nodes"], knobs["redirect_p"], knobs["extra_edge_p"])  # 1. graph
        edges = build_edges(rng, parents, d, knobs["edge_kind_p"])  # 2. edges
        values = propagate(rng, parents, edges, n, d, knobs["edge_noise"], knobs["non_iid"])  # 3+4. noise -> graph
        X, z, target_cell, feature_cells = read_off(rng, values, nf)  # 5. table
        if knobs["task"] == "regression":
            y = z.astype(float)
        else:
            y = classification_target(rng, z, n_classes or int(rng.integers(2, max_classes + 1)))
        for j in range(nf):  # 6. post-process
            u = rng.random()
            if u < knobs["warp_p"]:
                X[:, j] = kumaraswamy_warp(rng, X[:, j])
            elif u < knobs["warp_p"] + knobs["quantise_p"]:
                X[:, j] = quantise(rng, X[:, j])
        if knobs["missing_rate"] > 0:  # MCAR missing values
            X[rng.random(X.shape) < knobs["missing_rate"]] = np.nan
        if is_degenerate(y, knobs["task"], n_classes):
            continue
        trace = dict(
            knobs=knobs,
            parents=parents,
            edge_kinds={e: name for e, (name, _) in edges.items()},
            target_cell=target_cell,
            feature_cells=feature_cells,
        )
        return dict(X=X.astype(np.float32), y=y, task=knobs["task"], trace=trace)
    raise RuntimeError("could not sample a valid dataset")


def get_batch(
    rng: np.random.Generator,
    batch_size: int = 16,
    n_rows: int = 256,
    n_features: int | None = None,
    max_features: int = 10,
    task: str = "classification",
    max_classes: int = 10,
) -> tuple[Float[Tensor, "R B C"], Float[Tensor, "R B"], int]:
    """x (R, B, C), y (R, B), n_train: a batch of same-shape datasets for PFN training (rows shuffled)."""
    C = n_features or int(rng.integers(1, max_features + 1))
    n_train = int(rng.integers(max(8, n_rows // 10), n_rows - 8))
    xs, ys = [], []
    for _ in range(batch_size):
        dataset = sample_dataset(rng, n_rows=n_rows, n_features=C, task=task, max_classes=max_classes)
        perm = rng.permutation(n_rows)
        xs.append(dataset["X"][perm])
        ys.append(dataset["y"][perm])
    return torch.tensor(np.stack(xs, 1)), torch.tensor(np.stack(ys, 1), dtype=torch.float32), n_train


tests.test_sample_dataset(sample_dataset, get_batch)

# %% [markdown]
# Look at 12 worlds from *your* prior (first two features; colour = class).

# %%
rng = np.random.default_rng(7)
fig, axes = plt.subplots(3, 4, figsize=(13, 9))
for ax in axes.flat:
    dataset = sample_dataset(rng, n_rows=400, n_features=2, task="classification", n_classes=3)
    kinds = sorted({v.split("[")[0] for v in dataset["trace"]["edge_kinds"].values()})
    ax.scatter(dataset["X"][:, 0], dataset["X"][:, 1], c=dataset["y"], s=6, cmap="viridis")
    ax.set_title(
        f"{len(dataset['trace']['parents'])} nodes; {'/'.join(kinds)}"
        + ("; non-iid" if dataset["trace"]["knobs"]["non_iid"] else ""),
        fontsize=8,
    )
    ax.set_xlabel("feature 0", fontsize=7)
    ax.set_ylabel("feature 1", fontsize=7)
    ax.set_xticks([])
    ax.set_yticks([])
fig.suptitle("12 random worlds from the prior (colour = class)")
course.save_fig(fig, "2_5_prior_samples")

# %% [markdown]
# ## 2.7 Explore: how diverse is the prior, and what does a knob do?
#
# > ##### Difficulty: no code to write
# > ##### Importance: 🔵🔵🔵🔵⚪
# >
# > You should spend up to ~20 minutes here.
#
# **Diversity check.** Fit logistic regression (a linear model) and a random forest (a model good at steps and interactions) on synthetic datasets with 3-fold cross-validation. If every dataset were
# linear, logistic regression would always win; if all were step-like, forests would. A good prior should contain both kinds *and* tasks where neither works.
#
# **Predict before you run:** on 80 datasets (300 rows, 2-9 features, up to 4 classes), what fraction will logistic regression win (by more than 0.02 accuracy), what fraction the forest, and what fraction are ties?


# %%
def diversity(
    overrides: dict[str, Any] | None = None, n_datasets: int = 80, seed: int = 11
) -> tuple[Float[np.ndarray, " n_datasets"], Float[np.ndarray, " n_datasets"]]:
    """3-fold CV accuracy of logistic regression and of a random forest on n_datasets fresh prior samples."""
    rng = np.random.default_rng(seed)
    lr_acc, rf_acc = [], []
    for _ in range(n_datasets):
        dataset = sample_dataset(
            rng,
            n_rows=300,
            n_features=int(rng.integers(2, 10)),
            task="classification",
            max_classes=4,
            overrides=overrides,
        )
        X = np.nan_to_num(dataset["X"])
        lr_acc.append(cross_val_score(LogisticRegression(max_iter=500), X, dataset["y"], cv=3).mean())
        rf_acc.append(cross_val_score(RandomForestClassifier(50, random_state=0), X, dataset["y"], cv=3).mean())
    return np.array(lr_acc), np.array(rf_acc)


def summarise(name: str, lr_acc: Float[np.ndarray, " n"], rf_acc: Float[np.ndarray, " n"]) -> None:
    """Print how often LR beats RF and the mean accuracies."""
    print(
        f"{name:34s} LR wins {np.mean(lr_acc > rf_acc + 0.02):4.0%} | RF wins {np.mean(rf_acc > lr_acc + 0.02):4.0%} | "
        f"ties {np.mean(abs(lr_acc - rf_acc) <= 0.02):4.0%} | mean acc LR {lr_acc.mean():.3f} RF {rf_acc.mean():.3f}"
    )


course.set_seed(SEED)
base_lr, base_rf = diversity()
summarise("baseline prior", base_lr, base_rf)
fig, ax = plt.subplots(figsize=(5, 5))
ax.scatter(base_lr, base_rf, s=10)
ax.plot([0, 1], [0, 1], "k--", lw=0.8)
ax.set_xlabel("logistic regression CV accuracy")
ax.set_ylabel("random forest CV accuracy")
ax.set_title("Each dot = one synthetic dataset")
course.save_fig(fig, "2_7_diversity")

# %% [markdown]
# **Change one `# GUESS` knob and predict the effect.** The knobs live in `sample_knobs` (`tfs/prior.py`), and `overrides` replaces them. Two experiments:
#
# 1. `edge_kind_p = [1, 0, 0]`: *only* smooth NN edges. **Predict:** what happens to the forest's wins and to the forest's mean accuracy relative to logistic regression?
# 2. `missing_rate = 0.3` (always 30% of cells missing, MCAR). **Predict:** which model degrades more, given that we replace NaN by 0 before fitting?
#
# Write down your guesses, then run. (Edit the dicts and re-run to try your own knob: `d`, `edge_noise`, `non_iid`, `quantise_p`...)

# %%
course.set_seed(SEED)
for name, ov in [
    ("only NN edges", dict(edge_kind_p=np.array([1.0, 0.0, 0.0]))),
    ("30% missing (MCAR)", dict(missing_rate=0.3)),
]:
    lr_acc, rf_acc = diversity(ov)
    summarise(name, lr_acc, rf_acc)

# %% [markdown]
# *What to notice:* on our run the forest wins 39% of baseline datasets, but only 24% when every edge is a smooth NN edge, and its mean accuracy falls from above logistic regression's to just below it:
# remove step-like edges and the forest loses its edge. Thirty percent missing values lowers *both* models by roughly 0.04-0.06 accuracy (our zero-fill hurts both about equally; a model that sees the NaN flags,
# like TabPFN, can do better). The exact numbers are not the point; the *direction* is. A prior is a set of assumptions, and each knob moves the family of worlds the network will be good at. If you set
# `edge_kind_p = [1, 0, 0]` and pretrain, you get a model that has never seen a step edge and will be worse on data that has them. That is the experiment behind the paper's claim that
# **prior design, not architecture, is where TabPFN's strength comes from**; Part 3 trains on this prior, and Part 3's bonus asks you to try a different one.
#
# ## Summary
#
# - An SCM is a DAG plus a function and noise per node, sampled in topological order; a table is a random choice of nodes as features and target.
# - Diversity comes from mixing: graph shapes (GNR with redirection), edge kinds (smooth / step / categorical), noise structure (i.i.d. or prototype mixtures), post-processing (warps, quantisation, missingness), tasks (regression or 2-10 classes).
# - Random code is tested with properties and seeded statistics; this prior is also a *model*, so every `GUESS` is a modelling decision you can vary.
#
# **Where next:** Part 3 pretrains a small TabPFN on this prior and shows why the loss makes it approximate Bayesian inference.
