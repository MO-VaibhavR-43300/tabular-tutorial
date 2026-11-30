"""
A TabPFN-style synthetic prior: random structural causal models (SCMs) -> random tables.

Follows the Methods section of Hollmann et al., Nature 2025 ("Details on the causal
generative process"). The paper gives every STEP but not the NUMBERS, and the generator
code was never released. Every value marked  # GUESS  is ours, chosen with the open
TabPFN v1 / TabICL code as reference. Change them freely — that is the experiment.

Recipe (one call = one brand-new dataset):
  0. sample dataset-level knobs (size, graph size, noise, task type, ...)
  1. sample a DAG: growing network with redirection (GNR)  [+ optional extra edges]
  2. give every edge a random function: small NN | tree | discretisation
  3. sample noise for the root nodes (sometimes non-i.i.d. via prototype mixing)
  4. push the noise through the graph in topological order, adding noise on every edge
  5. pick random nodes as features and one node as the target
  6. post-process: warp, quantise, missing values; reject degenerate datasets

Public API:
  sample_dataset(rng, ...)        -> dict with X, y, and a `trace` explaining how it was made
  get_batch(rng, batch_size, ...) -> torch tensors shaped for the model in tfs/model.py
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from jaxtyping import Float, Int
from torch import Tensor

Parents = dict[int, list[int]]  # node -> its parent nodes; node ids are already in topological order
Edge = tuple[str, Callable[[np.ndarray], np.ndarray]]  # (description, function) for one edge of the graph
Cell = tuple[int, int]  # (node, dimension): one candidate column of the table


# --------------------------------------------------------------------------------------
# Step 0. Dataset-level knobs. Each dataset draws its OWN knobs, so the prior is a
# mixture over many kinds of data (this is the "Bayesian ensemble over hyperparameters").
# --------------------------------------------------------------------------------------
def sample_knobs(rng: np.random.Generator, n_rows: int, n_features: int, task: str | None) -> dict[str, Any]:
    """Dataset-level hyperparameters, drawn fresh for every dataset (so the prior is a mixture over kinds of data)."""
    return dict(
        n_rows=n_rows,
        n_features=n_features,
        task=task or str(rng.choice(["classification", "regression"])),
        n_nodes=int(np.exp(rng.uniform(np.log(max(4, n_features // 2)), np.log(48)))),  # log N ~ U(a,b); GUESS a,b
        redirect_p=float(min(1.0, rng.gamma(2.0, 0.15))),  # P ~ Gamma; GUESS shape/scale
        extra_edge_p=float(rng.choice([0.0, rng.uniform(0, 0.15)])),  # GUESS (see step 1)
        d=int(rng.integers(2, 7)),  # width of each node's vector; GUESS
        edge_noise=float(np.exp(rng.uniform(np.log(1e-3), np.log(0.3)))),  # GUESS (v1 used ~this range)
        edge_kind_p=rng.dirichlet([3, 1, 1]),  # mix of nn / tree / discretise; GUESS
        non_iid=bool(rng.random() < 0.2),  # GUESS
        missing_rate=float(rng.choice([0.0, rng.uniform(0.0, 0.2)], p=[0.7, 0.3])),  # GUESS
        warp_p=float(rng.uniform(0, 0.3)),  # GUESS
        quantise_p=float(rng.uniform(0, 0.3)),  # GUESS
    )


# --------------------------------------------------------------------------------------
# Step 1. Graph
# --------------------------------------------------------------------------------------
def sample_gnr_dag(rng: np.random.Generator, n: int, redirect_p: float, extra_edge_p: float) -> Parents:
    """Growing network with redirection (Krapivsky & Redner 2001).

    Node i arrives, picks a uniformly random older node t; with prob p it instead attaches
    to t's own parent ("redirection" -> rich-get-richer hubs, a scale-free graph).
    Edges go old -> new, so node order is already a topological order.

    NOTE: pure GNR gives every node exactly one parent (a tree). The paper does not say
    how nodes get several parents. We add each other older->newer edge with a small
    probability `extra_edge_p` (our GUESS; TabICLv2 instead samples every edge directly).
    """
    parents = {0: []}
    for i in range(1, n):
        t = int(rng.integers(0, i))
        if parents[t] and rng.random() < redirect_p:
            t = parents[t][0]
        node_parents = {t} | {j for j in range(i) if j != t and rng.random() < extra_edge_p}
        parents[i] = sorted(node_parents)
    return parents


# --------------------------------------------------------------------------------------
# Step 2. Edge functions ("computational modules" in the paper)
# --------------------------------------------------------------------------------------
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


def make_tree_edge(rng: np.random.Generator, d: int) -> Edge:
    """Random axis-aligned decision tree: sharp, step-like dependence (real tables have
    lots of these; smooth NNs alone can't produce them)."""
    depth = int(rng.integers(1, 5))
    feats = rng.integers(0, d, depth)
    q = rng.uniform(0.1, 0.9, depth)
    leaves = rng.normal(0, 1, (2**depth, d))

    def f(x: Float[np.ndarray, "n d"]) -> Float[np.ndarray, "n d"]:
        thr = np.array([np.quantile(x[:, j], qq) for j, qq in zip(feats, q, strict=True)])
        leaf = ((x[:, feats] > thr) * (2 ** np.arange(depth))).sum(1)
        return leaves[leaf]

    return f"tree[depth={depth}]", f


def make_discretise_edge(rng: np.random.Generator, d: int) -> Edge:
    """Snap each point to the nearest of K random prototypes and emit that prototype's
    embedding -> creates categorical structure inside the graph."""
    K = int(np.round(rng.gamma(2.0, 2.0))) + 2  # paper: rounded Gamma + 2; GUESS params
    protos, embeds = rng.normal(0, 1, (K, d)), rng.normal(0, 1, (K, d))

    def f(x: Float[np.ndarray, "n d"]) -> Float[np.ndarray, "n d"]:
        return embeds[((x[:, None] - protos[None]) ** 2).sum(-1).argmin(1)]

    return f"discretise[K={K}]", f


EDGE_MAKERS = [make_nn_edge, make_tree_edge, make_discretise_edge]


# --------------------------------------------------------------------------------------
# Step 3. Root noise
# --------------------------------------------------------------------------------------
def mix_prototypes(
    rng: np.random.Generator, eps: Float[np.ndarray, "n d"], protos: Float[np.ndarray, "M d"], temp: float
) -> Float[np.ndarray, "n d"]:
    """Non-i.i.d. rows: each row is a Dirichlet(temp) convex mixture of the prototype rows, plus a little noise.
    Small temp -> each row is close to ONE prototype (clusters); large temp -> all rows near the prototypes' mean."""
    weights = rng.dirichlet(np.full(len(protos), temp), size=len(eps))
    return weights @ protos + 0.1 * rng.normal(0, 1, eps.shape)


def sample_root_noise(rng: np.random.Generator, n: int, d: int, non_iid: bool) -> Float[np.ndarray, "n d"]:
    """Noise for a root node: Gaussian or uniform, optionally mixed from prototypes so the rows are not i.i.d."""
    if rng.random() < 0.5:
        eps = rng.normal(0, 1, (n, d))
    else:
        eps = rng.uniform(-np.sqrt(3), np.sqrt(3), (n, d))
    if non_iid:
        # Paper: rows are convex mixtures of a few "prototype" rows, so rows are NOT i.i.d.
        M = int(rng.integers(2, 12))
        protos = eps[rng.choice(n, M, replace=False)]
        temp = np.exp(rng.uniform(np.log(0.05), np.log(5)))  # small temp -> each row ~ one prototype
        eps = mix_prototypes(rng, eps, protos, temp)
    return eps


# --------------------------------------------------------------------------------------
# Step 6 helpers. Post-processing
# --------------------------------------------------------------------------------------
def kumaraswamy_warp(rng: np.random.Generator, x: Float[np.ndarray, " n"]) -> Float[np.ndarray, " n"]:
    """Monotone squash/stretch of a feature (Kumaraswamy CDF) -> skewed marginals."""
    u = (x - x.min()) / (x.max() - x.min() + 1e-9)
    a, b = rng.uniform(0.3, 4.0, 2)
    return 1 - (1 - u**a) ** b


def quantise(rng: np.random.Generator, x: Float[np.ndarray, " n"]) -> Float[np.ndarray, " n"]:
    """Turn a numeric feature into an ordinal one with n_levels levels."""
    n_levels = int(rng.integers(2, 12))
    edges = np.quantile(x, np.sort(rng.uniform(0, 1, n_levels - 1)))
    return np.digitize(x, edges).astype(float)


def standardise(v: Float[np.ndarray, "n d"]) -> Float[np.ndarray, "n d"]:
    """Zero mean, unit variance per column."""
    return (v - v.mean(0)) / (v.std(0) + 1e-6)


# --------------------------------------------------------------------------------------
# Steps 3-5 and the classification target, as separate functions (so each can be an exercise)
# --------------------------------------------------------------------------------------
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


def propagate(
    rng: np.random.Generator,
    parents: Parents,
    edges: dict[tuple[int, int], Edge],
    n: int,
    d: int,
    edge_noise: float,
    non_iid: bool,
) -> dict[int, Float[np.ndarray, "n d"]]:
    """Steps 3+4: noise at the roots, then every other node = sum of its parents' edge functions
    + noise, in topological order. Every node is standardised. Returns {node: (n, d) array}."""
    values = {}
    with np.errstate(all="ignore"):
        for node in range(len(parents)):
            if not parents[node]:
                v = sample_root_noise(rng, n, d, non_iid)
            else:
                v = sum(edges[(p, node)][1](values[p]) for p in parents[node])
                v = v + rng.normal(0, edge_noise, v.shape)
            values[node] = standardise(
                np.nan_to_num(v, posinf=0, neginf=0)
            )  # keep scales sane (GUESS; TabICL does similar)
    return values


def read_off(
    rng: np.random.Generator, values: dict[int, Float[np.ndarray, "n d"]], nf: int
) -> tuple[Float[np.ndarray, "n nf"], Float[np.ndarray, " n"], Cell, list[Cell]]:
    """Step 5: each (node, dim) pair is one candidate column. Pick a target cell, then nf feature cells
    (never the target unless there are too few other cells). Returns X (n, nf), z (n,), target cell, feature cells."""
    d = values[0].shape[1]
    cells = [(node, j) for node in values for j in range(d)]
    target_cell = cells[rng.integers(len(cells))]
    others = [c for c in cells if c != target_cell]
    pick = rng.choice(len(others), nf, replace=len(others) < nf)
    feature_cells = [others[i] for i in pick]
    X = np.stack([values[node][:, j] for node, j in feature_cells], 1)
    z = values[target_cell[0]][:, target_cell[1]]
    return X, z, target_cell, feature_cells


def classification_target(rng: np.random.Generator, z: Float[np.ndarray, " n"], K: int) -> Int[np.ndarray, " n"]:
    """Thresholds at random quantiles of the target node (TabPFN v1 style); then randomly permute
    class ids so class 0 is not always "smallest". Returns integer ids 0..K'-1 (K' <= K)."""
    cuts = np.quantile(z, np.sort(rng.uniform(0.05, 0.95, K - 1)))
    y = np.digitize(z, cuts)
    y = rng.permutation(K)[y]
    _, y = np.unique(y, return_inverse=True)
    return y


def is_degenerate(y: np.ndarray, task: str, n_classes: int | None = None) -> bool:
    """Rejection rule: degenerate tasks teach nothing."""
    if task == "classification":
        counts = np.bincount(y)
        return bool(len(counts) < 2 or counts.min() < 2 or (n_classes and len(counts) != n_classes))
    return bool(np.std(y) < 1e-6)


# --------------------------------------------------------------------------------------
# One dataset
# --------------------------------------------------------------------------------------
def sample_dataset(
    rng: np.random.Generator,
    n_rows: int = 512,
    n_features: int | None = None,
    task: str | None = None,
    max_classes: int = 10,
    n_classes: int | None = None,
    max_tries: int = 50,
) -> dict[str, Any]:
    """Draw ONE synthetic dataset. Returns dict(X, y, task, trace)."""
    for _ in range(max_tries):
        nf = n_features or int(np.clip(rng.beta(0.95, 8.0) * 160, 1, 160))  # paper's Beta(0.95, 8)
        knobs = sample_knobs(rng, n_rows, nf, task)
        n, d = knobs["n_rows"], knobs["d"]

        # 1. graph
        parents = sample_gnr_dag(rng, knobs["n_nodes"], knobs["redirect_p"], knobs["extra_edge_p"])
        # 2. edges
        edges = build_edges(rng, parents, d, knobs["edge_kind_p"])
        # 3 + 4. noise at roots, then propagate in topological order
        values = propagate(rng, parents, edges, n, d, knobs["edge_noise"], knobs["non_iid"])

        # 5. read off features and target
        X, z, target_cell, feature_cells = read_off(rng, values, nf)

        if knobs["task"] == "regression":
            y = z.astype(float)
        else:
            y = classification_target(rng, z, n_classes or int(rng.integers(2, max_classes + 1)))

        # 6. post-process features
        for j in range(nf):
            u = rng.random()
            if u < knobs["warp_p"]:
                X[:, j] = kumaraswamy_warp(rng, X[:, j])
            elif u < knobs["warp_p"] + knobs["quantise_p"]:
                X[:, j] = quantise(rng, X[:, j])
        if knobs["missing_rate"] > 0:  # MCAR: missing completely at random
            X[rng.random(X.shape) < knobs["missing_rate"]] = np.nan

        # rejection: degenerate tasks teach nothing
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


# --------------------------------------------------------------------------------------
# A batch for PFN training: many datasets with the same shape
# --------------------------------------------------------------------------------------
def get_batch(
    rng: np.random.Generator,
    batch_size: int = 16,
    n_rows: int = 256,
    n_features: int | None = None,
    max_features: int = 10,
    task: str = "classification",
    max_classes: int = 10,
) -> tuple[Float[Tensor, "R B C"], Float[Tensor, "R B"], int]:
    """Returns x (R, B, C), y (R, B) and n_train. Rows [0, n_train) are the context;
    rows [n_train, R) are the ones the model must predict (the loss is on those).

    All datasets in a batch share R, C and n_train (so they stack into one tensor);
    those three are re-drawn every batch so the model sees many shapes over training.
    """
    C = n_features or int(rng.integers(1, max_features + 1))
    n_train = int(rng.integers(max(8, n_rows // 10), n_rows - 8))
    xs, ys = [], []
    for _ in range(batch_size):
        dataset = sample_dataset(rng, n_rows=n_rows, n_features=C, task=task, max_classes=max_classes)
        # shuffle rows so train/test split is random w.r.t. any non-i.i.d. structure
        perm = rng.permutation(n_rows)
        xs.append(dataset["X"][perm])
        ys.append(dataset["y"][perm])
    x = torch.tensor(np.stack(xs, 1))  # (R, B, C)
    y = torch.tensor(np.stack(ys, 1), dtype=torch.float32)  # (R, B)
    return x, y, n_train
