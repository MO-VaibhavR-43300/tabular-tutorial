"""
Toy prior with an exactly computable posterior (lesson 03, part A): Bayesian logistic regression.

    phi = (w, b),  w ~ N(0, 2^2 I),  b ~ N(0, 1),  x ~ N(0, I),  y ~ Bernoulli(sigmoid(w.x + b))

A PFN trained on `logreg_prior_batch` should output `exact_posterior_predictive`.
"""

from __future__ import annotations

import numpy as np
import torch
from jaxtyping import Float
from torch import Tensor

DIM, R = 2, 64


def logreg_prior_batch(
    rng: np.random.Generator, B: int = 64, dim: int = DIM, n_rows: int = R
) -> tuple[Float[Tensor, "R B dim"], Float[Tensor, "R B"], int]:
    """One training batch. Returns x (R, B, dim), y (R, B), n_train (random in [2, 40))."""
    n_train = int(rng.integers(2, 40))
    x = rng.normal(0, 1, (n_rows, B, dim))
    w = rng.normal(0, 2, (B, dim))
    b = rng.normal(0, 1, B)
    p = 1 / (1 + np.exp(-((x * w).sum(-1) + b)))
    y = (rng.random((n_rows, B)) < p).astype(np.float32)
    return torch.tensor(x, dtype=torch.float32), torch.tensor(y), n_train


def exact_posterior_predictive(
    xtr: Float[np.ndarray, "N dim"],
    ytr: Float[np.ndarray, " N"],
    xte: Float[np.ndarray, "M dim"],
    S: int = 200_000,
    seed: int = 1,
    dim: int = DIM,
) -> Float[np.ndarray, " M"]:
    """Importance sampling: draw phi from the prior, weight by the likelihood p(D|phi)."""
    r = np.random.default_rng(seed)
    w = r.normal(0, 2, (S, dim))
    b = r.normal(0, 1, S)
    logit_tr = xtr @ w.T + b  # (N, S)
    loglik = (ytr[:, None] * -np.logaddexp(0, -logit_tr) + (1 - ytr[:, None]) * -np.logaddexp(0, logit_tr)).sum(0)
    wt = np.exp(loglik - loglik.max())
    wt /= wt.sum()
    return (1 / (1 + np.exp(-(xte @ w.T + b)))) @ wt  # (M,)
