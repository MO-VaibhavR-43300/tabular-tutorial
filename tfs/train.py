"""
PFN pretraining loop (Müller et al. 2022; Hollmann et al. 2025).

    repeat:
        D ~ prior                                   (a brand-new synthetic dataset)
        split D into context (x_train, y_train) and query (x_test, y_test)
        loss = - log q_theta(y_test | x_test, x_train, y_train)     (cross-entropy)
        gradient step on theta

Minimising this expected loss over the prior makes q_theta approach the Bayesian
posterior predictive p(y_test | x_test, D_train) under that prior (lesson 03 tests it).
The official pretraining code is not public; this is our minimal version.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable

import torch
import torch.nn.functional as Fn
from jaxtyping import Float, Int
from torch import Tensor, nn


def pick_device() -> str:
    """'cuda' if available, else 'mps' (Apple GPU), else 'cpu'."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def densify_like_model(y_RB: Float[Tensor, "R B"], n_train: int) -> Int[Tensor, "R B"]:
    """The model re-indexes classes by rank among the TRAIN labels. Do the same to the
    targets; test rows whose class never appears in train get -100 (ignored)."""
    y = y_RB.clone()
    for b in range(y.shape[1]):
        u = torch.unique(y[:n_train, b])
        idx = (y[:, b, None] > u).sum(-1)
        seen = (y[:, b, None] == u).any(-1)
        y[:, b] = torch.where(seen, idx.to(y.dtype), torch.full_like(y[:, b], -100))
    return y.long()


def pfn_classification_loss(
    model: nn.Module, x: Float[Tensor, "R B C"], y: Float[Tensor, "R B"], n_train: int
) -> Float[Tensor, ""]:
    """Cross-entropy of the model's test-row predictions given the train rows (the PFN objective)."""
    logits = model(x, y[:n_train])  # (M, B, n_out)
    target = densify_like_model(y, n_train)[n_train:]  # (M, B)
    return Fn.cross_entropy(logits.flatten(0, 1), target.flatten(), ignore_index=-100)


def warmup_cosine(step: int, warmup: int, total: int) -> float:
    """Learning-rate multiplier: linear warm-up over `warmup` steps, times a cosine decay from 1 to 0 over `total`."""
    return min(1.0, (step + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * step / total))


def train(
    model: nn.Module,
    batch_fn: Callable[[], tuple[Tensor, Tensor, int]],
    steps: int = 2000,
    lr: float = 3e-4,
    warmup: int = 100,
    device: str | None = None,
    log_every: int = 100,
    eval_fn: Callable[[nn.Module], str] | None = None,
    loss_fn: Callable[[nn.Module, Tensor, Tensor, int], Tensor] | None = None,
) -> list[tuple[int, float]]:
    """batch_fn() -> (x (R,B,C), y (R,B), n_train). Returns list of (step, loss).
    loss_fn(model, x, y, n_train) defaults to pfn_classification_loss (exercise 3.2 plugs in the learner's)."""
    loss_fn = loss_fn or pfn_classification_loss
    device = device or pick_device()
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: warmup_cosine(s, warmup, steps))
    history, running, t0 = [], [], time.time()
    for step in range(1, steps + 1):
        x, y, n_train = batch_fn()
        loss = loss_fn(model, x.to(device), y.to(device), n_train)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        running.append(loss.item())
        if step % log_every == 0 or step == steps:
            avg = sum(running) / len(running)
            running = []
            history.append((step, avg))
            extra = f"  {eval_fn(model)}" if eval_fn else ""
            print(f"  step {step:>5}/{steps}  loss {avg:.4f}  ({time.time() - t0:.0f}s){extra}", flush=True)
    model.eval()
    return history
