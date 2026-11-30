"""Tests for Part 5. Reference: tfs/bar_distribution.py and Prior Labs' FullSupportBarDistribution."""

import numpy as np
import torch
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split

from tfs.bar_distribution import BarDistribution
from tfs.course import assert_close, ok


def _official(borders):
    try:
        from tabpfn.architectures.shared.bar_distribution import FullSupportBarDistribution
    except Exception:
        return None
    return FullSupportBarDistribution(borders.double())


def _cases(borders, n=60, seed=0):
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(n, len(borders) - 1, generator=g, dtype=torch.float64) * 3
    edge = torch.stack(
        [
            borders[0] - 1,
            borders[-1] + 3,
            borders[1] - 1e-3,
            borders[-2] + 1e-3,
            borders[0],
            borders[2500],
            borders[1],
            borders[-2],
            torch.tensor(0.0, dtype=torch.float64),
        ]
    )
    ys = torch.cat([torch.randn(n - len(edge), generator=g, dtype=torch.float64) * 2, edge])
    return logits, ys


def test_bucket_of(fn, borders):
    ref = BarDistribution(borders)
    _, ys = _cases(borders)
    got = fn(borders, ys.clone())
    assert got.dtype == torch.long, f"return a long tensor, got {got.dtype}"
    want = ref.bucket_of(ys)
    bad = (got != want).nonzero().flatten()
    assert len(bad) == 0, (
        f"{len(bad)} of {len(ys)} wrong, e.g. y={ys[bad[0]].item():.6g} -> {got[bad[0]].item()} "
        f"(expected {want[bad[0]].item()}). Points ON a border are the usual culprit: check right= and the y == borders[0] rule"
    )
    assert fn(borders, borders[:1].clone()).item() == 0, "y == borders[0] must be bucket 0"
    assert fn(borders, torch.tensor([1e9], dtype=torch.float64)).item() == len(borders) - 2, (
        "y above the last border must clamp to bucket K-1"
    )
    ok("5.1 bucket_of")


def test_log_density(fn, borders):
    logits, ys = _cases(borders)
    got = fn(borders, logits, ys.clone())
    assert got.shape == ys.shape, f"shape {tuple(got.shape)} != {tuple(ys.shape)}"
    assert torch.isfinite(got).all(), (
        "log-density must be finite everywhere, including far outside the borders (that is the point of the tails)"
    )
    inner = (ys > borders[1]) & (ys < borders[-2])
    want = BarDistribution(borders).log_density(logits, ys)
    assert_close(got[inner], want[inner], 1e-9, "log-density for y in the INNER buckets")
    assert_close(got[~inner], want[~inner], 1e-9, "log-density for y in the two TAIL buckets")
    off = _official(borders)
    if off is not None:
        nll = off(logits[:, None], ys[:, None])[:, 0]
        assert_close(-got, nll, 1e-9, "negative log-density vs official FullSupportBarDistribution")
        src = "official FullSupportBarDistribution"
    else:
        src = "tfs reference (tabpfn not importable)"
    # normalisation: inner buckets are flat (integrate exactly at midpoints), tails are smooth (integrate numerically)
    K = len(borders) - 1
    lg = torch.full((1, K), -30.0, dtype=torch.float64)
    lg[0, 2500], lg[0, 0], lg[0, -1] = 0.0, -1.0, -1.0
    widths = borders[1:] - borders[:-1]
    mids = (borders[:-1] + widths / 2)[1:-1]
    inner_mass = (fn(borders, lg.expand(len(mids), -1), mids).exp() * widths[1:-1]).sum().item()
    tl = torch.linspace(borders[1].item() - 3000, borders[1].item() - 1e-9, 200_001, dtype=torch.float64)
    tr = torch.linspace(borders[-2].item() + 1e-9, borders[-2].item() + 3000, 200_001, dtype=torch.float64)
    tail_mass = sum(torch.trapezoid(fn(borders, lg.expand(len(t), -1), t).exp(), t).item() for t in (tl, tr))
    mass = inner_mass + tail_mass
    assert abs(mass - 1) < 1e-3, (
        f"the density integrates to {mass:.4f} (inner {inner_mass:.4f} + tails {tail_mass:.4f}), not 1: check the tails"
    )
    ok(f"5.2 log_density matches the {src} (incl. tails) and integrates to 1")


def test_mean(fn, borders):
    logits, _ = _cases(borders)
    got = fn(borders, logits)
    off = _official(borders)
    want = off.mean(logits) if off is not None else BarDistribution(borders).mean(logits)
    assert_close(got, want.double(), 1e-9, "mean")
    lg = torch.full((1, len(borders) - 1), -50.0, dtype=torch.float64)
    lg[0, 0] = 0.0
    mid = (borders[0] + borders[1]) / 2
    assert not torch.allclose(fn(borders, lg), mid[None]), (
        "all mass in the left tail: the mean must be the half-normal's mean, not the bucket midpoint"
    )
    ok("5.3 mean (tail buckets use the half-normal mean)")


def test_quantile(fn, borders):
    logits, _ = _cases(borders)
    ref = BarDistribution(borders)
    for q in (0.01, 0.1, 0.5, 0.9, 0.99):
        assert_close(fn(borders, logits, q), ref.quantile(logits, q), 1e-9, f"quantile(q={q})")
    qs = torch.stack([fn(borders, logits, q) for q in np.linspace(0.02, 0.98, 25)])
    assert (qs[1:] >= qs[:-1] - 1e-12).all(), "quantiles must be non-decreasing in q"
    ok("5.4 quantile (matches reference, monotone in q)")


def test_predict_dist(fn, net, borders):
    X, Y = load_diabetes(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, Y, test_size=0.3, random_state=0)
    lg, mu, sd = fn(net, Xtr, ytr, Xte)
    assert tuple(lg.shape) == (len(Xte), len(borders) - 1), f"logits must be (M, 5000), got {tuple(lg.shape)}"
    assert abs(mu - ytr.mean()) < 1e-9 and abs(sd - ytr.std()) < 1e-9, (
        "mu and sd must be the TRAIN mean and std (ddof=0)"
    )
    pred = BarDistribution(borders).mean(lg).numpy() * sd + mu
    rmse = float(np.sqrt(np.mean((pred - yte) ** 2)))
    assert rmse < 60, (
        f"RMSE {rmse:.1f} on diabetes; a correct single pass gets about 56. Did you z-normalise y and map back?"
    )
    ok(f"5.5 predict_dist: diabetes RMSE {rmse:.1f} from one forward pass")
