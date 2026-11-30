"""
The "bar distribution" (Riemann distribution): how TabPFN outputs a full predictive
distribution for regression.

Idea: chop the (z-normalised) target axis into K buckets with borders b_0 < ... < b_K.
The network outputs K logits; softmax gives bucket probabilities p_k. Inside bucket k the
density is flat:   p(y) = p_k / (b_{k+1} - b_k)      for y in bucket k.
So regression becomes K-way classification, and the NLL training loss is just
cross-entropy plus a log-width term. Any shape is possible: skewed, multi-modal, ...

"Full support": the first and last buckets are replaced by half-normal tails so that
p(y) > 0 for every real y (otherwise an outlier target would give infinite loss).
The released regressor uses K = 5000 buckets; their borders are stored in the checkpoint
(`criterion.borders`), chosen so each bucket holds a similar share of prior targets.
"""

from __future__ import annotations

import torch
from jaxtyping import Float, Int
from torch import Tensor


class BarDistribution:
    """Predictive distribution over a fixed grid of K target buckets, with half-normal tails (TabPFN's regression head)."""

    def __init__(self, borders: Float[Tensor, " K_plus_1"]):
        self.borders = borders.double()
        self.widths = self.borders[1:] - self.borders[:-1]
        self.K = len(self.widths)

    def bucket_of(self, y: Float[Tensor, "*batch"]) -> Int[Tensor, "*batch"]:
        """Index k of the bucket that contains y (borders[k] < y <= borders[k+1]); values outside the grid clamp to the tails."""
        idx = torch.searchsorted(self.borders, y.double(), right=False) - 1
        idx[y.double() == self.borders[0]] = 0
        return idx.clamp(0, self.K - 1)

    def _tail_halfnormal(self, width: Float[Tensor, ""]) -> torch.distributions.HalfNormal:
        # half-normal whose median equals the outer bucket width (p=0.5 mass inside it)
        scale = width / torch.distributions.HalfNormal(torch.tensor(1.0, dtype=torch.float64)).icdf(
            torch.tensor(0.5, dtype=torch.float64)
        )
        return torch.distributions.HalfNormal(scale)

    def log_density(self, logits: Float[Tensor, "*batch K"], y: Float[Tensor, "*batch"]) -> Float[Tensor, "*batch"]:
        """log p(y) under the predicted distribution (negative = the training loss)."""
        logp = torch.log_softmax(logits.double(), -1)
        k = self.bucket_of(y)
        out = logp.gather(-1, k[..., None])[..., 0] - torch.log(self.widths[k])
        left, right = k == 0, k == self.K - 1
        # outer buckets: replace "flat over width" with a half-normal tail
        hl, hr = self._tail_halfnormal(self.widths[0]), self._tail_halfnormal(self.widths[-1])
        out[left] += hl.log_prob((self.borders[1] - y.double()[left]).clamp(min=1e-8)) + torch.log(self.widths[0])
        out[right] += hr.log_prob((y.double()[right] - self.borders[-2]).clamp(min=1e-8)) + torch.log(self.widths[-1])
        return out

    def mean(self, logits: Float[Tensor, "*batch K"]) -> Float[Tensor, "*batch"]:
        """Mean of the predictive distribution: bucket midpoints, except the two tails, which use the half-normal mean."""
        mids = self.borders[:-1] + self.widths / 2
        # outer buckets are half-normal tails, so their "centre" is the tail's mean
        mids[0] = self.borders[1] - self._tail_halfnormal(self.widths[0]).mean
        mids[-1] = self.borders[-2] + self._tail_halfnormal(self.widths[-1]).mean
        return (torch.softmax(logits.double(), -1) * mids).sum(-1)

    def quantile(self, logits: Float[Tensor, "*batch K"], q: float) -> Float[Tensor, "*batch"]:
        """Inverse CDF, assuming a flat density inside each bucket (tails ignored)."""
        p = torch.softmax(logits.double(), -1)
        cdf = p.cumsum(-1)
        k = torch.searchsorted(cdf, torch.full((*cdf.shape[:-1], 1), q, dtype=cdf.dtype))[..., 0].clamp(max=self.K - 1)
        prev = torch.where(
            k > 0, cdf.gather(-1, (k - 1).clamp(min=0)[..., None])[..., 0], torch.zeros_like(k, dtype=cdf.dtype)
        )
        frac = (q - prev) / p.gather(-1, k[..., None])[..., 0].clamp(min=1e-12)
        return self.borders[k] + frac.clamp(0, 1) * self.widths[k]

    def density_curve(self, logits_1d: Float[Tensor, " K"]) -> tuple[Float[Tensor, " K"], Float[Tensor, " K"]]:
        """(x, density) step curve for plotting one prediction."""
        p = torch.softmax(logits_1d.double(), -1)
        return self.borders[:-1] + self.widths / 2, p / self.widths
