"""
TabPFN v2 (Nature 2025) architecture, written from scratch for learning.

Every line here is our own code, written to match the released checkpoint exactly.
Lesson 02 loads the official weights into this model and checks that our output is
numerically identical to Prior Labs' implementation (src/tabpfn/architectures/tabpfn_v2.py).

Shape letters used in variable names (same convention as the official code):
    R = rows (train + test)       N = train rows ("context")     M = test rows
    B = batch of datasets         C = feature columns            G = feature groups
    T = tokens per row (G + 1)    F = features per group (2)     E = embedding size (192)
    H = heads (6), D = head dim (32)

The whole model in one picture
------------------------------
    table (R x C) ──► group features in pairs ──► encode each cell-group to a 192-d token
    y_train (N)   ──► encode targets (test rows get "missing") ─► one extra token per row
                                    │
                         grid of tokens: R rows x (G + 1) columns
                                    │
            ┌──────── repeat 12 times (one "block") ────────┐
            │ 1. attention ACROSS COLUMNS within each row   │  (features talk to each other
            │    + residual, LayerNorm                       │   and to this row's label)
            │ 2. attention ACROSS ROWS within each column   │  (test rows read train rows;
            │    + residual, LayerNorm                       │   train rows never read test)
            │ 3. MLP on every token + residual, LayerNorm    │
            └────────────────────────────────────────────────┘
                                    │
             take the target-column token of each TEST row ──► MLP ──► logits
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import einops
import torch
import torch.nn.functional as Fn
from jaxtyping import Bool, Float
from torch import Tensor, nn

NAN_INDICATOR, POS_INF_INDICATOR, NEG_INF_INDICATOR = -2.0, 2.0, 4.0


@dataclass
class Config:
    """Hyperparameters of the network. The defaults are those of the released v2 classifier."""

    emsize: int = 192  # E: width of every token
    nlayers: int = 12  # number of blocks
    nhead: int = 6  # attention heads (head dim = 192 / 6 = 32)
    features_per_group: int = 2  # two raw features share one token
    n_out: int = 10  # 10 classes (classifier) or 5000 buckets (regressor)
    is_classification: bool = True
    column_embedding_seed: int = 0  # v2 uses torch.randn with seed 0


# =====================================================================================
# 1. Input encoding — turning a raw table into tokens
# =====================================================================================
def nan_inf_indicator(x: Float[Tensor, "*shape"]) -> Float[Tensor, "*shape"]:
    """Extra channel telling the model which cells were NaN / +inf / -inf (else 0). Same dtype as x."""
    return (
        torch.isnan(x) * NAN_INDICATOR
        + (torch.isinf(x) & (x > 0)) * POS_INF_INDICATOR
        + (torch.isinf(x) & (x < 0)) * NEG_INF_INDICATOR
    ).to(x.dtype)


def impute(x: Float[Tensor, "R ..."], n_train: int) -> tuple[Float[Tensor, "R ..."], Float[Tensor, "R ..."]]:
    """Replace NaN/inf by the column's mean over its finite TRAIN values. Also returns the flags, taken before."""
    flags = nan_inf_indicator(x)
    train = x[:n_train]
    finite = torch.isfinite(train)
    mean = torch.where(finite, train, 0).sum(0) / finite.sum(0).clamp(min=1)
    return torch.where(torch.isfinite(x), x, mean), flags


def standardise(x: Float[Tensor, "R ..."], n_train: int) -> Float[Tensor, "R ..."]:
    """Zero mean, unit (unbiased) std per column, both measured on the TRAIN rows only."""
    train = x[:n_train]
    std = train.std(0) if n_train > 1 else torch.ones_like(train[0])
    std = std.masked_fill(std == 0, 1)
    return (x - train.mean(0)) / (std + torch.finfo(x.dtype).eps)  # the official code adds eps too


def nonconstant_mask(x: Float[Tensor, "R ..."]) -> Bool[Tensor, "..."]:
    """True where a column is NOT constant over all rows (train + test)."""
    return ~(x[1:] == x[0]).all(0)


def group_features(x_RBC: Float[Tensor, "R B C"], F: int) -> Float[Tensor, "R B G F"]:
    """Official detail: zero-pad C to a multiple of F, cut into groups of F, and inside each group
    move the non-constant columns to the front and zero the constant ones."""
    x = Fn.pad(x_RBC, (0, -x_RBC.shape[-1] % F))
    x = einops.rearrange(x, "r b (g f) -> r b g f", f=F)
    keep = nonconstant_mask(x)  # (B, G, F)
    order = torch.argsort((~keep).to(torch.int8), dim=-1, stable=True)  # non-constant first
    x = torch.gather(x, -1, order[None].expand_as(x))
    slot_used = torch.arange(F, device=x.device) < keep.sum(-1, keepdim=True)  # the first n_keep slots
    return torch.where(slot_used, x, 0.0)


def rescale_groups(x: Float[Tensor, "R B G F"], F: int) -> Float[Tensor, "R B G F"]:
    """Official detail: a group with only `used` live columns is scaled by sqrt(F / used), so every
    token carries the same energy; constant columns are zeroed."""
    keep = nonconstant_mask(x)
    used = keep.sum(-1, keepdim=True).clamp(min=1)
    return torch.where(keep, x * torch.sqrt(F / used), 0.0)


def encode_features(x_RBC: Float[Tensor, "R B C"], n_train: int, F: int) -> Float[Tensor, "R B G twoF"]:
    """Raw table -> [F standardised values, F NaN/inf flags] per (row, dataset, feature group).
    Every statistic comes from the n_train train rows (which come first)."""
    x = group_features(x_RBC, F)
    x, flags = impute(x, n_train)
    x = rescale_groups(standardise(x, n_train), F)
    return torch.cat([x, flags], -1)


def encode_targets(y_NB: Float[Tensor, "N B"], R: int, is_classification: bool) -> Float[Tensor, "R B 2"]:
    """Train labels -> one [value, NaN flag] vector per row, train and test.

    Test rows are padded with NaN, so the model sees flag -2 ("missing") and the train-mean value.
    For classification the labels are re-indexed to 0..K-1 by rank among the train labels.
    """
    N, B = y_NB.shape
    y = Fn.pad(y_NB, (0, 0, 0, R - N), value=float("nan"))  # test labels are "missing"
    y, flags = impute(y, N)
    if is_classification:
        for b in range(B):  # datasets can have different label sets
            y[:, b] = torch.searchsorted(torch.unique(y[:N, b]), y[:, b].contiguous())
    return torch.stack([y, flags], -1)


# =====================================================================================
# 2. Attention — written out by hand
# =====================================================================================
class MultiHeadAttention(nn.Module):
    """Plain multi-head attention, no biases (as in TabPFN)."""

    def __init__(self, E: int, H: int):
        super().__init__()
        self.H, self.D = H, E // H
        self.Wq = nn.Linear(E, E, bias=False)
        self.Wk = nn.Linear(E, E, bias=False)
        self.Wv = nn.Linear(E, E, bias=False)
        self.Wo = nn.Linear(E, E, bias=False)

    def attend(
        self,
        q: Float[Tensor, "batch q_pos H D"],
        k: Float[Tensor, "batch k_pos Hk D"],
        v: Float[Tensor, "batch k_pos Hk D"],
    ) -> Float[Tensor, "batch q_pos E"]:
        """softmax(q k^T / sqrt(D)) v per head, heads merged at the end. Hk is H, or 1 for a K/V head shared by all heads."""
        k, v = k.expand(-1, -1, self.H, -1), v.expand(-1, -1, self.H, -1)
        scores = einops.einsum(q, k, "batch q_pos h d, batch k_pos h d -> batch h q_pos k_pos") / math.sqrt(self.D)
        out = einops.einsum(scores.softmax(-1), v, "batch h q_pos k_pos, batch k_pos h d -> batch q_pos h d")
        return einops.rearrange(out, "batch q_pos h d -> batch q_pos (h d)")

    def split(self, t: Float[Tensor, "... E"]) -> Float[Tensor, "... H D"]:
        """Split the last axis into heads."""
        return einops.rearrange(t, "... (h d) -> ... h d", h=self.H)


class FeatureAttention(MultiHeadAttention):
    """Step 1 of a block: within ONE row, every column-token attends to every other
    (including the label token). Rows are independent -> rows go into the batch dim."""

    def forward(self, x: Float[Tensor, "batch T E"]) -> Float[Tensor, "batch T E"]:
        """`batch` = B*R: every row of every table, each attended over independently."""
        q, k, v = self.split(self.Wq(x)), self.split(self.Wk(x)), self.split(self.Wv(x))
        return self.Wo(self.attend(q, k, v))


class ItemAttention(MultiHeadAttention):
    """Step 2 of a block: within ONE column, rows attend to rows.

    The train/test rule is implemented without a mask matrix:
      * train rows (0..N-1) attend to all train rows (including themselves);
      * test rows (N..R-1) attend ONLY to train rows - never to themselves or other test rows.
      * v2 detail ("multi-query" for test rows): test queries use all 6 heads but all
        read the SAME single key/value head (head 0). Only 1/6 of K/V needs caching.
    """

    def forward(self, x: Float[Tensor, "batch R E"], N: int) -> Float[Tensor, "batch R E"]:
        """`batch` = B*T: every token column of every table; the first N of the R rows are train rows."""
        q = self.split(self.Wq(x))
        k, v = self.split(self.Wk(x[:, :N])), self.split(self.Wv(x[:, :N]))
        out_train = self.attend(q[:, :N], k, v)
        out_test = self.attend(q[:, N:], k[:, :, :1], v[:, :, :1])  # head 0 only
        return self.Wo(torch.cat([out_train, out_test], 1))


class Block(nn.Module):
    """One TabPFN layer: feature-attn -> item-attn -> MLP, each with residual + post-LN."""

    def __init__(self, E: int, H: int):
        super().__init__()
        self.feat_attn = FeatureAttention(E, H)
        self.item_attn = ItemAttention(E, H)
        self.mlp = nn.Sequential(nn.Linear(E, 4 * E, bias=False), nn.GELU(), nn.Linear(4 * E, E, bias=False))
        self.ln1, self.ln2, self.ln3 = (nn.LayerNorm(E, elementwise_affine=False) for _ in range(3))
        # Xavier for q/k/v, ZERO for every projection that writes back into the residual stream
        for att in (self.feat_attn, self.item_attn):
            for W in (att.Wq, att.Wk, att.Wv):
                nn.init.xavier_uniform_(W.weight)
            nn.init.zeros_(att.Wo.weight)
        nn.init.zeros_(self.mlp[2].weight)

    def forward(self, x: Float[Tensor, "B R T E"], N: int) -> Float[Tensor, "B R T E"]:
        B = x.shape[0]
        rows = einops.rearrange(x, "b r t e -> (b r) t e")
        x = einops.rearrange(self.ln1(rows + self.feat_attn(rows)), "(b r) t e -> b r t e", b=B)

        cols = einops.rearrange(x, "b r t e -> (b t) r e")
        x = einops.rearrange(self.ln2(cols + self.item_attn(cols, N)), "(b t) r e -> b r t e", b=B)

        return self.ln3(x + self.mlp(x))


# =====================================================================================
# 3. The full model
# =====================================================================================
class TabPFNFromScratch(nn.Module):
    """TabPFN v2: encoders, `nlayers` blocks of feature + item attention, and a decoder head on the test rows' label tokens."""

    def __init__(self, cfg: Config | None = None):
        super().__init__()
        cfg = cfg or Config()
        E, F = cfg.emsize, cfg.features_per_group
        self.cfg = cfg
        self.x_embed = nn.Linear(2 * F, E, bias=False)  # [F values, F nan-flags] -> E
        self.y_embed = nn.Linear(2, E)  # [y value, nan-flag] -> E
        self.col_embed = nn.Linear(E // 4, E)  # random column identity -> E
        self.blocks = nn.ModuleList(Block(E, cfg.nhead) for _ in range(cfg.nlayers))
        self.head = nn.Sequential(nn.Linear(E, 4 * E), nn.GELU(), nn.Linear(4 * E, cfg.n_out))

    def column_identity(self, G: int, device: torch.device | str, dtype: torch.dtype) -> Float[Tensor, "G E"]:
        """A random (fixed-seed) vector per feature group, through the learned col_embed."""
        g = torch.Generator().manual_seed(self.cfg.column_embedding_seed)
        r = torch.randn((G, self.cfg.emsize // 4), generator=g, dtype=dtype).to(device)
        return self.col_embed(r)

    def embed(self, x_RBC: Float[Tensor, "R B C"], y_NB: Float[Tensor, "N B"]) -> Float[Tensor, "B R T E"]:
        """The token grid: G feature tokens (+ column identity) and the label token LAST, per row.

        Args:
            x_RBC: all rows of B tables, the N train rows first.
            y_NB: the train labels.
        """
        R, N = x_RBC.shape[0], y_NB.shape[0]
        tok_x = self.x_embed(encode_features(x_RBC, N, self.cfg.features_per_group))  # (R, B, G, E)
        tok_x = tok_x + self.column_identity(tok_x.shape[2], x_RBC.device, tok_x.dtype)
        tok_y = self.y_embed(encode_targets(y_NB, R, self.cfg.is_classification))[:, :, None]  # (R, B, 1, E)
        return einops.rearrange(torch.cat([tok_x, tok_y], dim=2), "r b t e -> b r t e")

    def forward(self, x_RBC: Float[Tensor, "R B C"], y_NB: Float[Tensor, "N B"]) -> Float[Tensor, "M B n_out"]:
        """Logits for the M = R - N test rows: embed, run the blocks, decode the test rows' label tokens."""
        N = y_NB.shape[0]
        h = self.embed(x_RBC, y_NB)
        for block in self.blocks:
            h = block(h, N)
        return einops.rearrange(self.head(h[:, N:, -1]), "b m o -> m b o")

    def load_official_checkpoint(self, state_dict: dict[str, Tensor]) -> TabPFNFromScratch:
        """Translate Prior Labs' key names (and fused tensor layout) into ours."""
        sd = {}
        for k, v in state_dict.items():
            if k.startswith("criterion."):
                continue
            if k.startswith("encoder.") and k.endswith(".layer.weight"):
                sd["x_embed.weight"] = v
            elif k.startswith("y_encoder."):
                sd["y_embed." + k.split(".")[-1]] = v
            elif k.startswith("feature_positional_embedding_embeddings."):
                sd["col_embed." + k.split(".")[-1]] = v
            elif k.startswith("decoder_dict.standard."):
                i, p = k.split(".")[2:]
                sd[f"head.{i}.{p}"] = v
            elif k.startswith("transformer_encoder.layers."):
                i, rest = k.split(".")[2], ".".join(k.split(".")[3:])
                pre = f"blocks.{i}."
                if rest == "mlp.linear1.weight":
                    sd[pre + "mlp.0.weight"] = v
                elif rest == "mlp.linear2.weight":
                    sd[pre + "mlp.2.weight"] = v
                else:
                    name = "feat_attn" if "between_features" in rest else "item_attn"
                    if rest.endswith("_w_qkv"):
                        for w, mat in zip("qkv", split_qkv(v), strict=True):
                            sd[f"{pre}{name}.W{w}.weight"] = mat
                    else:
                        sd[f"{pre}{name}.Wo.weight"] = fold_w_out(v)
            else:
                raise KeyError(f"unexpected key {k}")
        self.load_state_dict(sd, strict=True)
        return self


def split_qkv(
    w_qkv: Float[Tensor, "3 H D E"],
) -> tuple[Float[Tensor, "E E"], Float[Tensor, "E E"], Float[Tensor, "E E"]]:
    """The fused official Q/K/V weight -> Wq, Wk, Wv in nn.Linear layout (out_features, in_features)."""
    wq, wk, wv = einops.rearrange(w_qkv, "three h d e -> three (h d) e")
    return wq, wk, wv


def fold_w_out(w_out: Float[Tensor, "H D E"]) -> Float[Tensor, "E E"]:
    """The official output projection -> Wo in nn.Linear layout (out_features=E, in_features=H*D)."""
    return einops.rearrange(w_out, "h d e -> e (h d)")


def count_params(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters())
