"""
TabPFN v2 (Nature 2025) architecture, written from scratch for learning.

Every line here is our own code, written to match the released checkpoint exactly.
Lesson 02 loads the official weights into this model and checks that our output is
numerically identical to Prior Labs' implementation (src/tabpfn/architectures/tabpfn_v2.py).

Shape letters used in variable names (same convention as the official code):
    R = rows (train + test)       N = train rows ("context")     M = test rows
    B = batch of datasets         C = feature columns            G = feature groups
    F = features per group (2)    E = embedding size (192)       H = heads (6), D = head dim (32)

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

import torch
import torch.nn.functional as Fn
from torch import nn

NAN_INDICATOR, POS_INF_INDICATOR, NEG_INF_INDICATOR = -2.0, 2.0, 4.0


@dataclass
class Config:
    emsize: int = 192          # E: width of every token
    nlayers: int = 12          # number of blocks
    nhead: int = 6             # attention heads (head dim = 192 / 6 = 32)
    features_per_group: int = 2  # two raw features share one token
    n_out: int = 10            # 10 classes (classifier) or 5000 buckets (regressor)
    is_classification: bool = True
    column_embedding_seed: int = 0  # v2 uses torch.randn with seed 0


# =====================================================================================
# 1. Input encoding — turning a raw table into tokens
# =====================================================================================
def nan_inf_indicator(x):
    """Extra channel telling the model which cells were NaN / +inf / -inf (else 0)."""
    return (torch.isnan(x) * NAN_INDICATOR
            + (torch.isinf(x) & (x > 0)) * POS_INF_INDICATOR
            + (torch.isinf(x) & (x < 0)) * NEG_INF_INDICATOR).to(x.dtype)


def nonconstant_mask(x_RSF):
    """True where a column is NOT constant over all rows (train + test)."""
    return (x_RSF[1:] == x_RSF[0]).sum(0) != (x_RSF.shape[0] - 1)


def mean_over_finite_train(x, n_train):
    """Per-column mean of the finite training values (used to impute NaN/inf)."""
    xt = x[:n_train]
    ok = torch.isfinite(xt)
    return torch.where(ok, xt, 0).sum(0) / ok.sum(0).clamp(min=1)


def encode_features(x_RBC, n_train, F):
    """
    Raw table -> per-group numeric vectors of length 2F (values + NaN flags).

    Steps (all statistics from TRAIN rows except where noted):
      a) pad the column count to a multiple of F and cut columns into groups of F
      b) inside each group drop constant columns (checked over ALL rows), shift the rest left
      c) record NaN/inf flags, then impute NaN/inf with the train mean
      d) standardise with train mean / std (std uses N-1; std 0 -> 1)
      e) rescale each group by sqrt(F / #non-constant) so half-empty groups keep unit variance
    Returns x of shape (R, B*G, 2F) and G.
    """
    R, B, C = x_RBC.shape
    x = Fn.pad(x_RBC, (0, -C % F))                         # a) pad with zero columns
    G = x.shape[-1] // F
    x = x.reshape(R, B * G, F)

    keep = nonconstant_mask(x)                              # b) (B*G, F)
    order = torch.argsort((~keep).to(torch.int8), dim=-1, stable=True)  # non-constant first
    x = torch.gather(x, 2, order[None].expand_as(x))
    n_keep = keep.sum(-1, keepdim=True)                                 # (B*G, 1)
    slot_used = torch.arange(F, device=x.device) < n_keep                                # first n_keep slots
    x = torch.where(slot_used[None], x, torch.zeros_like(x))

    flags = nan_inf_indicator(x)                            # c)
    mu = mean_over_finite_train(x, n_train)
    x = torch.where(torch.isfinite(x), x, mu.expand_as(x))

    m = x[:n_train].mean(0)                                 # d)
    s = x[:n_train].std(0, correction=1) if n_train > 1 else torch.ones_like(m)
    s = torch.where(s == 0, torch.ones_like(s), s)
    x = (x - m) / (s + torch.finfo(s.dtype).eps)

    keep2 = nonconstant_mask(x)                             # e)
    used = keep2.sum(-1, keepdim=True).clamp(min=1)
    x = x * torch.sqrt(F / used)
    x = torch.where(keep2[None], x, torch.zeros_like(x))

    return torch.cat([x, flags], -1), G


def encode_targets(y_NB, R, is_classification):
    """
    y for train rows -> (R, B, 2) vectors [value, NaN flag]. Test rows are 'missing':
    they are padded with NaN, so the model sees flag = -2 and the train-mean value.
    For classification, labels are re-indexed to 0..K-1 by rank among train labels.
    """
    N, B = y_NB.shape
    pad = torch.full((R - N, B), float("nan"), dtype=y_NB.dtype, device=y_NB.device)
    y = torch.cat([y_NB, pad], 0)[..., None]
    flags = nan_inf_indicator(y)
    mu = mean_over_finite_train(y, N)
    y = torch.where(torch.isfinite(y), y, mu.expand_as(y))
    if is_classification:
        for b in range(B):
            u = torch.unique(y[:N, b])
            y[:, b] = (y[:, b, :, None] > u).sum(-1).to(y.dtype)
    return torch.cat([y, flags], -1)


# =====================================================================================
# 2. Attention — written out by hand
# =====================================================================================
class MultiHeadAttention(nn.Module):
    """Plain multi-head attention, no biases (as in TabPFN)."""

    def __init__(self, E, H):
        super().__init__()
        self.H, self.D = H, E // H
        self.Wq = nn.Linear(E, E, bias=False)
        self.Wk = nn.Linear(E, E, bias=False)
        self.Wv = nn.Linear(E, E, bias=False)
        self.Wo = nn.Linear(E, E, bias=False)

    def attend(self, q, k, v):
        # q: (batch, Lq, H, D), k/v: (batch, Lk, Hk, D) with Hk in {H, 1}
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))           # -> (batch, H, L, D)
        k, v = k.expand(-1, self.H, -1, -1), v.expand(-1, self.H, -1, -1)
        scores = q @ k.transpose(-1, -2) / math.sqrt(self.D)       # (batch, H, Lq, Lk)
        out = scores.softmax(-1) @ v                               # (batch, H, Lq, D)
        return out.transpose(1, 2).flatten(2)                      # (batch, Lq, E)

    def split(self, t):
        return t.unflatten(-1, (self.H, self.D))


class FeatureAttention(MultiHeadAttention):
    """Step 1 of a block: within ONE row, every column-token attends to every other
    (including the label token). Rows are independent -> rows go into the batch dim."""

    def forward(self, x):                                  # x: (B*R, C, E)
        q, k, v = self.split(self.Wq(x)), self.split(self.Wk(x)), self.split(self.Wv(x))
        return self.Wo(self.attend(q, k, v))


class ItemAttention(MultiHeadAttention):
    """Step 2 of a block: within ONE column, rows attend to rows.

    The train/test rule is implemented without a mask matrix:
      * train rows (0..N-1) attend to all train rows (including themselves);
      * test rows (N..R-1) attend ONLY to train rows — never to themselves or other
        test rows — so each test prediction is independent of the other test rows,
        and the train K/V can be cached once and reused for any number of test rows.
      * v2 detail ("multi-query" for test rows): test queries use all 6 heads but all
        read the SAME single key/value head (head 0). Only 1/6 of K/V needs caching.
    """

    def forward(self, x, N):                               # x: (B*C, R, E)
        q = self.split(self.Wq(x))
        k, v = self.split(self.Wk(x[:, :N])), self.split(self.Wv(x[:, :N]))
        out_train = self.attend(q[:, :N], k, v)
        out_test = self.attend(q[:, N:], k[:, :, :1], v[:, :, :1])  # head 0 only
        return self.Wo(torch.cat([out_train, out_test], 1))


class Block(nn.Module):
    """One TabPFN layer: feature-attn -> item-attn -> MLP, each with residual + post-LN."""

    def __init__(self, E, H):
        super().__init__()
        self.feat_attn = FeatureAttention(E, H)
        self.item_attn = ItemAttention(E, H)
        self.mlp = nn.Sequential(nn.Linear(E, 4 * E, bias=False), nn.GELU(),
                                 nn.Linear(4 * E, E, bias=False))
        self.ln1, self.ln2, self.ln3 = (nn.LayerNorm(E, elementwise_affine=False) for _ in range(3))
        # Initialisation used by the official code: Xavier for q/k/v, ZERO for every
        # projection that writes back into the residual stream -> at step 0 each block
        # is just LayerNorm(x), and training "grows" the blocks from identity.
        for att in (self.feat_attn, self.item_attn):
            for W in (att.Wq, att.Wk, att.Wv):
                nn.init.xavier_uniform_(W.weight)
            nn.init.zeros_(att.Wo.weight)
        nn.init.zeros_(self.mlp[2].weight)

    def forward(self, x, N):                               # x: (B, R, C, E)
        B, R, C, E = x.shape
        h = x.reshape(B * R, C, E)
        x = self.ln1(h + self.feat_attn(h)).reshape(B, R, C, E)

        h = x.transpose(1, 2).reshape(B * C, R, E)
        x = self.ln2(h + self.item_attn(h, N)).reshape(B, C, R, E).transpose(1, 2)

        return self.ln3(x + self.mlp(x))


# =====================================================================================
# 3. The full model
# =====================================================================================
class TabPFNFromScratch(nn.Module):
    def __init__(self, cfg: Config = Config()):
        super().__init__()
        E, F = cfg.emsize, cfg.features_per_group
        self.cfg = cfg
        self.x_embed = nn.Linear(2 * F, E, bias=False)       # [F values, F nan-flags] -> E
        self.y_embed = nn.Linear(2, E)                       # [y value, nan-flag] -> E
        self.col_embed = nn.Linear(E // 4, E)                # random column identity -> E
        self.blocks = nn.ModuleList(Block(E, cfg.nhead) for _ in range(cfg.nlayers))
        self.head = nn.Sequential(nn.Linear(E, 4 * E), nn.GELU(), nn.Linear(4 * E, cfg.n_out))

    def column_identity(self, G, device, dtype):
        """Each feature group gets a random vector (fixed seed) so the model can tell
        apart two columns with identical values. Same seed at train and test time."""
        # (drawn on CPU then moved, so the vectors are the same on every device)
        g = torch.Generator().manual_seed(self.cfg.column_embedding_seed)
        r = torch.randn((G, self.cfg.emsize // 4), generator=g, dtype=dtype).to(device)
        return self.col_embed(r)                             # (G, E)

    def forward(self, x_RBC, y_NB):
        """
        x_RBC: (R, B, C) all rows, train first then test.  y_NB: (N, B) train labels.
        Returns logits for test rows: (M, B, n_out).
        """
        R, B, C = x_RBC.shape
        N = y_NB.shape[0]
        xe, G = encode_features(x_RBC, N, self.cfg.features_per_group)   # (R, B*G, 2F)
        tok_x = self.x_embed(xe).reshape(R, B, G, -1).transpose(0, 1)    # (B, R, G, E)
        tok_x = tok_x + self.column_identity(G, x_RBC.device, tok_x.dtype)
        ye = encode_targets(y_NB, R, self.cfg.is_classification)         # (R, B, 2)
        tok_y = self.y_embed(ye).transpose(0, 1)[:, :, None]             # (B, R, 1, E)

        h = torch.cat([tok_x, tok_y], 2)                                 # (B, R, G+1, E)
        for blk in self.blocks:
            h = blk(h, N)
        return self.head(h[:, N:, -1]).transpose(0, 1)                   # (M, B, n_out)

    # ---------------------------------------------------------------------------------
    def load_official_checkpoint(self, state_dict):
        """Translate Prior Labs' key names (and fused tensor layout) into ours."""
        sd, H, D = {}, self.cfg.nhead, self.cfg.emsize // self.cfg.nhead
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
                    if rest.endswith("_w_qkv"):        # (3, H, D, E): q, k, v stacked
                        for j, w in enumerate("qkv"):
                            sd[f"{pre}{name}.W{w}.weight"] = v[j].reshape(H * D, -1)
                    else:                               # _w_out: (H, D, E) -> (E, H*D)
                        sd[f"{pre}{name}.Wo.weight"] = v.reshape(H * D, -1).T
            else:
                raise KeyError(f"unexpected key {k}")
        self.load_state_dict(sd, strict=True)
        return self


def count_params(model):
    return sum(p.numel() for p in model.parameters())
