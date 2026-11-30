# %% [markdown]
# # Lesson 02 — The TabPFN v2 architecture, from scratch, checked against the real weights
#
# Our implementation lives in `tfs/model.py` (read it side by side with this lesson).
# Here we:
#   1. load the released Nature checkpoint into OUR model,
#   2. load the same checkpoint into Prior Labs' OFFICIAL model,
#   3. feed both the same table and check the outputs match to float precision,
#   4. look inside: which tensors exist, what each block does to the representation,
#   5. make real predictions with our model alone.
#
# Run:  .venv/bin/python lesson_02_architecture_from_scratch.py

# %%
import time

import numpy as np
import torch
from sklearn.datasets import load_breast_cancer, load_wine
from sklearn.model_selection import train_test_split

from tfs.model import Config, TabPFNFromScratch, count_params

torch.manual_seed(0)
torch.set_grad_enabled(False)
CKPT = "weights/tabpfn-v2-classifier.ckpt"
ck = torch.load(CKPT, map_location="cpu", weights_only=False)
cfg_official = ck["config"]

# %% [markdown]
# ## 1. Build our model with the checkpoint's own hyperparameters

# %%
cfg = Config(emsize=cfg_official["emsize"], nlayers=cfg_official["nlayers"],
             nhead=cfg_official["nhead"], features_per_group=cfg_official["features_per_group"],
             n_out=cfg_official["max_num_classes"], is_classification=True)
ours = TabPFNFromScratch(cfg).load_official_checkpoint(ck["state_dict"]).eval()
print(f"our model: {count_params(ours):,} parameters  (checkpoint: "
      f"{sum(v.numel() for v in ck['state_dict'].values()):,})")

# %% [markdown]
# ## 2. The official model, built the way TabPFNClassifier builds it

# %%
from tabpfn.architectures import tabpfn_v2 as official_mod

off_cfg, _ = official_mod.parse_config(cfg_official)
official = official_mod.get_architecture(off_cfg)
official.load_state_dict(ck["state_dict"])
official.eval()

# %% [markdown]
# ## 3. Same input -> same output?
# We test awkward cases on purpose: an odd number of columns (padding), a constant column,
# NaNs and an inf, and a batch of 2 datasets.

# %%
def make_test_table(R=300, N=200, C=7, B=2, n_classes=3):
    x = torch.randn(R, B, C)
    x[:, :, min(3, C - 1)] = 1.0                        # constant column -> must be dropped
    x[torch.rand(R, B, C) < 0.05] = float("nan")
    x[5, 0, 0] = float("inf")
    w = torch.randn(C)
    y = (torch.nan_to_num(x[:N]) @ w)
    y = torch.bucketize(y, torch.quantile(y.flatten(), torch.linspace(0, 1, n_classes + 1)[1:-1])).float()
    return x, y

# Compare in float64 so that any difference left is a LOGIC difference, not rounding.
ours64, official64 = ours.double(), official.double()
for trial, (C, B) in enumerate([(7, 2), (4, 1), (1, 1), (20, 3)]):
    x, y = make_test_table(C=C, B=B)
    a = ours64(x.double(), y.double())
    b = official64(x.double(), y.double())
    print(f"case {trial}: C={C:>2} B={B}  out {tuple(a.shape)}  max|ours - official| = "
          f"{(a - b).abs().max().item():.1e}   (logits are of size ~{b.abs().max().item():.0f})")
    assert torch.allclose(a, b, atol=1e-9), "mismatch!"
ours, official = ours.float(), official.float()
print("=> our from-scratch model reproduces the official forward pass exactly.\n")

# %% [markdown]
# ## 4. Look inside
# ### 4a. Parameter budget per component

# %%
groups = {}
for name, p in ours.named_parameters():
    key = name.split(".")[0] if not name.startswith("blocks") else "blocks." + name.split(".")[2]
    groups[key] = groups.get(key, 0) + p.numel()
for k, v in groups.items():
    print(f"  {k:12s} {v:>10,}")
per_block = sum(p.numel() for p in ours.blocks[0].parameters())
print(f"  one block = {per_block:,} params = 4 attn matrices x 2 attentions (8 x 192^2) "
      f"+ MLP (2 x 192 x 768)  -> {8*192**2 + 2*192*768:,}")

# %% [markdown]
# ### 4b. Watch one dataset flow through the 12 blocks
# We track how the test rows' label-token changes per layer and what the head would
# predict if we stopped early ("logit lens"). Accuracy should mostly rise with depth.

# %%
X, Y = load_breast_cancer(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X, Y, train_size=400, random_state=0, stratify=Y)
x = torch.tensor(np.concatenate([Xtr, Xte]), dtype=torch.float32)[:, None]   # (R, 1, C)
y = torch.tensor(ytr, dtype=torch.float32)[:, None]
N = len(ytr)

from tfs.model import encode_features, encode_targets
xe, G = encode_features(x, N, 2)
h = ours.x_embed(xe).reshape(x.shape[0], 1, G, -1).transpose(0, 1) + ours.column_identity(G, "cpu", torch.float32)
h = torch.cat([h, ours.y_embed(encode_targets(y, x.shape[0], True)).transpose(0, 1)[:, :, None]], 2)
print(f"token grid: {tuple(h.shape)} = (datasets, rows, {G} feature-groups + 1 label, width)")
for i, blk in enumerate(ours.blocks):
    h = blk(h, N)
    pred = ours.head(h[0, N:, -1])[:, :2].argmax(-1).numpy()
    print(f"  after block {i+1:>2}: test accuracy if we decoded here = {(pred == yte).mean():.3f}")

# %% [markdown]
# ### 4c. Which training rows does a test row look at?
# Average the item-attention weights of the LAST block over heads, for the label column.

# %%
blk = ours.blocks[-1]
# recompute the input to the last block (= output of block 11)
h = torch.cat([ours.x_embed(xe).reshape(x.shape[0], 1, G, -1).transpose(0, 1)
               + ours.column_identity(G, "cpu", torch.float32),
               ours.y_embed(encode_targets(y, x.shape[0], True)).transpose(0, 1)[:, :, None]], 2)
for b_ in ours.blocks[:-1]:
    h = b_(h, N)
B_, R_, C_, E_ = h.shape
hh = blk.ln1(h.reshape(R_, C_, E_) + blk.feat_attn(h.reshape(R_, C_, E_))).reshape(1, R_, C_, E_)
col = hh[0, :, -1]                                  # label column, all rows (R, E)
att = blk.item_attn
q = att.split(att.Wq(col))[N:, 0]                   # test queries, head 0: (M, D)
k = att.split(att.Wk(col))[:N, 0]                   # train keys, head 0:  (N, D)
w = (q @ k.T / np.sqrt(att.D)).softmax(-1)          # (M, N)
same = (ytr[None, :] == yte[:, None])
print(f"attention mass on train rows WITH THE SAME LABEL: {(w.numpy() * same).sum(1).mean():.3f} "
      f"(base rate {same.mean():.3f})")
nearest = np.linalg.norm((Xte[:, None] - Xtr[None]) / Xtr.std(0), axis=-1).argsort(1)[:, :10]
top = w.numpy().argsort(1)[:, ::-1][:, :10]
overlap = np.mean([len(set(a_) & set(b_)) / 10 for a_, b_ in zip(nearest, top)])
print(f"overlap between top-10 attended rows and 10 nearest neighbours: {overlap:.2f} "
      f"(random would be {10/N:.3f})")

# %% [markdown]
# ## 5. Predict with our model alone (no TabPFN package involved)
# A single forward pass, raw features, no ensembling. Lesson 04 adds the inference tricks
# (preprocessing ensembles, temperature) that TabPFNClassifier puts around this network.

# %%
def predict_proba(model, Xtr, ytr, Xte, n_classes):
    x = torch.tensor(np.concatenate([Xtr, Xte]), dtype=torch.float32)[:, None]
    y = torch.tensor(ytr, dtype=torch.float32)[:, None]
    logits = model(x, y)[:, 0, :n_classes]
    return (logits / 0.9).softmax(-1).numpy()     # 0.9 = v2's default softmax temperature

for name, loader in [("breast_cancer", load_breast_cancer), ("wine", load_wine)]:
    X, Y = loader(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, Y, test_size=0.3, random_state=1, stratify=Y)
    t = time.time()
    p = predict_proba(ours, Xtr, ytr, Xte, len(np.unique(Y)))
    print(f"{name:14s} accuracy {np.mean(p.argmax(1) == yte):.3f}   ({time.time()-t:.2f}s, "
          f"{len(ytr)} train rows, {X.shape[1]} features, no gradient steps)")
