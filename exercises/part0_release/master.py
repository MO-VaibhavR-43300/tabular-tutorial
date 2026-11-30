# %% [markdown]
# # Part 0 - The release: what is in the TabPFN v2 checkpoint?
#
# > Part 0 of 5. Time: about 30 minutes. Needs nothing but PyTorch.
#
# Before rebuilding a model it is worth knowing exactly what you are rebuilding it *from*. Prior Labs
# released TabPFN v2 (the model of the Nature paper, Hollmann et al. 2025) as **a checkpoint plus inference code**.
# They did **not** release the synthetic-data generator (the "prior") or the pretraining loop. So the rest of this course has
# the following shape:
#
# | Part | You rebuild | Released? | How you know you got it right |
# |---|---|---|---|
# | 1 | the network | code + weights | your logits equal the official ones to 1e-9 |
# | 2 | the prior | **no** | property tests (it is random) |
# | 3 | the pretraining loop | **no** | a PFN matches an exactly computable Bayesian posterior |
# | 4 | the inference ensemble | code | log-loss close to the official ensemble |
# | 5 | the regression head | code + weights | exact match with the official bar distribution |
#
# ## Learning objectives
#
# - read a checkpoint: what a state dict and a config are, and what every tensor is for;
# - derive the parameter count of the whole model **from the config alone**, so you can predict the size of any variant;
# - run the official `TabPFNClassifier` as the baseline everything else is compared with;
# - see one table from our rebuilt prior, to know what the network was trained on.
#
# ## How the exercises work
#
# Stubs have fixed signatures; each is followed by a test cell that prints a green check or raises an `AssertionError`
# saying what is wrong. Work in this order: **run the test cell, read the error, think, and only then open the hints** (the last hint of an exercise is nearly the answer). Hints are collapsed in `exercises.ipynb`, and written out under each exercise in `exercises.py`.
# Shape letters: `E` embedding size, `H` heads, `F` features per group.

# %%
import os
import random
import urllib.request

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

import tests   # tests.py also puts exercises/ on sys.path, which is what makes `import utils` work
import utils

SEED = 0
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

# %% [markdown]
# ## 0.1 Get the weights and look inside (given)
#
# Hugging Face may be unreachable on some networks, so we use the public Google Cloud mirror that the `tabpfn` package itself falls
# back to. These are the original v2 release checkpoints (the Nature paper's model). The weights are **not redistributed with this
# repository**; they are under Prior Labs' model licence.
#
# A checkpoint is a plain dict: `{"state_dict": the tensors, "config": the hyperparameters used for training, ...}`.

# %%
MIRROR = "https://storage.googleapis.com/tabpfn-v2-model-files/05152025"
utils.WEIGHTS_DIR.mkdir(exist_ok=True)
for name in ["tabpfn-v2-classifier.ckpt", "tabpfn-v2-regressor.ckpt"]:
    path = utils.WEIGHTS_DIR / name
    if not path.exists():
        print("downloading", name)
        urllib.request.urlretrieve(f"{MIRROR}/{name}", path)
    print(f"{name}: {path.stat().st_size / 1e6:.1f} MB")

ck = utils.load_ckpt()
cfg = ck["config"]
print("\ncheckpoint keys:", list(ck))
for k in ["nlayers", "emsize", "nhead", "nhid_factor", "features_per_group", "max_num_classes", "seq_len",
          "max_num_features", "batch_size", "multiquery_item_attention_for_test_set", "normalize_x"]:
    print(f"  {k:40s} {cfg.get(k)}")

# %% [markdown]
# Reading the config: 12 blocks of width 192 with 6 heads of 32 dims; the MLP hidden size is `nhid_factor * emsize = 768`; two raw features share one token
# (`features_per_group = 2`); the head has `max_num_classes = 10` outputs, hence the 10-class limit.
# `seq_len` and `batch_size` are *training-time* shapes, and may describe only the last training stage.
#
# Now every tensor of block 0 (blocks 1-11 are identical in shape) and everything outside the blocks:

# %%
sd = ck["state_dict"]
for k, v in sd.items():
    if ".layers." in k and ".layers.0." not in k:
        continue
    print(f"  {k:68s} {str(tuple(v.shape)):>18s} {v.numel():>9,}")
n_ckpt = sum(v.numel() for v in sd.values())
print(f"  {'TOTAL':68s} {'':>18s} {n_ckpt:>9,}")

# %% [markdown]
# Things to notice in that listing (they matter for 0.2):
#
# - `_w_qkv` has shape `(3, 6, 32, 192)`: Q, K, V stacked, 6 heads of 32. `_w_out` is `(6, 32, 192)`. Neither attention has biases.
# - The MLP (`mlp.linear1`, `mlp.linear2`) has **no biases**, and there are **no LayerNorm tensors at all**: TabPFN's LayerNorms have no learnable scale or shift.
# - Biases exist only in the label encoder (`y_encoder`), the column-identity layer (`feature_positional_embedding_embeddings`) and the output head (`decoder_dict`).
# - `encoder.5.layer.weight` is `(192, 4)`: input is `[feature_a, feature_b, nan_flag_a, nan_flag_b]`.
# - Because everything is a weight matrix applied identically at every row and column, the parameter count does not depend on table size.

# %% [markdown]
# ## 0.2 Count the parameters from the config alone
#
# > ##### Difficulty: 🔴🔴⚪⚪⚪
# > ##### Importance: 🔵🔵🔵⚪⚪
# >
# > You should spend up to ~10 minutes on this exercise.
#
# A good test of whether you understand an architecture is whether you can predict its size without building it. Write two functions:
#
# - `params_per_block(E, nhid_factor)`: parameters in one block. Per block, count the four projection matrices of each of the **two** attentions
#   (feature attention and item attention) and the two MLP matrices. Remember there are no biases and no LayerNorm weights in a block.
# - `total_params(cfg)`: the whole model, given the checkpoint `config` dict (keys `emsize`, `nlayers`, `nhid_factor`, `features_per_group`,
#   `max_num_classes`). Add the pieces outside the blocks: `x_embed` (input `2F`, no bias), `y_embed` (input 2, **with** bias), the column-identity
#   layer `col_embed` (input `E // 4`, with bias) and the head (`E -> nhid_factor*E -> max_num_classes`, both layers **with** bias).
#
# *Why you would do this in practice:* parameter count sets memory, and the split tells you where capacity lives. The test compares with the
# real checkpoint: if you forget the biases of the head, you are off by exactly 778 parameters.

# %%
def params_per_block(E, nhid_factor):
    """Parameters in one block (no biases, no LayerNorm weights)."""
    # EXERCISE
    # TODO: 2 attentions x 4 projections of E x E, plus the 2 MLP matrices E x (nhid_factor*E)
    raise NotImplementedError("0.2: implement params_per_block")
    # SOLUTION
    return 2 * 4 * E * E + 2 * E * (nhid_factor * E)
    # END


def total_params(cfg):
    """Total parameters of the classifier, from the config dict only."""
    E, F, L = cfg["emsize"], cfg["features_per_group"], cfg["nlayers"]
    h, n_out = cfg["nhid_factor"] * E, cfg["max_num_classes"]
    # EXERCISE
    # TODO: blocks + x_embed + y_embed + col_embed + head (remember which of them have biases)
    raise NotImplementedError("0.2: implement total_params")
    # SOLUTION
    x_embed = 2 * F * E
    y_embed = 2 * E + E
    col_embed = (E // 4) * E + E
    head = (E * h + h) + (h * n_out + n_out)
    return L * params_per_block(E, cfg["nhid_factor"]) + x_embed + y_embed + col_embed + head
    # END


tests.test_params_per_block(params_per_block)
tests.test_total_params(total_params)

# %% [markdown]
# HINT
# One attention has `Wq, Wk, Wv, Wo`: four `E x E` matrices. A block has two attentions. The MLP has `E x (nhid_factor*E)` and `(nhid_factor*E) x E`.

# %% [markdown]
# HINT
# Outside the blocks: `x_embed = 2F*E` (no bias), `y_embed = 2*E + E`, `col_embed = (E//4)*E + E`, and the head is two `Linear` layers with biases:
# `E*h + h` and `h*n_out + n_out` where `h = nhid_factor*E`.

# %%
print(f"parameters of the released classifier, from the config alone: {total_params(cfg):,}   (checkpoint tensors: {n_ckpt:,})")
print(f"  one block: {params_per_block(cfg['emsize'], cfg['nhid_factor']):,}   x {cfg['nlayers']} blocks = "
      f"{100 * cfg['nlayers'] * params_per_block(cfg['emsize'], cfg['nhid_factor']) / total_params(cfg):.1f}% of the model")

# %% [markdown]
# That number (7,244,554) is the one Part 1 builds a model to match, and the split (almost everything in the blocks) is what
# you will see again in Part 1's payoff section. For scale: the model you will pretrain in Part 3 has `emsize=96, nlayers=6`; plug that config into your function
# and you can predict its size (about 0.93M) before training it.
#
# ## 0.3 The baseline: the official `TabPFNClassifier` (given)
#
# This is how everyone uses TabPFN: `fit` just *stores* the training table (no gradient steps), `predict` runs the forward pass(es).
# Split: breast cancer, **70/30, stratified**, `random_state=0`.

# %%
from tabpfn import TabPFNClassifier

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
X, y = load_breast_cancer(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
print(f"X {X.shape} {X.dtype}; train {Xtr.shape}, test {Xte.shape}; 70/30 split, stratified; class balance {np.bincount(y) / len(y)}")
clf = TabPFNClassifier(model_path=str(utils.CLF_CKPT), device="cpu", random_state=SEED)
clf.fit(Xtr, ytr)
print(f"official TabPFNClassifier on breast_cancer: accuracy {clf.score(Xte, yte):.3f}  (no training happened)")

# %% [markdown]
# ## 0.4 One dataset from the prior (given)
#
# The model above was pretrained on ~130M tables that *no human ever saw*: they were drawn from a prior (random causal graphs pushed through random functions).
# That generator was not released. In Part 2 you rebuild it. Here is one table from the reference version in `tfs/prior.py`, so you know what you are building toward: first two features, colour = class.

# %%
from tfs import prior as P

rng = np.random.default_rng(SEED)
D = P.sample_dataset(rng, n_rows=400, n_features=2, task="classification", n_classes=3)
print(f"X {D['X'].shape} {D['X'].dtype}, y {D['y'].shape} classes {np.unique(D['y'])}, graph with {len(D['trace']['parents'])} nodes, "
      f"edge kinds {sorted(set(v.split('[')[0] for v in D['trace']['edge_kinds'].values()))}")
os.makedirs("figures", exist_ok=True)
fig, ax = plt.subplots(figsize=(5, 4))
sc = ax.scatter(D["X"][:, 0], D["X"][:, 1], c=D["y"], s=8, cmap="viridis")
ax.set_xlabel("feature 0 (standardised units)"); ax.set_ylabel("feature 1 (standardised units)")
ax.set_title("One synthetic dataset from the prior (colour = class)"); fig.colorbar(sc, label="class id")
fig.tight_layout(); fig.savefig("figures/0_4_prior_sample.png", dpi=120); plt.show()

# %% [markdown]
# Next: Part 1 rebuilds the network these weights belong to.
