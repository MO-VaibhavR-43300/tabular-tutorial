# %% [markdown]
# # Lesson 00 — Get the released TabPFN v2 (Nature) model and look inside it
#
# What Prior Labs released (github.com/PriorLabs/TabPFN, Apache-2.0 code + model licence):
#   * architecture + inference code      -> external/TabPFN/src/tabpfn/architectures/tabpfn_v2.py
#   * pretrained weights (classifier, regressor)
# What they did NOT release: the prior (synthetic data generator) and the training loop.
# Lessons 01 and 03 rebuild those.
#
# Weights: Hugging Face (Prior-Labs/TabPFN-v2-clf / -reg) may be unreachable on some networks,
# so we use the official public mirror that the tabpfn package itself falls back to
# (FALLBACK_S3_BASE_URL in src/tabpfn/model_loading.py):
#   https://storage.googleapis.com/tabpfn-v2-model-files/05152025/tabpfn-v2-classifier.ckpt
#   https://storage.googleapis.com/tabpfn-v2-model-files/05152025/tabpfn-v2-regressor.ckpt
# These are the original v2 release checkpoints (the Nature paper's model).
#
# Run:  .venv/bin/python lesson_00_get_and_inspect_release.py

# %%
import urllib.request
from pathlib import Path

import torch

MIRROR = "https://storage.googleapis.com/tabpfn-v2-model-files/05152025"
W = Path("weights"); W.mkdir(exist_ok=True)
for name in ["tabpfn-v2-classifier.ckpt", "tabpfn-v2-regressor.ckpt"]:
    if not (W / name).exists():
        print("downloading", name)
        urllib.request.urlretrieve(f"{MIRROR}/{name}", W / name)
    print(f"{name}: {(W / name).stat().st_size / 1e6:.1f} MB")

# %% [markdown]
# ## A checkpoint is just a dict: {"state_dict": weights, "config": hyperparameters}

# %%
ck = torch.load(W / "tabpfn-v2-classifier.ckpt", map_location="cpu", weights_only=False)
cfg = ck["config"]
print("\nkeys:", list(ck))
important = ["nlayers", "emsize", "nhead", "nhid_factor", "features_per_group", "max_num_classes",
             "dropout", "seq_len", "max_num_features", "batch_size", "feature_positional_embedding",
             "multiquery_item_attention_for_test_set", "nan_handling_enabled", "normalize_x"]
for k in important:
    print(f"  {k:40s} {cfg.get(k)}")
print("""
Reading the config:
  nlayers=12, emsize=192, nhead=6           -> 12 blocks, 192-wide tokens, 6 heads of 32 dims
  nhid_factor=4                             -> MLP hidden size 4 x 192 = 768
  features_per_group=2                      -> two raw features share one token
  max_num_classes=10                        -> the head has 10 outputs (hence the 10-class limit)
  multiquery_item_attention_for_test_set    -> test rows read a single shared K/V head
  seq_len / batch_size                      -> pretraining shapes (rows per dataset, datasets per step)
""")

# %% [markdown]
# ## Every tensor in the checkpoint (block 0 shown; blocks 1-11 are identical in shape)

# %%
sd = ck["state_dict"]
for k, v in sd.items():
    if ".layers." in k and ".layers.0." not in k:
        continue
    print(f"  {k:68s} {str(tuple(v.shape)):>18s} {v.numel():>9,}")
total = sum(v.numel() for v in sd.values())
print(f"  {'TOTAL':68s} {'':>18s} {total:>9,}")
print("""
Notes:
  * _w_qkv (3, 6, 32, 192): Q, K and V projections stacked; 6 heads x 32 dims each.
  * no LayerNorm weights: TabPFN's LayerNorms have no learnable scale/shift.
  * no biases inside the blocks; biases only in the label encoder and output head.
  * encoder.5.layer (192, 4): input = [feature_a, feature_b, nan_flag_a, nan_flag_b].
  * feature_positional_embedding_embeddings (192, 48): maps a fixed random 48-d vector per
    column to a 192-d "column identity" added to that column's tokens.
""")

reg = torch.load(W / "tabpfn-v2-regressor.ckpt", map_location="cpu", weights_only=False)
print(f"regressor: {sum(v.numel() for v in reg['state_dict'].values()):,} params; "
      f"head outputs {reg['state_dict']['decoder_dict.standard.2.weight'].shape[0]} buckets "
      f"(lesson 05)")

# %% [markdown]
# ## Use it the normal way (official package) — the baseline we will rebuild

# %%
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from tabpfn import TabPFNClassifier

X, y = load_breast_cancer(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0)
clf = TabPFNClassifier(model_path=str(W / "tabpfn-v2-classifier.ckpt"), device="cpu", random_state=0)
clf.fit(Xtr, ytr)      # "fit" = store the training table; no gradient steps
print(f"\nofficial TabPFNClassifier on breast_cancer: accuracy {clf.score(Xte, yte):.3f}")
