"""
Export real numbers from the models for the interactive visual guide (visual/index.html).

Run:  .venv/bin/python -m tfs.export_visual_data      -> visual/data.json
"""

import itertools
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from tfs.bar_distribution import BarDistribution
from tfs.model import Config, TabPFNFromScratch, encode_features, encode_targets

torch.set_grad_enabled(False)
out = {}

# ---------------------------------------------------------------- classifier internals
ck = torch.load("weights/tabpfn-v2-classifier.ckpt", map_location="cpu", weights_only=False)
net = TabPFNFromScratch(Config()).load_official_checkpoint(ck["state_dict"]).eval()

X, Y = load_breast_cancer(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X, Y, train_size=400, random_state=0, stratify=Y)
N = len(ytr)
x = torch.tensor(np.concatenate([Xtr, Xte]), dtype=torch.float32)[:, None]
y = torch.tensor(ytr, dtype=torch.float32)[:, None]
R = x.shape[0]

xe = encode_features(x, N, 2)
G = xe.shape[2]
h = net.x_embed(xe).transpose(0, 1) + net.column_identity(G, "cpu", torch.float32)
h = torch.cat([h, net.y_embed(encode_targets(y, R, True)).transpose(0, 1)[:, :, None]], 2)

layer_acc, layer_conf = [], []
attn_last = None
for i, blk in enumerate(net.blocks):
    if i == len(net.blocks) - 1:
        # capture item attention of the label column in the last block (test rows -> train rows)
        B_, R_, C_, E_ = h.shape
        hh = blk.ln1(h.reshape(R_, C_, E_) + blk.feat_attn(h.reshape(R_, C_, E_)))
        col = hh[:, -1]
        att = blk.item_attn
        q = att.split(att.Wq(col))[N:]  # (M, H, D)
        k = att.split(att.Wk(col))[:N, 0]  # (N, D) shared head 0
        w = torch.einsum("mhd,nd->mhn", q, k) / np.sqrt(att.D)
        attn_last = w.softmax(-1).mean(1).numpy()  # average over the 6 query heads
    h = blk(h, N)
    p = (net.head(h[0, N:, -1])[:, :2] / 0.9).softmax(-1).numpy()
    layer_acc.append(float((p.argmax(1) == yte).mean()))
    layer_conf.append(float(p.max(1).mean()))
probs = p[:, 1]

pca = PCA(2).fit(StandardScaler().fit_transform(Xtr))
sc = StandardScaler().fit(Xtr)
Ztr, Zte = pca.transform(sc.transform(Xtr)), pca.transform(sc.transform(Xte))
TOPK = 25
top = np.argsort(-attn_last, 1)[:, :TOPK]
out["attention"] = dict(
    dataset="breast_cancer (sklearn): 400 train rows, 169 test rows, 30 features, 2-D PCA view",
    train=[[round(float(a), 3), round(float(b), 3), int(c)] for (a, b), c in zip(Ztr, ytr, strict=True)],
    test=[
        [round(float(a), 3), round(float(b), 3), int(c), round(float(pp), 3)]
        for (a, b), c, pp in zip(Zte, yte, probs, strict=True)
    ],
    top_idx=top.tolist(),
    top_w=np.round(np.take_along_axis(attn_last, top, 1), 4).tolist(),
    same_label_mass=float(((ytr[None] == yte[:, None]) * attn_last).sum(1).mean()),
)
out["layer_lens"] = dict(acc=layer_acc, conf=layer_conf, base_rate=float(max(yte.mean(), 1 - yte.mean())))
out["shapes"] = dict(R=R, N=N, M=R - N, C=X.shape[1], G=G, E=192, H=6, D=32)

# parameter budget
groups = {
    "Feature encoder": 768,
    "Label encoder": 576,
    "Column identity": 9408,
    "Feature attention ×12": 0,
    "Item attention ×12": 0,
    "MLPs ×12": 0,
    "Output head": 0,
}
for n_, p_ in net.named_parameters():
    if "feat_attn" in n_:
        groups["Feature attention ×12"] += p_.numel()
    elif "item_attn" in n_:
        groups["Item attention ×12"] += p_.numel()
    elif ".mlp." in n_:
        groups["MLPs ×12"] += p_.numel()
    elif n_.startswith("head"):
        groups["Output head"] += p_.numel()
out["params"] = groups

# ---------------------------------------------------------------- regressor densities
ckr = torch.load("weights/tabpfn-v2-regressor.ckpt", map_location="cpu", weights_only=False)
reg = TabPFNFromScratch(Config(n_out=5000, is_classification=False)).load_official_checkpoint(ckr["state_dict"]).eval()
bd = BarDistribution(ckr["state_dict"]["criterion.borders"])
rng = np.random.default_rng(0)
xs = rng.uniform(-3, 3, 400)
ys = np.sign(rng.random(400) - 0.5) * np.sin(2 * xs) * 2 + rng.normal(0, 0.15, 400)
xq = np.round(np.linspace(-3, 3, 25), 2)
mu, sd = ys.mean(), ys.std()
lg = reg(
    torch.tensor(np.concatenate([xs, xq]), dtype=torch.float32)[:, None, None],
    torch.tensor((ys - mu) / sd, dtype=torch.float32)[:, None],
)[:, 0]
grid = np.linspace(-3.2, 3.2, 161)
dens = []
for i in range(len(xq)):
    gx, gd = bd.density_curve(lg[i])
    gx, gd = gx.numpy() * sd + mu, gd.numpy() / sd
    # average the fine 5000-bucket density into the display grid
    edges = np.concatenate([[grid[0] - 0.02], (grid[1:] + grid[:-1]) / 2, [grid[-1] + 0.02]])
    vals = [
        float(gd[(gx >= a) & (gx < b)].mean()) if ((gx >= a) & (gx < b)).any() else 0.0
        for a, b in itertools.pairwise(edges)
    ]
    dens.append([round(v, 3) for v in vals])
out["regression"] = dict(
    train=[[round(float(a), 3), round(float(b), 3)] for a, b in zip(xs, ys, strict=True)],
    xq=xq.tolist(),
    grid=np.round(grid, 3).tolist(),
    density=dens,
    mean=[round(float(v), 3) for v in (bd.mean(lg).numpy() * sd + mu)],
)

# ---------------------------------------------------------------- results from the lessons
out["training"] = dict(
    steps=[300, 600, 900, 1200, 1500, 1800, 2100, 2400, 2700, 3000],
    loss=[1.6394, 1.4120, 1.3478, 1.3279, 1.2924, 1.2751, 1.2779, 1.2468, 1.2415, 1.2436],
    iris=[0.67, 0.89, 0.84, 0.93, 0.89, 0.96, 0.96, 0.98, 0.89, 0.89],
    wine=[0.63, 0.59, 0.74, 0.70, 0.78, 0.80, 0.81, 0.80, 0.85, 0.85],
    breast_cancer=[0.91, 0.89, 0.88, 0.89, 0.88, 0.87, 0.89, 0.89, 0.89, 0.89],
    released=dict(iris=1.0, wine=1.0, breast_cancer=0.959),
)
out["bayes"] = dict(
    n=[3, 5, 10, 20, 35], pfn=[0.100, 0.085, 0.061, 0.035, 0.032], mle=[0.282, 0.256, 0.173, 0.086, 0.052]
)
out["ensemble"] = [
    ["iris", 1.000, 0.019, 1.000, 0.022, 1.000, 0.032, 1.000, 0.023],
    ["wine", 1.000, 0.008, 1.000, 0.010, 1.000, 0.015, 1.000, 0.010],
    ["breast_cancer", 0.959, 0.092, 0.965, 0.099, 0.965, 0.107, 0.965, 0.098],
    ["digits (900)", 0.967, 0.143, 0.981, 0.082, 0.967, 0.094, 0.981, 0.084],
    ["synthetic_messy", 0.828, 0.515, 0.828, 0.493, 0.800, 0.531, 0.833, 0.487],
]

Path("visual").mkdir(exist_ok=True)
Path("visual/data.json").write_text(json.dumps(out, separators=(",", ":")))
print("wrote visual/data.json", Path("visual/data.json").stat().st_size // 1024, "KB")
print("layer acc", np.round(layer_acc, 3), "same-label mass", round(out["attention"]["same_label_mass"], 3))
