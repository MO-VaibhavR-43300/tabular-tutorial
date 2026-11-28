# %% [markdown]
# # Lesson 03 — Pretraining a PFN from scratch
#
# Part A proves the central claim of the paper on a toy we can solve exactly:
#   training on "predict held-out labels of datasets drawn from a prior" makes the
#   network output the Bayesian posterior predictive  p(y* | x*, D_train).
#
#   Paper, eq. (1):  p(y* | x*, D) = ∫ p(y* | x*, φ) p(D | φ) p(φ) dφ  /  p(D)
#   PFN loss:        L(θ) = E_{D ~ prior} [ - log q_θ(y_test | x_test, D_train) ]
#   Minimising L(θ) ⇔ minimising expected KL( p(.|x*,D) || q_θ(.|x*,D) ).
#
# Part B pretrains a small TabPFN (same architecture as the real one, just smaller) on
# OUR SCM prior from lesson 01, then tests it on real datasets it has never seen.
#
# Run:  .venv/bin/python lesson_03_pretraining_from_scratch.py [stepsA] [stepsB]
#       defaults 1500 / 3000  (≈ 3 + 10 minutes on an M-series Mac GPU)

# %%
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.datasets import load_breast_cancer, load_iris, load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from tfs.model import Config, TabPFNFromScratch, count_params
from tfs.prior import get_batch
from tfs.train import pick_device, train

STEPS_A = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
STEPS_B = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
DEV = pick_device()
FIG = Path("figures"); FIG.mkdir(exist_ok=True)
torch.manual_seed(0)
print("device:", DEV)

# %% [markdown]
# ## Part A — a prior whose posterior we can compute: Bayesian logistic regression
#   φ = (w, b),  w ~ N(0, 2² I),  b ~ N(0, 1),  x ~ N(0, I),  y ~ Bernoulli(σ(w·x + b))

# %%
DIM, R = 2, 64
rngA = np.random.default_rng(0)

def logreg_prior_batch(B=64):
    n_train = int(rngA.integers(2, 40))
    x = rngA.normal(0, 1, (R, B, DIM))
    w = rngA.normal(0, 2, (B, DIM)); b = rngA.normal(0, 1, B)
    p = 1 / (1 + np.exp(-((x * w).sum(-1) + b)))
    y = (rngA.random((R, B)) < p).astype(np.float32)
    return torch.tensor(x, dtype=torch.float32), torch.tensor(y), n_train

def exact_posterior_predictive(xtr, ytr, xte, S=200_000, seed=1):
    """Importance sampling: draw φ from the prior, weight by the likelihood p(D|φ)."""
    r = np.random.default_rng(seed)
    w = r.normal(0, 2, (S, DIM)); b = r.normal(0, 1, S)
    logit_tr = xtr @ w.T + b                                     # (N, S)
    loglik = (ytr[:, None] * -np.logaddexp(0, -logit_tr) + (1 - ytr[:, None]) * -np.logaddexp(0, logit_tr)).sum(0)
    wt = np.exp(loglik - loglik.max()); wt /= wt.sum()
    return (1 / (1 + np.exp(-(xte @ w.T + b)))) @ wt              # (M,)

modelA = TabPFNFromScratch(Config(emsize=64, nlayers=4, nhead=4, n_out=2))
print(f"Part A model: {count_params(modelA):,} params; training {STEPS_A} steps on the logistic-regression prior")
train(modelA, logreg_prior_batch, steps=STEPS_A, lr=1e-3, device=DEV, log_every=250)

# %%
rng_eval = np.random.default_rng(123)
rows = []
for n_train in [3, 5, 10, 20, 35]:
    gaps_pfn, gaps_mle = [], []
    for _ in range(20):
        while True:   # keep tasks where both classes appear among the training rows
            w = rng_eval.normal(0, 2, DIM); b = rng_eval.normal(0, 1)
            x = rng_eval.normal(0, 1, (n_train + 200, DIM))
            y = (rng_eval.random(len(x)) < 1 / (1 + np.exp(-(x @ w + b)))).astype(np.float32)
            if len(np.unique(y[:n_train])) == 2:
                break
        xtr, ytr, xte = x[:n_train], y[:n_train], x[n_train:]
        p_bayes = exact_posterior_predictive(xtr, ytr, xte)
        with torch.no_grad():
            lg = modelA(torch.tensor(x, dtype=torch.float32, device=DEV)[:, None],
                        torch.tensor(ytr, device=DEV)[:, None])[:, 0]
        p_pfn = lg.softmax(-1)[:, 1].cpu().numpy()
        gaps_pfn.append(np.abs(p_pfn - p_bayes).mean())
        p_mle = LogisticRegression(C=1e4, max_iter=1000).fit(xtr, ytr).predict_proba(xte)[:, 1]
        gaps_mle.append(np.abs(p_mle - p_bayes).mean())
    rows.append((n_train, np.mean(gaps_pfn), np.mean(gaps_mle)))
print("\nmean |P(y=1) - exact Bayes|   (lower = closer to the true posterior predictive)")
print(" n_train   PFN (ours)   max-likelihood logistic regression")
for n, a, b_ in rows:
    print(f"   {n:>3}     {a:.3f}        {b_:.3f}")

# %% [markdown]
# **What to notice:** with few training points the max-likelihood fit is overconfident
# and far from Bayes, while the PFN — which never saw a formula for the posterior —
# tracks it closely. That is the whole idea of TabPFN, on a problem small enough to check.
#
# (We only evaluate tasks where both classes appear in the training rows: the model
# encodes classes by rank among the TRAIN labels, so an unseen class has no slot.)

# %% [markdown]
# ## Part B — a small TabPFN pretrained on our SCM prior

# %%
rngB = np.random.default_rng(1)
cfgB = Config(emsize=96, nlayers=6, nhead=4, n_out=10)
modelB = TabPFNFromScratch(cfgB)
print(f"\nPart B model: {count_params(modelB):,} params "
      f"(the released one has 7.2M). Training {STEPS_B} steps on the SCM prior.")

REAL = {"iris": load_iris, "wine": load_wine, "breast_cancer": load_breast_cancer}

def real_eval(model):
    out = {}
    for name, loader in REAL.items():
        X, Y = loader(return_X_y=True)
        Xtr, Xte, ytr, yte = train_test_split(X, Y, test_size=0.3, random_state=0, stratify=Y)
        dev = next(model.parameters()).device
        with torch.no_grad():
            lg = model(torch.tensor(np.concatenate([Xtr, Xte]), dtype=torch.float32, device=dev)[:, None],
                       torch.tensor(ytr, dtype=torch.float32, device=dev)[:, None])[:, 0, :len(np.unique(Y))]
        out[name] = float((lg.argmax(-1).cpu().numpy() == yte).mean())
    model.train()
    return out

def fmt_eval(model):
    model.eval()
    return " ".join(f"{k}={v:.2f}" for k, v in real_eval(model).items())

t = time.time()
histB = train(modelB, lambda: get_batch(rngB, batch_size=32, n_rows=256, max_features=12),
              steps=STEPS_B, lr=5e-4, device=DEV, log_every=max(1, STEPS_B // 10), eval_fn=fmt_eval)
Path("weights").mkdir(exist_ok=True)
torch.save({"config": cfgB.__dict__, "state_dict": modelB.state_dict()}, "weights/our_mini_tabpfn.pt")
print(f"saved weights/our_mini_tabpfn.pt  ({time.time()-t:.0f}s)")

fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(*zip(*histB)); ax.set_xlabel("step"); ax.set_ylabel("held-out-row cross-entropy (prior data)")
ax.set_title("Pretraining on the SCM prior"); fig.tight_layout(); fig.savefig(FIG / "03_training_curve.png", dpi=120)

# %% [markdown]
# ## Compare: our mini model vs classic baselines vs the released 7M-param TabPFN v2

# %%
ck = torch.load("weights/tabpfn-v2-classifier.ckpt", map_location="cpu", weights_only=False)
released = TabPFNFromScratch(Config()).load_official_checkpoint(ck["state_dict"]).to(DEV).eval()
ours_scores, rel_scores = real_eval(modelB.eval()), real_eval(released)
print(f"\n{'dataset':15s} {'ours(mini)':>10s} {'released':>9s} {'logreg':>7s} {'RF':>6s}")
for name, loader in REAL.items():
    X, Y = loader(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, Y, test_size=0.3, random_state=0, stratify=Y)
    sc = StandardScaler().fit(Xtr)
    lr = LogisticRegression(max_iter=2000).fit(sc.transform(Xtr), ytr).score(sc.transform(Xte), yte)
    rf = RandomForestClassifier(300, random_state=0).fit(Xtr, ytr).score(Xte, yte)
    print(f"{name:15s} {ours_scores[name]:>10.3f} {rel_scores[name]:>9.3f} {lr:>7.3f} {rf:>6.3f}")

# %% [markdown]
# ## Exercises
# 1. Train Part B longer (e.g. 20000 steps). How close do you get to the released model?
# 2. Change the prior (lesson 01 exercises) and retrain: which real datasets get better/worse?
#    This is exactly the "prior design as a variable" question from our survey.
# 3. Part A: train with n_train up to 40 but evaluate at 80. Does the PFN still match Bayes?
