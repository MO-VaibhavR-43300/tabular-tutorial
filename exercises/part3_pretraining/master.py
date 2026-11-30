# %% [markdown]
# # Part 3 - Pretraining: why a PFN computes Bayesian inference
#
# > Part 3 of 5. Time: about 2.5 hours (most of it spent reading outputs while two short training runs finish). Needs PyTorch.
#
# The paper's central claim is easy to state and surprising when you first meet it: **train a network to predict held-out labels of datasets drawn from a prior, and it learns the
# Bayesian posterior predictive of that prior.** The pretraining code of TabPFN was not released; the loop is short enough that you will use ours. What you write are the two ingredients
# that make the claim *checkable*: the loss, and a toy prior small enough that the exact posterior can be computed and compared with the network.
#
# ## Table of contents
#
# - 3.1 `densify_like_model` - align the training targets with the model's class encoding
# - 3.2 `pfn_classification_loss` - the PFN loss
# - 3.3 `logreg_prior_batch` - a toy prior with a known posterior
# - 3.4 `exact_posterior_predictive` - the exact answer, by importance sampling
# - 3.5 The training loop (given)
# - 3.6 Run it: does the PFN match Bayes? (the table)
# - 3.7 Pretrain a mini TabPFN on the SCM prior (Part 2) and compare with the released model
#
# ## Learning objectives
#
# - write the posterior predictive $p(y^*\mid x^*, D)$ for a prior over data-generating processes, and say why it is the *best possible* predictor under that prior;
# - show that minimising the PFN loss minimises the expected KL divergence to that posterior predictive;
# - compute an exact (Monte Carlo) posterior predictive for Bayesian logistic regression and see the network approximate it;
# - see why maximum-likelihood is overconfident with little data and Bayes is not;
# - run pretraining end to end, with your own model (Part 1) and prior (Part 2) if you like.
#
# ## How the exercises work
#
# Stubs keep the exact signatures of `tfs/train.py` and `tfs/toy_priors.py` (the answer key). Work in this order: **run the test cell, read the error, think, and only then open the hints** (the last hint of an exercise is nearly the answer).
# Exercises 3.1-3.4 have tests; 3.5-3.7 run training and print tables you should *predict before you run*. The switches `USE_MY_MODEL` / `USE_MY_PRIOR` below let the training runs use your Part 1 model and Part 2 prior.
#
# ## The theory in one page
#
# A **prior** over datasets: draw a data-generating process $\phi$ (a causal graph and its functions, in Part 2; a pair $(w, b)$ in 3.3), then draw a dataset $D$ from it, i.i.d. given $\phi$.
# Given a training set $D_{\text{train}}$ and a test input $x^*$, the **posterior predictive** is (paper, eq. 1)
#
# $$p(y^* \mid x^*, D_{\text{train}}) \;=\; \int p(y^* \mid x^*, \phi)\; p(\phi \mid D_{\text{train}})\, d\phi, \qquad p(\phi \mid D_{\text{train}}) \propto p(D_{\text{train}} \mid \phi)\, p(\phi).$$
#
# It averages the predictions of *every* process consistent with the data, weighted by how well each explains it. It is the best predictor under the prior in the log-loss sense, and it is usually intractable.
# The **PFN loss** is the cross-entropy on held-out rows of freshly sampled datasets,
#
# $$L(\theta) \;=\; \mathbb{E}_{\phi\sim p(\phi)}\,\mathbb{E}_{D\sim p(\cdot\mid\phi)}\big[-\log q_\theta(y^*\mid x^*, D_{\text{train}})\big].$$
#
# **Why it is Bayesian.** The expectation over $(\phi, D, x^*, y^*)$ can be reordered: first draw $D_{\text{train}}$ and $x^*$, and *then* $y^*$. Marginalising out $\phi$, the conditional distribution of $y^*$ is exactly the posterior predictive
# $p(\cdot \mid x^*, D_{\text{train}})$. So
#
# $$L(\theta) \;=\; \mathbb{E}_{D_{\text{train}}, x^*}\Big[\, \mathrm{KL}\big(p(\cdot\mid x^*,D_{\text{train}})\,\|\,q_\theta(\cdot\mid x^*,D_{\text{train}})\big) + H\big(p(\cdot\mid x^*,D_{\text{train}})\big)\Big],$$
#
# because the cross-entropy of $q$ under $p$ is $\mathrm{KL}(p\|q) + H(p)$. The entropy term does not depend on $\theta$, so **minimising $L$ minimises the expected KL to the posterior predictive**, and its minimum is reached when
# $q_\theta = p$ for (almost) every context. Nobody ever computes the posterior; the network is trained *by sampling from the generative process*, which is why the prior must be a program you can sample.
#
# *Two caveats that matter in practice.* (1) This is a statement about the *infinite-capacity, infinite-data* optimum; a finite network trained for a finite number of steps only approximates it, and where it is wrong is exactly what 3.6 and 3.7 let you see.
# (2) The posterior is under the *prior's* assumptions: if real data look nothing like the prior, "Bayes-optimal" is a statement about a world that is not ours. That is why Part 2 was about diversity.

# %%
import os
import random
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as Fn
from sklearn.datasets import load_breast_cancer, load_iris, load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import tests   # tests.py also puts exercises/ on sys.path, which is what makes `import utils` work
import utils
from tfs.model import Config, TabPFNFromScratch, count_params
from tfs.train import pick_device, train

warnings.filterwarnings("ignore")
SEED = 0
FULL_RUN = False          # False: short runs (3A 500 steps, 3B 600 steps, ~5 min on an M-series GPU). True: full-length (3A 1500, 3B 3000 steps, ~20 min)
USE_MY_MODEL = False      # True: use YOUR Part 1 model (runs part1_architecture/exercises.py; finish Part 1 first)
USE_MY_PRIOR = False      # True: pretrain on YOUR Part 2 prior (runs part2_prior/exercises.py; finish Part 2 first)
USE_REFERENCE_SOLUTIONS_FOR_SWITCHES = False   # True: the switches load solutions.py instead of exercises.py (to try them without finishing Parts 1-2)
STEPS_A, STEPS_B = (1500, 3000) if FULL_RUN else (500, 600)
DEV = pick_device()
os.makedirs("figures", exist_ok=True)
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
print(f"device {DEV}; FULL_RUN={FULL_RUN} (3A {STEPS_A} steps, 3B {STEPS_B} steps)")

if USE_MY_MODEL:
    Model = utils.load_from_part("part1_architecture", "TabPFNFromScratch", use_solutions=USE_REFERENCE_SOLUTIONS_FOR_SWITCHES)
    print("model: YOUR Part 1 TabPFNFromScratch" if not USE_REFERENCE_SOLUTIONS_FOR_SWITCHES else "model: Part 1 reference solutions")
else:
    Model = TabPFNFromScratch
    print("model: reference tfs.model.TabPFNFromScratch")

# %% [markdown]
# ## 3.1 `densify_like_model`: align the targets with the model's class encoding
#
# > ##### Difficulty: 🔴🔴⚪⚪⚪
# > ##### Importance: 🔵🔵🔵⚪⚪
# >
# > You should spend up to ~15 minutes on this exercise.
#
# In Part 1 (1.3) you saw that the model **re-indexes class labels by rank among the train labels**: train labels `{2, 5, 9}` are fed to the network as `{0, 1, 2}`. The output logit `k` therefore means
# "the `k`-th smallest class seen in the context". The loss must use *the same* indexing, or it would reward the wrong logit.
#
# Write `densify_like_model(y_RB, n_train)`: `y_RB` has shape `(R, B)` (train rows first, then test rows; one column per dataset). Return an integer tensor of the same shape in which, per column, every label is
# replaced by its rank among the **train** labels' unique values (as in 1.3). Test rows whose label **does not occur among the train labels** have no logit to point at: give them `-100` (the value `cross_entropy(..., ignore_index=-100)` skips).
#
# *Failure modes:* (1) ranking among *all* labels (train + test) leaks which classes exist in the test set and mis-indexes when a class is missing from train; (2) forgetting to mask unseen test classes: the loss
# then trains the network to predict classes it cannot know exist; (3) mutating `y_RB` in place.

# %%
def densify_like_model(y_RB, n_train):
    """Re-index targets like the model re-indexes its inputs; unseen test classes -> -100 (ignored by the loss)."""
    # EXERCISE
    # TODO: per column b: u = unique train labels; idx = rank of each label in u; seen = label occurs in u; unseen -> -100
    raise NotImplementedError("3.1: implement densify_like_model")
    # SOLUTION
    y = y_RB.clone()
    for b in range(y.shape[1]):
        u = torch.unique(y[:n_train, b])
        idx = (y[:, b, None] > u).sum(-1)
        seen = (y[:, b, None] == u).any(-1)
        y[:, b] = torch.where(seen, idx.to(y.dtype), torch.full_like(y[:, b], -100))
    return y.long()
    # END


tests.test_densify_like_model(densify_like_model)

# %% [markdown]
# HINT
# With `u = torch.unique(y[:n_train, b])` (sorted), `(y[:, b, None] > u).sum(-1)` counts how many train labels are smaller: that is the rank for labels that are in `u`. `(y[:, b, None] == u).any(-1)` says which labels are in `u`.
# Use `torch.where(seen, idx, -100)` and finish with `.long()`.

# %% [markdown]
# ## 3.2 `pfn_classification_loss`: the PFN loss
#
# > ##### Difficulty: 🔴🔴⚪⚪⚪
# > ##### Importance: 🔵🔵🔵🔵🔵
# >
# > You should spend up to ~15 minutes on this exercise.
#
# One training step looks at a batch of `B` datasets drawn from the prior, each split into a **context** (`n_train` rows, labels shown) and a **query** (the remaining rows, labels hidden, to be predicted). The loss is the
# cross-entropy of the model's logits on the query rows against their true labels, averaged over all query rows of all datasets in the batch: this is the sample estimate of $L(\theta)$.
#
# Write `pfn_classification_loss(model, x, y, n_train)` with `x: (R, B, C)`, `y: (R, B)`. Call the model with `x` (all rows) and `y[:n_train]` (context labels only: *never* pass the query labels in), get logits `(M, B, n_out)`,
# build targets with your `densify_like_model` for the query rows, and return `F.cross_entropy` over all `M*B` predictions (flatten the first two dims), with `ignore_index=-100`.
#
# *Failure mode (the classic PFN bug):* passing the full `y` to the model leaks the answers: the loss goes to zero immediately and the model learns nothing. Our model physically cannot see `y` beyond `n_train` because you pass only `y[:n_train]`, which is the point of having `y_NB` in its signature.

# %%
def pfn_classification_loss(model, x, y, n_train):
    # EXERCISE
    # TODO: logits = model(x, context labels only); targets = query part of densify_like_model(y, n_train); cross-entropy over all query rows, ignore -100
    raise NotImplementedError("3.2: implement pfn_classification_loss")
    # SOLUTION
    logits = model(x, y[:n_train])                       # (M, B, n_out)
    target = densify_like_model(y, n_train)[n_train:]    # (M, B)
    return Fn.cross_entropy(logits.flatten(0, 1), target.flatten(), ignore_index=-100)
    # END


tests.test_pfn_classification_loss(pfn_classification_loss, Model)

# %% [markdown]
# HINT
# `model(x, y[:n_train])` returns `(M, B, n_out)`. `Fn.cross_entropy` wants `(N, n_out)` logits and `(N,)` targets: `logits.flatten(0, 1)` and `target.flatten()`.

# %% [markdown]
# ## 3.3 `logreg_prior_batch`: a toy prior with a known posterior
#
# > ##### Difficulty: 🔴🔴⚪⚪⚪
# > ##### Importance: 🔵🔵🔵⚪⚪
# >
# > You should spend up to ~15 minutes on this exercise.
#
# To *check* the theory we need a prior whose posterior predictive we can compute. **Bayesian logistic regression** is the standard choice:
#
# $$\phi = (w, b),\quad w \sim \mathcal N(0, 2^2 I_2),\ b \sim \mathcal N(0, 1),\qquad x \sim \mathcal N(0, I_2),\quad y \mid x, \phi \sim \text{Bernoulli}\big(\sigma(w^\top x + b)\big).$$
#
# Write `logreg_prior_batch(rng, B=64, dim=2, n_rows=64)` returning `x: (R, B, dim)` float32, `y: (R, B)` float32 in `{0, 1}` and `n_train`, an int drawn uniformly from `[2, 40)` (`rng.integers(2, 40)`, one value per batch, as in
# `tfs/prior.py`). Each of the `B` columns is its own dataset with its **own** `(w, b)`: independent tasks in one batch is what makes the network learn to *infer* the task from the context instead of memorising one.
#
# *Failure mode:* drawing one `(w, b)` for the whole batch trains a network to solve that one task (it would then match the posterior of a *different*, narrower prior).

# %%
def logreg_prior_batch(rng, B=64, dim=2, n_rows=64):
    """One training batch. Returns x (R, B, dim), y (R, B), n_train."""
    # EXERCISE
    # TODO: n_train; x ~ N(0, I); per-dataset w ~ N(0, 2^2), b ~ N(0, 1); p = sigmoid(w.x + b); y ~ Bernoulli(p); return float32 tensors
    raise NotImplementedError("3.3: implement logreg_prior_batch")
    # SOLUTION
    n_train = int(rng.integers(2, 40))
    x = rng.normal(0, 1, (n_rows, B, dim))
    w = rng.normal(0, 2, (B, dim)); b = rng.normal(0, 1, B)
    p = 1 / (1 + np.exp(-((x * w).sum(-1) + b)))
    y = (rng.random((n_rows, B)) < p).astype(np.float32)
    return torch.tensor(x, dtype=torch.float32), torch.tensor(y), n_train
    # END


tests.test_logreg_prior_batch(logreg_prior_batch)

# %% [markdown]
# HINT
# `w` has shape `(B, dim)` and `x` has shape `(R, B, dim)`, so `(x * w).sum(-1)` is the `(R, B)` logit without a loop; `b` of shape `(B,)` broadcasts. `y = (rng.random((R, B)) < p)`.

# %% [markdown]
# ## 3.4 `exact_posterior_predictive`: the exact answer, by importance sampling
#
# > ##### Difficulty: 🔴🔴🔴⚪⚪
# > ##### Importance: 🔵🔵🔵🔵🔵
# >
# > You should spend up to ~25 minutes on this exercise.
#
# For logistic regression the integral in eq. (1) has no closed form, but it has a simple Monte Carlo estimator. Draw `S` parameter samples $\phi_s = (w_s, b_s)$ **from the prior** and weight each by the likelihood of the training set:
#
# $$p(y^*=1 \mid x^*, D) \;\approx\; \sum_{s=1}^{S} \tilde\omega_s\, \sigma(w_s^\top x^* + b_s), \qquad \tilde\omega_s = \frac{p(D\mid\phi_s)}{\sum_{s'} p(D\mid\phi_{s'})},\quad
# \log p(D\mid\phi_s) = \sum_{i=1}^N \big[y_i \log\sigma(z_{is}) + (1-y_i)\log(1-\sigma(z_{is}))\big],\ z_{is} = w_s^\top x_i + b_s.$$
#
# This is **importance sampling** with the prior as proposal: samples that explain the data well get large weights. It is exact as $S \to \infty$ and fine for small $N$ and 2 dimensions (for large `N` almost all
# weight lands on a handful of samples, the effective sample size collapses, and you would need MCMC).
#
# Write `exact_posterior_predictive(xtr, ytr, xte, S=200_000, seed=1, dim=2)`: NumPy arrays `xtr (N, dim)`, `ytr (N,)` in `{0,1}`, `xte (M, dim)`; return `(M,)` probabilities of class 1. Use `np.random.default_rng(seed)`.
#
# *Failure modes:* (1) computing `exp(loglik)` directly **underflows** for even moderate `N` (a likelihood of $e^{-300}$); **subtract the max log-weight before exponentiating** (the log-sum-exp trick); (2) using `log(sigmoid)` naively gives `-inf`
# for confident wrong predictions: use `-np.logaddexp(0, -z)` for $\log\sigma(z)$ and `-np.logaddexp(0, z)` for $\log(1-\sigma(z))$; (3) weighting by the *posterior* instead of the likelihood double-counts the prior.
# The tests check an empty training set (the answer is then the prior predictive, about 0.5 everywhere) and label-flip symmetry.

# %%
def exact_posterior_predictive(xtr, ytr, xte, S=200_000, seed=1, dim=2):
    """Importance sampling: draw phi from the prior, weight by the likelihood p(D|phi). Returns P(y*=1) of shape (M,)."""
    # EXERCISE
    # TODO: w ~ N(0, 2^2) (S, dim), b ~ N(0, 1) (S,); log-likelihood of the training set per sample (stable!); normalised weights; weighted mean of sigmoid on xte
    raise NotImplementedError("3.4: implement exact_posterior_predictive")
    # SOLUTION
    r = np.random.default_rng(seed)
    w = r.normal(0, 2, (S, dim)); b = r.normal(0, 1, S)
    logit_tr = xtr @ w.T + b                                     # (N, S)
    loglik = (ytr[:, None] * -np.logaddexp(0, -logit_tr) + (1 - ytr[:, None]) * -np.logaddexp(0, logit_tr)).sum(0)
    wt = np.exp(loglik - loglik.max()); wt /= wt.sum()
    return (1 / (1 + np.exp(-(xte @ w.T + b)))) @ wt              # (M,)
    # END


tests.test_exact_posterior_predictive(exact_posterior_predictive)

# %% [markdown]
# HINT
# `xtr @ w.T + b` is `(N, S)`: the logit of every training point under every parameter sample. $\log\sigma(z) = -\text{logaddexp}(0, -z)$ and $\log(1-\sigma(z)) = -\text{logaddexp}(0, z)$. Sum over the `N` axis (axis 0) to get `loglik` of shape `(S,)`.

# %% [markdown]
# HINT
# Weights: `wt = np.exp(loglik - loglik.max()); wt /= wt.sum()`. Prediction: `sigmoid(xte @ w.T + b)` is `(M, S)`; `@ wt` gives `(M,)`.

# %% [markdown]
# ## 3.5 The training loop (given)
#
# The loop is `tfs.train.train`. Read it: it is the whole of PFN pretraining.
#
# ```
# for step in 1..steps:
#     x, y, n_train = batch_fn()                  # a brand-new batch of synthetic datasets every step: no epochs, no repeats
#     loss = loss_fn(model, x, y, n_train)         # 3.2
#     loss.backward(); clip gradient norm to 1.0   # transformers on fresh random data are spiky
#     AdamW step (weight decay 0), learning rate: linear warmup then cosine decay to 0
# ```
#
# Note what is *absent*: there is no validation set and no overfitting to watch, because no dataset is ever seen twice. Quality is measured on **real** datasets the model has never seen
# (3.7) or against the exact posterior (3.6). A smoke test first: with *your* loss and *your* toy prior, does a small model's loss fall over 60 steps?

# %%
tests.test_training_smoke(Model, pfn_classification_loss, logreg_prior_batch, train)

# %% [markdown]
# ## 3.6 Does the PFN match Bayes? (Part A)
#
# We train a small model (`emsize=64, nlayers=4, nhead=4`, 2 output classes) on **your** logistic-regression prior with **your** loss. Then, for held-out tasks with `n_train` in `{3, 5, 10, 20, 35}`, we compare three estimates of $P(y=1\mid x^*)$ on 200 test points each:
#
# - **PFN**: the network's softmax output, given the training rows as context;
# - **Bayes**: your `exact_posterior_predictive` (the target);
# - **MLE**: ordinary logistic regression with almost no regularisation (`C=1e4`), the maximum-likelihood fit.
#
# The metric is the mean absolute gap to Bayes, $\overline{|P_{\text{method}}(y=1) - P_{\text{Bayes}}(y=1)|}$ over test points and 20 tasks per size (tasks where only one class appears in the train rows are skipped: the model encodes classes by rank among the train labels, so an unseen class has no slot).
# Evaluation protocol: fresh tasks from the same prior, fixed seed.
#
# **Predict before you run (fill in your guesses):**
#
# | `n_train` | PFN gap to Bayes | MLE gap to Bayes |
# |---|---|---|
# | 3 | ? | ? |
# | 10 | ? | ? |
# | 35 | ? | ? |
#
# Which method is closer to Bayes at `n_train = 3`, and does that change by `n_train = 35`? Why would maximum likelihood be *far* from Bayes with 3 points? (Think: with 3 points the likelihood is maximised by an enormous `w`, i.e. perfectly confident predictions.)

# %%
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
rngA = np.random.default_rng(0)
modelA = Model(Config(emsize=64, nlayers=4, nhead=4, n_out=2))
print(f"Part A model: {count_params(modelA):,} params; training {STEPS_A} steps on the logistic-regression prior (batch of 64 datasets x 64 rows)")
histA = train(modelA, lambda: logreg_prior_batch(rngA), steps=STEPS_A, lr=1e-3, device=DEV, log_every=max(1, STEPS_A // 5), loss_fn=pfn_classification_loss)

# %%
DIM = 2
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
            lg = modelA.eval()(torch.tensor(x, dtype=torch.float32, device=DEV)[:, None], torch.tensor(ytr, device=DEV)[:, None])[:, 0]
        p_pfn = lg.softmax(-1)[:, 1].cpu().numpy()
        gaps_pfn.append(np.abs(p_pfn - p_bayes).mean())
        p_mle = LogisticRegression(C=1e4, max_iter=1000).fit(xtr, ytr).predict_proba(xte)[:, 1]
        gaps_mle.append(np.abs(p_mle - p_bayes).mean())
    rows.append((n_train, np.mean(gaps_pfn), np.mean(gaps_mle)))
print("\nmean |P(y=1) - exact Bayes|   (lower = closer to the true posterior predictive)")
print(" n_train   PFN (ours)   max-likelihood logistic regression")
for n, a, b_ in rows:
    print(f"   {n:>3}     {a:.3f}        {b_:.3f}")
fig, ax = plt.subplots(figsize=(5.5, 3.8))
ax.plot([r[0] for r in rows], [r[1] for r in rows], "o-", label="PFN (ours)")
ax.plot([r[0] for r in rows], [r[2] for r in rows], "s-", label="max-likelihood logistic regression")
ax.set_xlabel("training rows in context (n_train)"); ax.set_ylabel("mean |P(y=1) - Bayes| (probability units)")
ax.set_title("Distance to the exact posterior predictive"); ax.legend(); fig.tight_layout()
fig.savefig("figures/3_6_pfn_vs_bayes.png", dpi=120); plt.show()

# %% [markdown]
# **What to notice (compare with your guesses).** With few training points the maximum-likelihood fit is overconfident (it explains 3 points with a huge weight vector) and sits far from Bayes, while the PFN, which was never given a formula for the
# posterior, is much closer. As `n_train` grows the posterior concentrates, the data swamp the prior and MLE catches up and passes the PFN: the network has an approximation error (a *short* run here: 500 steps, a few minutes) that the exact computation does not.
# (Run with `FULL_RUN = True` and the PFN's gap shrinks further.) That is the whole idea of TabPFN, on a problem small enough to check. If your PFN is *worse* than MLE even at `n_train = 3`, suspect the loss (3.2) or the prior (3.3) before blaming the training length.
#
# ## 3.7 Pretrain a mini TabPFN on the SCM prior (Part B)
#
# Now the real thing at small scale: the same architecture as the released model, shrunk (`emsize=96, nlayers=6, nhead=4`, 0.93M parameters vs 7.2M), pretrained on the **SCM prior of Part 2** (`USE_MY_PRIOR` picks yours or the reference).
# Batches of 32 datasets x 256 rows x up to 12 features. Then we test it on **real** datasets (iris, wine, breast cancer) it has never seen, against:
#
# - **mini (3000 steps)**: our pretrained checkpoint `weights/our_mini_tabpfn.pt` (produced by `make mini-checkpoint`, 3000 steps, fixed seed), loaded if present;
# - **yours (short run)**: the model trained right here for `STEPS_B` steps;
# - **released**: the official 7.2M-parameter weights, loaded into the reference model;
# - **logreg**, **RF**: standardised logistic regression and a 300-tree random forest.
#
# Evaluation: each real dataset is split **70/30, stratified**, `random_state=0`; accuracy on the 30%, one forward pass, no fine-tuning.
#
# **Predict before you run:** accuracy of the 3000-step mini model on iris, wine, breast cancer? (It has seen ~96k synthetic datasets and zero real ones.) Will the short run be better or worse, and by how much? How close will the released model be to the forest?

# %%
if USE_MY_PRIOR:
    get_batch = utils.load_from_part("part2_prior", "get_batch", use_solutions=USE_REFERENCE_SOLUTIONS_FOR_SWITCHES)
    print("prior: YOUR Part 2 get_batch" if not USE_REFERENCE_SOLUTIONS_FOR_SWITCHES else "prior: Part 2 reference solutions")
else:
    from tfs.prior import get_batch
    print("prior: reference tfs.prior.get_batch")

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
rngB = np.random.default_rng(1)
cfgB = Config(emsize=96, nlayers=6, nhead=4, n_out=10)
modelB = Model(cfgB)
REAL = {"iris": load_iris, "wine": load_wine, "breast_cancer": load_breast_cancer}
SPLITS = {}
for name, loader in REAL.items():
    X, Y = loader(return_X_y=True)
    SPLITS[name] = train_test_split(X, Y, test_size=0.3, random_state=0, stratify=Y)
    print(f"{name:14s} X {X.shape}, train {len(SPLITS[name][2])} / test {len(SPLITS[name][3])} (70/30, stratified)")


def real_eval(model):
    """Accuracy of one forward pass on each real dataset's 30% test split."""
    out, dev = {}, next(model.parameters()).device
    model.eval()
    for name, (Xtr, Xte, ytr, yte) in SPLITS.items():
        with torch.no_grad():
            lg = model(torch.tensor(np.concatenate([Xtr, Xte]), dtype=torch.float32, device=dev)[:, None],
                       torch.tensor(ytr, dtype=torch.float32, device=dev)[:, None])[:, 0, :len(np.unique(yte))]
        out[name] = float((lg.argmax(-1).cpu().numpy() == yte).mean())
    return out


def fmt_eval(model):
    model.eval()
    r = " ".join(f"{k}={v:.2f}" for k, v in real_eval(model).items())
    model.train()
    return r


print(f"\nPart B model: {count_params(modelB):,} params (released: 7.2M); training {STEPS_B} steps on the SCM prior")
t = time.time()
histB = train(modelB, lambda: get_batch(rngB, batch_size=32, n_rows=256, max_features=12), steps=STEPS_B, lr=5e-4,
              device=DEV, log_every=max(1, STEPS_B // 6), eval_fn=fmt_eval, loss_fn=pfn_classification_loss)
print(f"trained in {time.time() - t:.0f}s")
fig, ax = plt.subplots(figsize=(6, 3.8))
ax.plot(*zip(*histB), marker="o")
ax.set_xlabel("training step"); ax.set_ylabel("held-out-row cross-entropy (nats, synthetic data)")
ax.set_title("Pretraining on the SCM prior"); fig.tight_layout(); fig.savefig("figures/3_7_training_curve.png", dpi=120); plt.show()

# %%
MINI = utils.WEIGHTS_DIR / "our_mini_tabpfn.pt"
scores = {}
if FULL_RUN:
    scores["mini (this run, 3000 steps)"] = real_eval(modelB)
else:
    scores[f"yours ({STEPS_B} steps)"] = real_eval(modelB)
    if MINI.exists():
        mk = torch.load(MINI, map_location="cpu", weights_only=False)
        mini = TabPFNFromScratch(Config(**mk["config"])); mini.load_state_dict(mk["state_dict"])
        if mk.get("steps", 0) < 3000:
            print(f"WARNING: weights/our_mini_tabpfn.pt was trained for only {mk.get('steps')} steps (expected 3000): re-run `make mini-checkpoint`.")
        scores[f"mini ({mk.get('steps', 3000)} steps)"] = real_eval(mini.to(DEV))
    else:
        print("weights/our_mini_tabpfn.pt not found: run `make mini-checkpoint` (about 15 minutes on an M-series GPU) to add the 3000-step column.")
ck = utils.load_ckpt()
released = TabPFNFromScratch(utils.config_from_ckpt(ck)).load_official_checkpoint(ck["state_dict"]).to(DEV).eval()
scores["released (7.2M)"] = real_eval(released)
lr_s, rf_s = {}, {}
for name, (Xtr, Xte, ytr, yte) in SPLITS.items():
    sc = StandardScaler().fit(Xtr)
    lr_s[name] = LogisticRegression(max_iter=2000).fit(sc.transform(Xtr), ytr).score(sc.transform(Xte), yte)
    rf_s[name] = RandomForestClassifier(300, random_state=0).fit(Xtr, ytr).score(Xte, yte)
scores["logreg"], scores["RF"] = lr_s, rf_s
print(f"{'accuracy':15s}" + "".join(f"{k:>24s}" for k in scores))
for name in SPLITS:
    print(f"{name:15s}" + "".join(f"{v[name]:>24.3f}" for v in scores.values()))

# %% [markdown]
# **What to notice.** A model with 13% of the released model's parameters, pretrained on synthetic data for 15 minutes and never shown a real table, is already a usable classifier from one forward pass; the released model, trained on ~130M datasets,
# is at the level of the strong baselines. The gap between the two is the part of the story the paper attributes to **scale and prior quality**; our run is far from converged (accuracy on real data was still rising when training stopped).
# (The short run in this notebook is noisier: fewer steps means a *much* less trained network. Compare it with the 3000-step column to see how much training matters.)
#
# ## Summary
#
# - The PFN loss is cross-entropy on held-out rows of freshly sampled datasets; reordering the expectation shows it equals the expected KL to the **posterior predictive** plus an entropy that does not depend on the network.
# - On a toy prior with an exactly computable posterior, a network trained only by sampling lands close to Bayes, and closer than maximum likelihood when data are scarce.
# - Pretraining is "sample a fresh dataset, split, predict the held-out labels, step": no epochs and no validation set, with quality measured on real data the model has never seen.
#
# **Where next:** Part 4 adds what `TabPFNClassifier` wraps around the network at inference time (an ensemble of preprocessing views); Part 5 the regression head.
#
# **Optional extensions (no tests):** (1) rerun with `FULL_RUN = True`; (2) set `USE_MY_MODEL` / `USE_MY_PRIOR` to `True` and see whether *your* Part 1 model and Part 2 prior reproduce the table; (3) train 3A with `n_train` up to 40 but evaluate at 80: does the PFN still match Bayes outside its training range?
