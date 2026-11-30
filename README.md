# TabPFN from scratch: a hands-on tutorial

A walk through Hollmann et al., [*Accurate predictions on small data with a tabular
foundation model*](https://doi.org/10.1038/s41586-024-08328-6) (Nature 2025), where we
rebuild each idea in the paper in our own code and check it against the model
[Prior Labs released](https://github.com/PriorLabs/TabPFN).

> **Interactive visual guide:** https://mo-vaibhavr-43300.github.io/tabular-tutorial/visual/

> This is an independent educational project. It is not affiliated with or endorsed by
> Prior Labs. All credit for TabPFN goes to the paper's authors; see
> [Credits and citation](#credits-and-citation).

| What the paper has | Released? | Here |
|---|---|---|
| Architecture (12-layer, 2-D attention transformer) | yes (code + weights) | **rebuilt in `tfs/model.py`; output matches the official model to 1e-13** |
| Inference tricks (8-view ensemble, temperature) | yes (code) | simplified rebuild in Part 4 (`tfs/inference.py`); log-loss within ~0.01 of official |
| Regression head (5000-bucket bar distribution) | yes | **rebuilt in `tfs/bar_distribution.py`; exact match** |
| Prior (synthetic causal-graph data generator) | **no** | rebuilt from the paper's Methods in `tfs/prior.py` (unpublished numbers marked `# GUESS`) |
| Pretraining loop | **no** | rebuilt in `tfs/train.py`; small model trained on a laptop in Part 3 |

## Setup

```bash
git clone https://github.com/PriorLabs/TabPFN external/TabPFN   # reference code (gitignored)
git -C external/TabPFN checkout 977c5c6   # the version the checks were run against (tabpfn 10.2.0)
uv sync --all-groups                      # .venv with torch, sklearn, tabpfn (editable), tfs, pytest, jupytext
```
If the full clone stalls, a shallow fetch of that one commit works too:
`git init external/TabPFN && git -C external/TabPFN fetch --depth 1 https://github.com/PriorLabs/TabPFN 977c5c6 && git -C external/TabPFN checkout FETCH_HEAD`
(use the full 40-character SHA if your git refuses the short one).

`external/TabPFN` is the reference implementation the exercises are checked against. Part 0
downloads the released v2 weights into `weights/` from the official Google Cloud mirror that
the `tabpfn` package itself falls back to. The weights are not redistributed here; they are
under Prior Labs' model licence. In VS Code or Jupyter, select the `.venv` interpreter.

## The course: ARENA-style exercises

Everything lives in `exercises/`. Each part has:

| File | What it is |
|---|---|
| `exercises.ipynb` / `exercises.py` | **Work here.** Stubs to fill in, each followed by a test call. Hints (and, in the notebook, collapsed solutions) under each exercise |
| `solutions.ipynb` / `solutions.py` | The same with every stub solved |
| `tests.py` | The checks: exact matches against `tfs/` or Prior Labs' official code where an answer exists, property tests where it doesn't |

Each exercise has a difficulty (🔴) and an importance (🔵) rating and a time estimate. Run the cell,
read the error, think, then open the hints. Earlier parts are imported from the reference package
`tfs/`, so a bug in Part 1 can't break Part 3 (Part 3 has `USE_MY_MODEL` / `USE_MY_PRIOR` switches to
plug in your own code once it passes).

| Part | Folder | You build | Checked against | Time |
|---|---|---|---|---|
| 0 | `part0_release` | read the checkpoint; derive the parameter count from the config | the checkpoint | 30 min |
| 1 | `part1_architecture` | encoders, 2-D attention with the train/test rule, the block, the model, the weight loader | **official TabPFN logits to 1e-9** | 2 h 45 min |
| 2 | `part2_prior` | the synthetic prior: random causal graphs, edge functions, non-i.i.d. noise, targets | property + statistical tests | 2 h |
| 3 | `part3_pretraining` | the PFN loss; exact Bayesian posterior by importance sampling; pretrain a mini TabPFN | a PFN matching exact Bayes | 2 h 30 min |
| 4 | `part4_inference` | the inference ensemble: clipping, fingerprint, class/feature shuffles | official `TabPFNClassifier(n_estimators=8)` log-loss | 1 h 30 min |
| 5 | `part5_regression` | the bar distribution (5000 buckets, half-normal tails), quantiles, predictive densities | official `FullSupportBarDistribution` | 1 h 30 min |
| bonus | `part6_bonus_time_series` | walk-forward evaluation; what breaks when rows are time-ordered | leak-detecting test | 1 h |

Part 3 trains for about 4 minutes by default and compares against a mini model pretrained for 3,000
steps. Create it once with `make mini-checkpoint` (about 15 minutes on MPS); set `FULL_RUN = True` in
Part 3 to run everything at full length.

**Maintainers:** edit only `master.py` in each part, then `make format build`. `make check` regenerates nothing;
it fails if a generated file is stale, if any solution fails its tests, or if ruff complains. The
marker grammar is documented at the top of `exercises/build.py`.
Code conventions (as in ARENA): tensor arguments carry `jaxtyping` shape annotations such as
`Float[Tensor, "B R C E"]`, axis bookkeeping uses `einops`, and `make format` applies `ruff`.

The original read-through lessons (complete code, no exercises) are kept in `archive/`; run them from
the repo root, e.g. `.venv/bin/python archive/lesson_02_architecture_from_scratch.py`.

## Visual guide

`visual/index.html` is an interactive companion with one chapter per idea: the pipeline,
a live prior generator, table → tokens, the attention rules in one block, real attention
and per-block accuracy from the released weights, the parameter budget, pretraining,
the ensemble and regression densities. Open it at
https://mo-vaibhavr-43300.github.io/tabular-tutorial/visual/, or run it locally:
`cd visual && python -m http.server` and open http://localhost:8000. Jump to a chapter
with `#tokens`, `#prior`, `#block`, `#inside`, `#ensemble` or `#regression`.
Regenerate its real-model data with `.venv/bin/python -m tfs.export_visual_data`.

`tfs/` is the reference implementation (`model.py`, `prior.py`, `train.py`, `inference.py`,
`bar_distribution.py`); the docstrings explain the maths.

## Results so far (Apple M-series laptop)

* **Architecture check (Part 1):** our model loaded with the official classifier
  weights gives the same logits as Prior Labs' `TabPFNV2` to within 3e-13 (float64), on
  tables with NaN, inf, constant columns, odd column counts and batches of datasets.
  The same holds for the regressor (Part 5).
* **Zero training on the real data:** our rebuilt model with the released weights gets
  0.971 on breast cancer and 0.981 on wine from a single forward pass.
* **Decoding after each block (Part 1):** if you read predictions out of blocks 1–8,
  test accuracy stays at 0.37 (chance level for this split). It jumps to 0.94 at block 9.
  Test rows put 95% of their final-layer attention on training rows that share their
  label (base rate 53%).
* **PFN ≈ Bayes (Part 3):** after a few minutes of training, the PFN's predicted
  probabilities are closer to the exact posterior predictive than maximum-likelihood
  logistic regression for small n (see the table Part 3 prints).
* **Mini pretraining (Part 3):** a 0.93M-parameter model trained for 3,000 steps
  (15 min on MPS, ~96k synthetic datasets), never shown real data, scored
  iris 0.89 / wine 0.85 / breast cancer 0.89. The released 7.2M model, trained on
  ~130M datasets, scores 1.00 / 1.00 / 0.96. Accuracy on real data was still rising
  when training stopped.
* **Ensemble (Part 4):** our simplified 8-view ensemble reproduces the official
  `TabPFNClassifier(n_estimators=8)` to within about 0.01 log-loss on 5 datasets.
* **Regression (Part 5):** RMSE on diabetes is 55.9 for a single forward pass,
  55.9 for the official 8-member ensemble, 56.9 for ridge and 59.4 for a random forest.
  The 80% intervals cover 80% of the test points.

## Things the code shows that the paper doesn't say

* The released v2 checkpoint's config has `seq_len=4000` and `max_num_features=85`.
  These are training-time shapes stored in the checkpoint and may describe only the last
  training stage. They differ from the paper's stated 2,048 + 128 rows and ≤160 features.
* Test rows use **multi-query attention**: all 6 query heads read one shared key/value
  head (head 0). So the KV cache stores 1/6 of the keys and values.
* Every output projection (attention out-projections and the second MLP layer) is
  **zero-initialised**, so each block starts as `LayerNorm(x)`.
* LayerNorms have **no learnable parameters**, and there are no biases inside the blocks.
* Column identity embeddings come from `torch.randn` with seed 0 (48-d), passed through a
  learned 48→192 linear layer.
* Classification labels are re-indexed by rank among the *training* labels, so a class
  that doesn't appear in the training rows can't be predicted.

## Open questions to take further

1. **Prior design:** change `tfs/prior.py` (edge mix, missingness, non-i.i.d. rate),
   retrain (Part 3) and see which real datasets get better or worse.
2. **Scale:** how close does a longer or larger run of Part 3 get to the released
   model? This tests the paper's claim that prior quality and scale matter more than
   architecture.
3. **Finance:** the model assumes rows are exchangeable. Time-ordered data with drift
   breaks that. One test: build a prior with temporal drift, retrain, and compare.

## Credits and citation

This tutorial exists because of the work of the TabPFN authors and Prior Labs:

* **Paper:** Noah Hollmann, Samuel Müller, Lennart Purucker, Arjun Krishnakumar, Max Körfer,
  Shi Bin Hoo, Robin Tibor Schirrmeister and Frank Hutter. *Accurate predictions on small
  data with a tabular foundation model.* Nature 637, 319–326 (2025).
  https://doi.org/10.1038/s41586-024-08328-6
* **Code and weights:** [PriorLabs/TabPFN](https://github.com/PriorLabs/TabPFN)
  (Apache-2.0 code; the model weights have their own licence). `tfs/model.py` and
  `tfs/bar_distribution.py` are our own code, written to reproduce
  `src/tabpfn/architectures/tabpfn_v2.py` and the bar-distribution head, and the exercises
  check them against that code.
* **Prior:** `tfs/prior.py` follows the paper's Methods section. Where the paper gives no
  numbers, the choices were informed by TabPFN v1
  ([Hollmann et al., ICLR 2023](https://arxiv.org/abs/2207.01848)) and
  [TabICL](https://github.com/soda-inria/tabicl); PFNs themselves come from
  [Müller et al., ICLR 2022](https://arxiv.org/abs/2112.10510).

If you use TabPFN, please cite the paper:

```bibtex
@article{hollmann2025tabpfn,
  title     = {Accurate predictions on small data with a tabular foundation model},
  author    = {Hollmann, Noah and M{\"u}ller, Samuel and Purucker, Lennart and
               Krishnakumar, Arjun and K{\"o}rfer, Max and Hoo, Shi Bin and
               Schirrmeister, Robin Tibor and Hutter, Frank},
  journal   = {Nature},
  year      = {2025},
  doi       = {10.1038/s41586-024-08328-6},
  url       = {https://www.nature.com/articles/s41586-024-08328-6}
}
```

## Licence

The code in this repository is released under the Apache License 2.0 (see `LICENSE`),
the same licence as the TabPFN code it is built against. See `NOTICE` for attribution.
