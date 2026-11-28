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
| Inference tricks (8-view ensemble, temperature) | yes (code) | simplified rebuild in lesson 04; log-loss within ~0.01 of official |
| Regression head (5000-bucket bar distribution) | yes | **rebuilt in `tfs/bar_distribution.py`; exact match** |
| Prior (synthetic causal-graph data generator) | **no** | rebuilt from the paper's Methods in `tfs/prior.py` (unpublished numbers marked `# GUESS`) |
| Pretraining loop | **no** | rebuilt in `tfs/train.py`; small model trained on a laptop in lesson 03 |

## Setup

```bash
git clone https://github.com/PriorLabs/TabPFN external/TabPFN   # reference code (gitignored)
git -C external/TabPFN checkout 977c5c6   # the version the checks were run against (tabpfn 10.2.0)
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python torch numpy scikit-learn matplotlib pandas jupyter ipykernel -e external/TabPFN
```
`external/TabPFN` is a clone of github.com/PriorLabs/TabPFN, used as the reference
implementation. Lesson 00 downloads the released v2 weights into `weights/` from the
official Google Cloud mirror that the `tabpfn` package itself falls back to. The weights
are not redistributed here; they are under Prior Labs' model licence.

In VS Code, set the Python interpreter to `.venv/bin/python` inside this folder.
Each lesson is a `.py` file with `# %%` cells, so you can run it cell by cell
(Run Cell) or as a whole: `.venv/bin/python lesson_0X_....py`.

## Visual guide

`visual/index.html` is an interactive companion with one chapter per idea: the pipeline,
a live prior generator, table → tokens, the attention rules in one block, real attention
and per-block accuracy from the released weights, the parameter budget, pretraining,
the ensemble and regression densities. Open it at
https://mo-vaibhavr-43300.github.io/tabular-tutorial/visual/, or run it locally:
`cd visual && python -m http.server` and open http://localhost:8000. Jump to a chapter
with `#tokens`, `#prior`, `#block`, `#inside`, `#ensemble` or `#regression`.
Regenerate its real-model data with `.venv/bin/python -m tfs.export_visual_data`.

## Lessons (in order)

| # | File | Idea from the paper | Runtime |
|---|---|---|---|
| 00 | `lesson_00_get_and_inspect_release.py` | What was released; every tensor in the checkpoint; config → architecture | 10 s |
| 01 | `lesson_01_prior_from_scratch.py` | **The prior**: random causal graphs → random tables; how diverse the prior is | 30 s |
| 02 | `lesson_02_architecture_from_scratch.py` | **The architecture**: encoders, feature attention, item attention with the train/test rule, our model loaded with the real weights | 15 s |
| 03 | `lesson_03_pretraining_from_scratch.py` | **PFN = Bayesian inference**: (A) a PFN matches the exact posterior on a toy prior; (B) pretrain a mini-TabPFN on our prior | ~20 min (MPS) |
| 04 | `lesson_04_inference_ensemble.py` | **Inference ensemble**: quantile/SVD views, feature and class shuffles, fingerprint feature, temperature | 1 min |
| 05 | `lesson_05_regression_bar_distribution.py` | **Regression** as 5000-way classification; predictive distributions; multi-modal example | 10 s |

Read `tfs/prior.py` next to lesson 01, `tfs/model.py` next to lesson 02, and so on. The
docstrings in those files explain the maths.

## Results so far (Apple M-series laptop)

* **Architecture check (lesson 02):** our model loaded with the official classifier
  weights gives the same logits as Prior Labs' `TabPFNV2` to within 3e-13 (float64), on
  tables with NaN, inf, constant columns, odd column counts and batches of datasets.
  The same holds for the regressor (lesson 05).
* **Zero training on the real data:** our rebuilt model with the released weights gets
  0.971 on breast cancer and 0.981 on wine from a single forward pass.
* **Decoding after each block (lesson 02):** if you read predictions out of blocks 1–8,
  test accuracy stays at 0.37 (chance level for this split). It jumps to 0.94 at block 9.
  Test rows put 95% of their final-layer attention on training rows that share their
  label (base rate 53%).
* **PFN ≈ Bayes (lesson 03A):** after a few minutes of training, the PFN's predicted
  probabilities are closer to the exact posterior predictive than maximum-likelihood
  logistic regression for small n (see the table the lesson prints).
* **Mini pretraining (lesson 03B):** a 0.93M-parameter model trained for 3,000 steps
  (15 min on MPS, ~96k synthetic datasets), never shown real data, scored
  iris 0.89 / wine 0.85 / breast cancer 0.89. The released 7.2M model, trained on
  ~130M datasets, scores 1.00 / 1.00 / 0.96. Accuracy on real data was still rising
  when training stopped.
* **Ensemble (lesson 04):** our simplified 8-view ensemble reproduces the official
  `TabPFNClassifier(n_estimators=8)` to within about 0.01 log-loss on 5 datasets.
* **Regression (lesson 05):** RMSE on diabetes is 55.9 for a single forward pass,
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
   retrain (lesson 03B) and see which real datasets get better or worse.
2. **Scale:** how close does a longer or larger run of lesson 03B get to the released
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
  `src/tabpfn/architectures/tabpfn_v2.py` and the bar-distribution head, and the lessons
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
