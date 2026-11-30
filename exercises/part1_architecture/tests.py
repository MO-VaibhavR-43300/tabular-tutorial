"""
Tests for Part 1. Each `test_xxx(user_obj)` is called right after the matching exercise.

* Exact tests compare against the reference answer key `tfs.model` (and, for the last one, against the
  OFFICIAL TabPFN module) in float64 on CPU. Modules are compared with the same random weights on both sides,
  since a fresh TabPFN block is the identity + LayerNorm and would hide bugs.
* Behaviour tests check the property the exercise is about (e.g. test rows cannot influence each other).
"""

import copy

import torch
import torch.nn.functional as Fn

import tfs.model as ref
from tfs import course
from tfs.course import assert_close, ok

F64 = torch.float64


def _pair(user_cls, ref_cls, args, seed):
    """(user module, reference module) in float64 with identical random weights."""
    r = course.randomise_(ref_cls(*args).double(), seed)
    u = user_cls(*args).double()
    u.load_state_dict(r.state_dict())
    return u.eval(), r.eval()


@torch.no_grad()
def test_nan_inf_indicator(fn):
    x = torch.tensor([[float("nan"), float("inf"), float("-inf"), 1.0, 0.0, -3.5]], dtype=F64)
    out = fn(x)
    assert out.shape == x.shape, f"shape {tuple(out.shape)} != {tuple(x.shape)}"
    assert out.dtype == x.dtype, f"dtype changed from {x.dtype} to {out.dtype}"
    expected = torch.tensor([[-2.0, 2.0, 4.0, 0.0, 0.0, 0.0]], dtype=F64)
    assert torch.equal(out, expected), (
        f"expected {expected.tolist()} for [nan, inf, -inf, 1, 0, -3.5], got {out.tolist()}"
    )
    xf = torch.randn(5, 3, 4)
    xf[torch.rand(5, 3, 4) < 0.3] = float("nan")
    xf[0, 0, 0] = float("-inf")
    xf[1, 1, 1] = float("inf")
    assert out.dtype == F64 and fn(xf).dtype == torch.float32, "output dtype must follow the input dtype"
    assert torch.equal(fn(xf), ref.nan_inf_indicator(xf)), "differs from the reference on a random float32 tensor"
    ok("1.1 nan_inf_indicator: correct values, shape and dtype")


@torch.no_grad()
def test_impute(fn):
    x, _ = course.make_test_table(R=40, N=30, C=5, B=2)  # has NaN, +inf, -inf cells
    x[0, 0, 1] = float("nan")  # a NaN in a TRAIN row
    x0 = x.clone()
    out, flags = fn(x, 30)
    assert torch.allclose(x, x0, rtol=0, atol=0, equal_nan=True), "impute modified its input in place"
    assert out.shape == x.shape and flags.shape == x.shape, f"expected two {tuple(x.shape)} tensors"
    assert torch.equal(flags, ref.nan_inf_indicator(x)), (
        "flags differ from nan_inf_indicator(x): take them BEFORE imputing (afterwards every flag would be 0)"
    )
    assert torch.isfinite(out).all(), "output still contains NaN/inf"
    want, _ = ref.impute(x, 30)
    assert_close(out, want, 1e-12, "impute")
    x2 = x.clone()
    x2[35, 0, 1] = 1e6  # a finite TEST value in the same column
    assert out[0, 0, 1] == fn(x2, 30)[0][0, 0, 1], "the imputed value changed with a TEST cell: use the train rows only"
    allnan = torch.full((6, 1), float("nan"), dtype=F64)
    assert torch.equal(fn(allnan, 4)[0], torch.zeros(6, 1, dtype=F64)), "a column with no finite train value -> 0"
    ok("1.2a impute: flags taken first, train-mean imputation, no test leakage")


@torch.no_grad()
def test_standardise(fn):
    x = torch.randn(50, 3, 4, generator=torch.Generator().manual_seed(11), dtype=F64) * 5 + 2
    x[:, 0, 1] = 7.0  # constant column
    x[:30, 1, 2] = -1.0  # constant over the train rows only
    out = fn(x.clone(), 30)
    assert out.shape == x.shape, f"expected {tuple(x.shape)}, got {tuple(out.shape)}"
    assert torch.isfinite(out).all(), "NaN/inf in the output: a zero train std must become 1"
    assert_close(out, ref.standardise(x, 30), 1e-12, "standardise")
    live = out[:30, 2]
    assert live.mean(0).abs().max() < 1e-9 and (live.std(0) - 1).abs().max() < 1e-6, (
        "train rows should have mean 0 and (unbiased) std 1"
    )
    x2 = x.clone()
    x2[40] += 100
    assert torch.equal(fn(x2, 30)[:30], out[:30]), (
        "train rows changed when only a TEST row changed: use train stats only"
    )
    one = fn(x.clone(), 1)
    assert torch.isfinite(one).all(), "with n_train=1 the sample std is NaN: use std = 1"
    assert_close(one, ref.standardise(x, 1), 1e-12, "standardise with n_train=1")
    ok("1.2b standardise: train mean/std only, constant columns and n_train=1 handled")


@torch.no_grad()
def test_encode_features(fn):
    for C, B in course.TABLE_CASES:
        x, _ = course.make_test_table(R=120, N=80, C=C, B=B)
        x0 = x.clone()
        out = fn(x, 80, 2)
        want = ref.encode_features(x.clone(), 80, 2)
        assert out.shape == want.shape, (
            f"C={C}, B={B}: shape {tuple(out.shape)}, expected (R, B, G, 2F) = {tuple(want.shape)} (pad C to a multiple of F first)"
        )
        assert torch.allclose(x, x0, rtol=0, atol=0, equal_nan=True), "encode_features modified its input in place"
        assert torch.isfinite(out).all(), f"C={C}, B={B}: output still contains NaN/inf (impute them)"
        assert_close(out, want, 1e-12, f"encode_features(C={C}, B={B})")
    # statistics must come from the train rows only: changing a test cell may not change any train row
    x, _ = course.make_test_table(R=120, N=80, C=6, B=1)
    x2 = x.clone()
    x2[100, 0, 2] = 1e6
    a = fn(x, 80, 2)
    b = fn(x2, 80, 2)
    assert torch.equal(a[:80], b[:80]), (
        "train-row encodings changed when only a TEST cell changed: statistics must use the train rows only"
    )
    # a column constant over the TRAIN rows but varying in the TEST rows: train std is 0, so it must be replaced by 1
    x, _ = course.make_test_table(R=120, N=80, C=4, B=1)
    x[:80, 0, 1] = 2.0
    out = fn(x, 80, 2)
    assert torch.isfinite(out).all() and out.abs().max() < 1e3, (
        f"a column that is constant over the train rows (std 0) gave max |value| {out.abs().max().item():.2g}: "
        "replace a zero train std by 1 before dividing"
    )
    assert_close(out, ref.encode_features(x.clone(), 80, 2), 1e-12, "encode_features with a train-constant column")
    # a single train row: the (N-1) std is undefined, the reference uses std = 1
    x, _ = course.make_test_table(R=20, N=1, C=4, B=1)
    out = fn(x, 1, 2)
    assert torch.isfinite(out).all(), "with n_train=1 the sample std is NaN: use std = 1 when n_train <= 1"
    assert_close(out, ref.encode_features(x.clone(), 1, 2), 1e-12, "encode_features with n_train=1")
    ok(
        "1.2c encode_features (given + yours): matches the reference on NaN/inf, constant and train-constant columns, odd C, B>1, n_train=1"
    )


@torch.no_grad()
def test_encode_targets(fn):
    y = torch.tensor([[2.0, 0.0], [9.0, 1.0], [5.0, 1.0], [5.0, 0.0], [2.0, 1.0], [9.0, 1.0]], dtype=F64)  # N=6, B=2
    y0 = y.clone()
    out = fn(y, 9, True)
    assert out.shape == (9, 2, 2), f"expected (R, B, 2) = (9, 2, 2), got {tuple(out.shape)}"
    assert torch.equal(y, y0), "encode_targets modified y_NB in place"
    assert out[:6, 0, 0].tolist() == [0.0, 2.0, 1.0, 1.0, 0.0, 2.0], (
        f"labels {{2,5,9}} must be re-indexed by rank to {{0,1,2}}; dataset 0 gave {out[:6, 0, 0].tolist()}"
    )
    assert out[:6, 1, 0].tolist() == [0.0, 1.0, 1.0, 0.0, 1.0, 1.0], (
        f"dataset 1 re-indexing wrong: {out[:6, 1, 0].tolist()}"
    )
    assert (out[:6, :, 1] == 0).all(), "train rows must have flag 0"
    assert (out[6:, :, 1] == -2.0).all(), "test rows are 'missing': flag must be -2 (NAN_INDICATOR)"
    # a class that never appears in train (here class 1) just disappears from the id space
    y_gap = torch.tensor([[0.0], [2.0], [2.0], [0.0]], dtype=F64)
    assert fn(y_gap, 5, True)[:4, 0, 0].tolist() == [0.0, 1.0, 1.0, 0.0], "labels {0, 2} must become {0, 1}"
    # exact match with the reference, classification and regression, B>1
    g = torch.Generator().manual_seed(1)
    for yy, cls in [
        (torch.randint(0, 4, (30, 3), generator=g).to(F64) * 3 + 1, True),
        (torch.randn(30, 3, generator=g, dtype=F64), False),
    ]:
        assert_close(
            fn(yy.clone(), 45, cls),
            ref.encode_targets(yy.clone(), 45, cls),
            1e-12,
            f"encode_targets(is_classification={cls})",
        )
    ok("1.3 encode_targets: rank re-indexing, test rows marked missing, matches the reference")


@torch.no_grad()
def test_attend(cls):
    E, H = 48, 6
    D = E // H
    g = torch.Generator().manual_seed(0)
    mha = cls(E, H).double()
    for Hk in (H, 1):
        q = torch.randn(2, 5, H, D, generator=g, dtype=F64)
        k = torch.randn(2, 7, Hk, D, generator=g, dtype=F64)
        v = torch.randn(2, 7, Hk, D, generator=g, dtype=F64)
        out = mha.attend(q, k, v)
        assert out.shape == (2, 5, E), f"Hk={Hk}: expected (batch, Lq, H*D) = (2, 5, {E}), got {tuple(out.shape)}"
        want = (
            Fn.scaled_dot_product_attention(
                q.transpose(1, 2), k.expand(-1, -1, H, -1).transpose(1, 2), v.expand(-1, -1, H, -1).transpose(1, 2)
            )
            .transpose(1, 2)
            .flatten(2)
        )
        assert_close(out, want, 1e-12, f"attend (Hk={Hk})")
    ok("1.4 attend: matches scaled_dot_product_attention for H and for a single shared K/V head")


@torch.no_grad()
def test_feature_attention(cls):
    E, H = 48, 6
    user, want = _pair(cls, ref.FeatureAttention, (E, H), 1)
    x = torch.randn(10, 5, E, generator=torch.Generator().manual_seed(2), dtype=F64)
    out = user(x)
    assert out.shape == x.shape, f"expected {tuple(x.shape)}, got {tuple(out.shape)}"
    assert_close(out, want(x), 1e-12, "FeatureAttention.forward")
    perm = torch.tensor([3, 0, 4, 1, 2])
    assert_close(user(x[:, perm]), out[:, perm], 1e-12, "FeatureAttention equivariance to column order")
    ok("1.5 FeatureAttention: matches the reference; permuting columns permutes the output (no positional information)")


@torch.no_grad()
def test_item_attention(cls):
    E, H, N, R = 48, 6, 7, 11
    user, want = _pair(cls, ref.ItemAttention, (E, H), 2)
    g = torch.Generator().manual_seed(3)
    x = torch.randn(4, R, E, generator=g, dtype=F64)  # (B*C, R, E)
    out = user(x, N)
    assert out.shape == x.shape, f"expected {tuple(x.shape)}, got {tuple(out.shape)}"
    assert_close(out, want(x, N), 1e-12, "ItemAttention.forward vs the reference")

    # behaviour 1: perturb ONE test row j; only that row's own output may move
    for j in (0, R - N - 1):
        x2 = x.clone()
        x2[:, N + j] += torch.randn(4, E, generator=g, dtype=F64)
        out2 = user(x2, N)
        others = [i for i in range(R) if i != N + j]
        assert torch.equal(out2[:, others], out[:, others]) or (out2[:, others] - out[:, others]).abs().max() < 1e-12, (
            f"perturbing test row {j} changed the output of other rows (max change "
            f"{(out2[:, others] - out[:, others]).abs().max():.2e}): test rows must not see each other, and train rows must not see test rows"
        )
        assert (out2[:, N + j] - out[:, N + j]).abs().max() > 1e-6, (
            "a test row's own output should depend on its own query"
        )
    # behaviour 2: perturbing a TRAIN row must change test outputs (test rows do read the train rows)
    x3 = x.clone()
    x3[:, 2] += 1.0
    assert (user(x3, N)[:, N:] - out[:, N:]).abs().max() > 1e-6, "test rows should depend on the train rows"
    # behaviour 3: no test rows at all is fine
    assert user(x[:, :N], N).shape == (4, N, E), "N == R (no test rows) should work"
    ok("1.6 ItemAttention: matches the reference; test rows only read train rows; train rows ignore test rows")


@torch.no_grad()
def test_block(cls):
    E, H, N = 48, 6, 7
    user, want = _pair(cls, ref.Block, (E, H), 4)
    x = torch.randn(2, 11, 4, E, generator=torch.Generator().manual_seed(5), dtype=F64)  # (B, R, C, E)
    out = user(x, N)
    assert out.shape == x.shape, f"expected {tuple(x.shape)}, got {tuple(out.shape)}"
    assert_close(out, want(x, N), 1e-11, "Block.forward vs the reference (random weights)")
    fresh = cls(E, H).double().eval()  # default init: output projections are zero
    h = fresh(x, N)
    lnx = Fn.layer_norm(x, (E,))
    assert (h - lnx).abs().max() < 1e-3, (
        f"a freshly initialised block should be (almost exactly) LayerNorm(x): max |diff| {(h - lnx).abs().max():.2e}"
    )
    ok("1.7 Block: matches the reference with random weights; a freshly initialised block is just LayerNorm(x)")


@torch.no_grad()
def test_model(cls):
    cfg = ref.Config(emsize=32, nlayers=3, nhead=4, n_out=5)
    user, want = _pair(cls, ref.TabPFNFromScratch, (cfg,), 6)
    ci = user.column_identity(5, "cpu", F64)
    assert ci.shape == (5, 32), f"column_identity should be (G, E) = (5, 32), got {tuple(ci.shape)}"
    assert_close(ci, want.column_identity(5, "cpu", F64), 1e-12, "column_identity")
    assert_close(user.column_identity(5, "cpu", F64), ci, 0, "column_identity must be deterministic (fixed seed)")
    for C, B in course.TABLE_CASES:
        x, y = course.make_test_table(R=120, N=80, C=C, B=B)
        G = -(-C // cfg.features_per_group)
        grid = user.embed(x, y)
        assert grid.shape == (B, 120, G + 1, 32), (
            f"C={C}, B={B}: embed should give (B, R, T, E) = {(B, 120, G + 1, 32)}, got {tuple(grid.shape)}"
        )
        assert_close(grid, want.embed(x, y), 1e-12, f"embed(C={C}, B={B})")
        out = user(x, y)
        assert out.shape == (40, B, 5), (
            f"C={C}, B={B}: expected logits (M, B, n_out) = (40, {B}, 5), got {tuple(out.shape)}"
        )
        assert_close(out, want(x, y), 1e-9, f"forward(C={C}, B={B})")
    ok(
        "1.8 TabPFNFromScratch: column identities, token grid and logits match the reference (NaN/inf, constant column, odd C, B>1)"
    )


@torch.no_grad()
def test_split_qkv(fn):
    H, D, E = 6, 8, 48
    w = torch.randn(3, H, D, E, generator=torch.Generator().manual_seed(7), dtype=F64)
    mats = fn(w)
    assert len(mats) == 3 and all(m.shape == (H * D, E) for m in mats), f"expected three ({H * D}, {E}) matrices"
    x = torch.randn(5, E, generator=torch.Generator().manual_seed(8), dtype=F64)
    for j, m in enumerate(mats):
        official = torch.einsum("...e,hde->...hd", x, w[j])  # how the official code applies the fused weight
        mine = (x @ m.T).unflatten(-1, (H, D))  # how nn.Linear + split would
        assert_close(mine, official, 1e-12, f"projection {'qkv'[j]}")
    ok("1.9a split_qkv: same projections as the fused official weight")


@torch.no_grad()
def test_fold_w_out(fn):
    H, D, E = 6, 8, 48
    w = torch.randn(H, D, E, generator=torch.Generator().manual_seed(9), dtype=F64)
    m = fn(w)
    assert m.shape == (E, H * D), f"expected nn.Linear layout (out, in) = ({E}, {H * D}), got {tuple(m.shape)}"
    heads = torch.randn(5, H, D, generator=torch.Generator().manual_seed(10), dtype=F64)
    official = torch.einsum("...hd,hde->...e", heads, w)
    mine = heads.flatten(-2) @ m.T
    assert_close(mine, official, 1e-12, "output projection")
    ok("1.9b fold_w_out: same output projection as the fused official weight")


@torch.no_grad()
def test_matches_official(cls):
    ck = course.load_ckpt()
    off, against = course.official_arch(), "the OFFICIAL TabPFN"
    if (
        off is None
    ):  # tfs.model is checked equal to the official model in lesson 02 / archive, so it is a faithful stand-in
        from tfs.model import TabPFNFromScratch

        off = TabPFNFromScratch(course.config_from_ckpt(ck)).load_official_checkpoint(ck["state_dict"])
        against = "the tfs reference model (official `tabpfn` not importable)"
    ours = cls(course.config_from_ckpt(ck)).load_official_checkpoint(ck["state_dict"]).double().eval()
    off = copy.deepcopy(off).double().eval()
    worst = 0.0
    for C, B in course.TABLE_CASES:
        x, y = course.make_test_table(R=120, N=80, C=C, B=B, n_classes=3)
        a, b = ours(x, y), off(x, y)
        assert a.shape == b.shape, f"C={C}, B={B}: shape {tuple(a.shape)} vs official {tuple(b.shape)}"
        assert_close(a, b, 1e-9, f"logits (C={C}, B={B}) vs {against}")
        worst = max(worst, (a - b).abs().max().item())
    ok(f"1.9 your model reproduces the logits of {against} (float64, max |diff| = {worst:.1e}). Part 1 complete!")
