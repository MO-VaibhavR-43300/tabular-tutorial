"""
Shared helpers for the exercise tests (and for the notebooks' setup cells).

Conventions
-----------
* Exact comparisons against `tfs` or the official TabPFN run in float64 on CPU
  (MPS has no float64; float32 would only tell us about rounding, not about logic).
* Every helper that needs the official `tabpfn` package degrades gracefully: `official_arch()`
  returns None if it cannot be imported, and tests print a skip message instead of failing.
"""
from __future__ import annotations

import functools
from pathlib import Path

import torch


def _headless_unless_notebook():
    """Outside Jupyter/IPython, plt.show() would open blocking windows: draw to files only."""
    try:
        get_ipython  # noqa: B018 - defined as a builtin only inside IPython
    except NameError:
        import matplotlib
        matplotlib.use("Agg")


_headless_unless_notebook()

REPO_ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_DIR = REPO_ROOT / "weights"
CLF_CKPT = WEIGHTS_DIR / "tabpfn-v2-classifier.ckpt"
REG_CKPT = WEIGHTS_DIR / "tabpfn-v2-regressor.ckpt"

# (n_columns, batch) cases from lesson 02: odd C (padding), single column, batches.
TABLE_CASES = [(7, 2), (4, 1), (1, 1), (20, 3)]


def ok(msg):
    print(f"✅ {msg}")


def skip(msg):
    print(f"⏭️  skipped: {msg}")


def assert_close(a, b, atol, what="output"):
    """allclose with an error message that says how wrong we are and where."""
    assert a.shape == b.shape, f"{what}: shape {tuple(a.shape)} != expected {tuple(b.shape)}"
    err = (a - b).abs()
    assert torch.allclose(a, b, atol=atol, rtol=0), (
        f"{what} does not match the reference: max |diff| = {err.max().item():.3e} "
        f"(tolerance {atol:.0e}), {int((err > atol).sum())} of {err.numel()} entries off"
    )


@functools.lru_cache(maxsize=None)
def load_ckpt(path=CLF_CKPT):
    assert Path(path).exists(), (
        f"{path} not found. Download the weights first: `.venv/bin/python lesson_00_get_and_inspect_release.py` "
        "(or run Part 0)."
    )
    return torch.load(path, map_location="cpu", weights_only=False)


def config_from_ckpt(ck=None):
    """tfs.model.Config with the hyperparameters stored in the released classifier checkpoint."""
    from tfs.model import Config
    c = (ck or load_ckpt())["config"]
    return Config(emsize=c["emsize"], nlayers=c["nlayers"], nhead=c["nhead"],
                  features_per_group=c["features_per_group"], n_out=c["max_num_classes"], is_classification=True)


@functools.lru_cache(maxsize=None)
def official_arch():
    """Prior Labs' TabPFNV2 module with the released classifier weights (eval mode, float32), or None."""
    try:
        from tabpfn.architectures import tabpfn_v2 as official_mod
    except Exception:
        return None
    ck = load_ckpt()
    cfg, _ = official_mod.parse_config(ck["config"])
    net = official_mod.get_architecture(cfg)
    net.load_state_dict(ck["state_dict"])
    return net.eval()


def randomise_(module, seed=0, std=0.15):
    """Overwrite every parameter with N(0, std^2) noise.

    Freshly initialised TabPFN blocks have zero output projections (each block is the identity
    plus LayerNorm), so a test on default weights would not exercise attention or the MLP at all.
    """
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in module.parameters():
            p.copy_(torch.randn(p.shape, generator=g, dtype=torch.float64).to(p.dtype) * std)
    return module


def make_test_table(R=120, N=80, C=7, B=2, n_classes=3, seed=0):
    """A deliberately awkward table: a constant column, ~5% NaN, one +inf, one -inf, integer-ish labels.

    Returns x (R, B, C) float64 and y (N, B) float64 with labels in 0..n_classes-1.
    """
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(R, B, C, generator=g, dtype=torch.float64)
    x[:, :, min(3, C - 1)] = 1.0                                    # constant column -> must be dropped
    x[torch.rand(R, B, C, generator=g) < 0.05] = float("nan")
    x[5, 0, 0] = float("inf")
    x[6, -1, -1] = float("-inf")
    w = torch.randn(C, generator=g, dtype=torch.float64)
    z = torch.nan_to_num(x[:N], posinf=0.0, neginf=0.0) @ w         # (N, B)
    cuts = torch.quantile(z.flatten(), torch.linspace(0, 1, n_classes + 1, dtype=torch.float64)[1:-1])
    y = torch.bucketize(z, cuts).to(torch.float64)
    return x, y


def load_from_part(part_dir, name, use_solutions=False):
    """Run `part_dir`'s exercises.py (YOUR code) or solutions.py (reference code) and return the object `name` from it.

    Used by the USE_MY_MODEL / USE_MY_PRIOR switches in Part 3. Costs a few seconds (the whole part
    file runs, tests included, with its output hidden). Restores global state the part file changes
    (cwd, sys.path, the `tests` module cache, torch autograd mode).
    """
    import contextlib
    import io
    import os
    import runpy
    import sys

    part = Path(part_dir)
    if not part.is_absolute():
        part = (Path(__file__).resolve().parent / part).resolve()
    script = part / ("solutions.py" if use_solutions else "exercises.py")
    saved = dict(cwd=os.getcwd(), path=list(sys.path), tests=sys.modules.pop("tests", None), grad=torch.is_grad_enabled())
    buf = io.StringIO()
    try:
        os.chdir(part)
        sys.path.insert(0, str(part))
        with contextlib.redirect_stdout(buf):
            ns = runpy.run_path(str(script), run_name="__loaded_part__")
    except (NotImplementedError, AssertionError) as e:
        kind = "has an unimplemented exercise" if isinstance(e, NotImplementedError) else "has a failing test"
        raise RuntimeError(
            f"❌ {script.relative_to(Path(__file__).resolve().parents[1])} {kind}: {type(e).__name__}: {e}\n"
            f"   Finish {part.name} first (every test cell there must pass), or set the USE_MY_* switch to False "
            "to use the reference implementation in tfs/.") from None
    finally:
        os.chdir(saved["cwd"]); sys.path[:] = saved["path"]
        sys.modules.pop("tests", None)
        if saved["tests"] is not None:
            sys.modules["tests"] = saved["tests"]
        torch.set_grad_enabled(saved["grad"])
    print(f"loaded `{name}` from {script.relative_to(Path(__file__).resolve().parents[1])}")
    return ns[name]
