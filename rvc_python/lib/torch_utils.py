"""PyTorch compatibility helpers (including PyTorch 2.6+ weights_only defaults)."""

from contextlib import contextmanager
import inspect
import torch

_TORCH_LOAD_HAS_WEIGHTS_ONLY = "weights_only" in inspect.signature(torch.load).parameters


def torch_load_compat(path, map_location="cpu", weights_only=False, **kwargs):
    """Load a checkpoint safely across PyTorch <2.6 and >=2.6."""
    if _TORCH_LOAD_HAS_WEIGHTS_ONLY and "weights_only" not in kwargs:
        kwargs["weights_only"] = weights_only
    return torch.load(path, map_location=map_location, **kwargs)


@contextmanager
def allow_unsafe_torch_load():
    """Temporarily default torch.load(..., weights_only=False) for legacy loaders like fairseq."""
    if not _TORCH_LOAD_HAS_WEIGHTS_ONLY:
        yield
        return

    original_load = torch.load

    def _patched_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return original_load(*args, **kwargs)

    torch.load = _patched_load
    try:
        yield
    finally:
        torch.load = original_load


def jit_script_compat(fn):
    """Apply torch.jit.script when available, otherwise return the eager function."""
    script_fn = getattr(getattr(torch, "jit", None), "script", None)
    if callable(script_fn):
        return script_fn(fn)
    return fn

