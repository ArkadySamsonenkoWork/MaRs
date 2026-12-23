import numpy as np
import torch

from .flags import BASES, ContextFlags
from .base import ContextPair, ContextProfile, make_context_pair
from .single import SINGLE_CONTEXT_GENERATORS, PROFILES
from .composite import COMPOSITE_CONTEXT_GENERATORS, COMPOSITE_PROFILES, ContextSet

CONTEXT_GENERATORS = {**SINGLE_CONTEXT_GENERATORS, **COMPOSITE_CONTEXT_GENERATORS}


def make_contexts(name: str, sample, rng: np.random.Generator,
                  flags: ContextFlags | None = None, *,
                  dtype=torch.float64, device="cpu"):
    """ContextPair for a single sample, ContextSet for a composite SampleCase."""
    if name not in CONTEXT_GENERATORS:
        raise KeyError(f"No context generator for {name!r}. Known: {list(CONTEXT_GENERATORS)}")
    return CONTEXT_GENERATORS[name](sample, rng, flags or ContextFlags(), dtype=dtype, device=device)
