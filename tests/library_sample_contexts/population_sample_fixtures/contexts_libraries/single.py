from __future__ import annotations

import torch

from .base import ContextProfile, make_context_pair
from .flags import ContextFlags

_NUCLEAR = ("zfs", "product")

PROFILES: dict[str, ContextProfile] = {
    # ordinary
    "two_electron": ContextProfile(),
    "three_electron": ContextProfile(),
    "four_electron": ContextProfile(thermal=(400.0, 1_500.0)),
    "electron_pair_nitrogen": ContextProfile(bases=_NUCLEAR),
    "manganese": ContextProfile(thermal=(300.0, 1_200.0), bases=_NUCLEAR),
    "spin_three_halves_pair": ContextProfile(),
    # degenerate
    "tetrahedral_cluster": ContextProfile(thermal=(400.0, 1_500.0)),
    "spin_one_triangle": ContextProfile(thermal=(300.0, 1_200.0)),
    "spin_half_triangle": ContextProfile(),
    "central_site_cluster": ContextProfile(thermal=(400.0, 1_500.0)),
}


def _make_generator(name: str, profile: ContextProfile):
    def generator(sample, rng, flags: ContextFlags = ContextFlags(), *,
                  dtype=torch.float64, device="cpu"):
        return make_context_pair(sample, rng, flags, profile, dtype=dtype, device=device)
    generator.__name__ = f"make_{name}_contexts"
    generator.__doc__ = f"Context pair generator for the '{name}' sample."
    return generator


SINGLE_CONTEXT_GENERATORS = {n: _make_generator(n, p) for n, p in PROFILES.items()}
