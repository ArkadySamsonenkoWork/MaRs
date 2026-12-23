"""One context generator per composite sample, keyed by the sample's name.

Returns a ContextSet: a ContextPair for each of sample_1, sample_2,
sample_mul and sample_direct_sum. The direct-sum pair is built on the
components' native bases.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .base import BASES, ContextPair, ContextProfile, make_context_pair
from .flags import ContextFlags


@dataclass(frozen=True)
class ContextSet:
    sample_1: ContextPair
    sample_2: ContextPair
    sample_mul: ContextPair
    sample_direct_sum: ContextPair

    @property
    def pairs(self):
        return self.sample_1, self.sample_2, self.sample_mul, self.sample_direct_sum

    def __iter__(self):
        return iter(self.pairs)


COMPOSITE_PROFILES: dict[str, ContextProfile] = {
    "pair_half_half": ContextProfile(),
    "triple_half_1_2": ContextProfile(),
    "quad_half_2_2": ContextProfile(thermal=(400.0, 1_500.0)),
    "triple_one_plus_half_pair": ContextProfile(thermal=(400.0, 1_500.0)),
    "quad_mixed_2_2": ContextProfile(thermal=(300.0, 1_200.0)),
}


def _make_generator(name: str, profile: ContextProfile):
    def generator(case, rng, flags: ContextFlags = ContextFlags(), *,
                  dtype=torch.float64, device="cpu") -> ContextSet:
        if flags.basis is None:
            # cycle through the bases so all of them are covered across the 4 samples
            perm = [str(b) for b in rng.permutation(BASES)]
            bases = [(perm[i % 3], perm[(i + 1) % 3]) for i in range(4)]
        else:
            bases = [flags.resolve_bases(rng)] * 4
        pairs = [
            make_context_pair(
                s, rng, flags, profile, bases=bases[i],
                direct_sum_components=(case.sample_1, case.sample_2) if i == 3 else None,
                dtype=dtype, device=device)
            for i, s in enumerate(case.samples)
        ]
        return ContextSet(*pairs)
    generator.__name__ = f"make_{name}_contexts"
    generator.__doc__ = f"ContextSet generator for the composite '{name}' sample."
    return generator


COMPOSITE_CONTEXT_GENERATORS = {n: _make_generator(n, p) for n, p in COMPOSITE_PROFILES.items()}
