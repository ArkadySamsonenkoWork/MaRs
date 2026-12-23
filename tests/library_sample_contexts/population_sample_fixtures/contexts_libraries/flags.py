from __future__ import annotations

from dataclasses import dataclass

import numpy as np

BASES = ("multiplet", "zfs", "product")


@dataclass(frozen=True)
class ContextFlags:
    """Switches shared by every context generator.

    has_decay:   add external decay (loss) rates to the first context.
    has_thermal: give both contexts thermal relaxation rates. If False the
                 thermal channel is None (driven + dephasing stay on), so the
                 stationary state is no longer fixed by temperature.
    secular:     pass ``enforce_secularity`` to ``population.Context``.
    basis:       None            -> two different random bases per pair,
                 "zfs" (str)     -> both contexts use that basis,
                 ("zfs", "product") -> basis of context a, context b.
    """
    has_decay: bool = False
    has_thermal: bool = True
    secular: bool = False
    basis: str | tuple[str, str] | None = None

    def resolve_bases(self, rng: np.random.Generator,
                      allowed: tuple[str, ...] = BASES) -> tuple[str, str]:
        if self.basis is None:
            perm = [str(b) for b in rng.permutation(allowed)]
            return (perm[0], perm[1] if len(perm) > 1 else perm[0])
        pair = (self.basis, self.basis) if isinstance(self.basis, str) else tuple(self.basis)
        if len(pair) != 2:
            raise ValueError("basis must be a string or a pair of strings")
        for b in pair:
            if b not in BASES:
                raise ValueError(f"Unknown basis {b!r}; choose from {BASES}")
            if b not in allowed:
                raise ValueError(f"Basis {b!r} is not allowed for this sample (allowed: {allowed})")
        return pair
