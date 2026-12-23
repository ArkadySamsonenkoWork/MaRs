from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .flags import BASES, ContextFlags


@dataclass(frozen=True)
class ContextProfile:
    """Random-parameter ranges (all rates in s^-1) and allowed bases of one sample."""
    thermal: tuple[float, float] = (500.0, 2_000.0)
    driven: tuple[float, float] = (10.0, 120.0)
    dephasing: tuple[float, float] = (300.0, 900.0)
    loss: tuple[float, float] = (20.0, 100.0)
    dirichlet: float = 1.3
    bases: tuple[str, ...] = BASES


@dataclass(frozen=True)
class ContextPair:
    first: object
    second: object
    first_basis: str
    second_basis: str
    flags: ContextFlags

    @property
    def has_decay(self) -> bool:
        return self.flags.has_decay

    @property
    def contexts(self):
        return self.first, self.second

    def __iter__(self):
        return iter(self.contexts)


def _rates(rng, d, lo, hi, dtype, device):
    """Fully connected, symmetric, positive jump rates."""
    a = rng.uniform(lo, hi, size=(d, d))
    a = (a + a.T) * 0.5
    np.fill_diagonal(a, 0.0)
    return torch.tensor(a, dtype=dtype, device=device)


def _vec(rng, d, lo, hi, dtype, device):
    return torch.tensor(rng.uniform(lo, hi, d), dtype=dtype, device=device)


def _basis_for_direct_sum(sample, components, basis):
    """Direct-sum basis built from the components' native bases."""
    if basis == "zfs":
        return "zfs"
    method = {"multiplet": "get_spin_multiplet_basis",
              "product": "get_product_state_basis"}[basis]
    F = sample.get_hamiltonian_terms()[0]
    count = F.shape[0] if F.ndim == 3 else 1
    blocks = []
    for comp in components:
        v = torch.as_tensor(getattr(comp, method)())
        if v.ndim == 2:
            v = v.unsqueeze(0)
        if v.ndim == 4 and v.shape[-3] == 1:
            v = v.squeeze(-3)
        if v.ndim != 3:
            raise ValueError(f"Unexpected {basis} basis shape: {tuple(v.shape)}")
        if v.shape[0] not in (1, count):
            raise ValueError("Component basis has incompatible orientations")
        blocks.append(v.expand(count, -1, -1))
    dim = sum(b.shape[-1] for b in blocks)
    target = torch.zeros(count, 1, dim, dim, dtype=F.dtype, device=F.device)
    off = 0
    for b in blocks:
        w = b.shape[-1]
        target[:, 0, off:off + w, off:off + w] = b.to(F.dtype)
        off += w
    return target


def make_context_pair(sample, rng, flags: ContextFlags = ContextFlags(),
                      profile: ContextProfile = ContextProfile(), *,
                      bases: tuple[str, str] | None = None,
                      direct_sum_components=None,
                      dtype=torch.float64, device="cpu") -> ContextPair:
    """Two contexts for ONE sample.

    Context a carries the normalized initial populations (and decay if
    flags.has_decay); context b has none, so ``a + b`` never doubles them.
    Both carry independent thermal (if flags.has_thermal), driven and
    dephasing channels.
    """
    from mars import population

    device = torch.device(device)
    d = int(sample.get_hamiltonian_terms()[0].shape[-1])
    if d < 2:
        raise ValueError("Need a system with at least two states")
    if bases is None:
        bases = flags.resolve_bases(rng, profile.bases)

    def basis_arg(b):
        return b if direct_sum_components is None else _basis_for_direct_sum(sample, direct_sum_components, b)

    def thermal():
        return _rates(rng, d, *profile.thermal, dtype, device) if flags.has_thermal else None

    p = torch.tensor(rng.dirichlet(np.ones(d) * profile.dirichlet), dtype=dtype, device=device)
    shared = dict(sample=sample, enforce_secularity=flags.secular, dtype=dtype, device=device)
    a = population.Context(
        basis=basis_arg(bases[0]), init_populations=p,
        thermal_rates=thermal(), driven_rates=_rates(rng, d, *profile.driven, dtype, device),
        dephasing=_vec(rng, d, *profile.dephasing, dtype, device),
        decay_rates=_vec(rng, d, *profile.loss, dtype, device) if flags.has_decay else None,
        **shared)
    b = population.Context(
        basis=basis_arg(bases[1]),
        thermal_rates=thermal(), driven_rates=_rates(rng, d, *profile.driven, dtype, device),
        dephasing=_vec(rng, d, *profile.dephasing, dtype, device), **shared)
    return ContextPair(a, b, bases[0], bases[1], flags)
