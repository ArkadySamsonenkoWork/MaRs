from __future__ import annotations

from dataclasses import dataclass
import typing as tp

import numpy as np
import torch
from .. import population, spin_model

from .relaxation_parameters import (
    RelaxationParameterGenerator, RelaxationParameters,
    RelaxationRanges, RelaxationSettings,
)
from .typing import (
    context_basis_names_type, device_type, pair_basis_type, rng_type,
)

basis_names: context_basis_names_type = ("zfs", "multiplet", "zeeman", "product")


@dataclass(frozen=True)
class ContextPair:
    """Two additive contexts."""

    first: population.Context
    second: population.Context
    first_basis: str
    second_basis: str
    settings: RelaxationSettings

    @property
    def contexts(self) -> tp.Tuple[population.Context, population.Context]:
        """Return both contexts.

        :return: Two contexts.
        """
        return self.first, self.second

    def __iter__(self) -> tp.Iterator[population.Context]:
        """Iterate over the stored items.

        :return: Iterator over items.
        """
        return iter(self.contexts)


@dataclass(frozen=True)
class ContextSet:
    """Context pairs for the four composite samples."""

    sample_1: ContextPair
    sample_2: ContextPair
    sample_mul: ContextPair
    sample_direct_sum: ContextPair

    @property
    def pairs(self) -> tp.Tuple[ContextPair, ContextPair, ContextPair, ContextPair]:
        """Return the four context pairs.

        :return: Four context pairs.
        """
        return self.sample_1, self.sample_2, self.sample_mul, self.sample_direct_sum

    def __iter__(self) -> tp.Iterator[ContextPair]:
        """Iterate over the stored items.

        :return: Iterator over items.
        """
        return iter(self.pairs)


class ContextGenerator:
    """Generate reference and random contexts for a known spin dimension."""

    def __init__(
        self, sample: spin_model.SolidSample, spin_dim: int,
        ranges: tp.Optional[RelaxationRanges] = None,
        allowed_bases: context_basis_names_type = basis_names,
        dtype: tp.Optional[torch.dtype] = None, device: tp.Optional[device_type] = None) -> None:
        """Initialize the context generator for a fixed dimension.

        :param sample: Sample used to construct the context or case.
        :param spin_dim: Fixed Hilbert-space dimension.
        :param ranges: Rate intervals; None selects the defaults.
        :param allowed_bases: Permitted names for basis selection.
        :param dtype: Tensor floating-point precision.
        :param device: Computation device.
        """
        self.sample: spin_model.SolidSample = sample
        self.spin_dim: int = spin_dim
        self.dtype: torch.dtype = dtype or getattr(sample, "dtype", torch.float64)
        self.device: torch.device = torch.device(device or getattr(sample, "device", "cpu"))
        self.allowed_bases: context_basis_names_type = tuple(allowed_bases)
        if not self.allowed_bases or any(b not in basis_names for b in self.allowed_bases):
            raise ValueError("Unsupported basis name")
        self.parameters: RelaxationParameterGenerator = RelaxationParameterGenerator(spin_dim, ranges, self.dtype, self.device)

    def _context(
        self, basis: str, rates: RelaxationParameters,
        settings: RelaxationSettings,
    ) -> population.Context:
        """Construct a context from validated relaxation rates.

        :param basis: Basis name: "zfs", "multiplet", "zeeman", or "product".
        :param rates: Relaxation parameters.
        :param settings: Enabled relaxation mechanisms.
        :return: Constructed context.
        """
        if not isinstance(basis, str) or basis not in self.allowed_bases:
            raise ValueError(f"Basis {basis!r} is not allowed")
        if not isinstance(rates, RelaxationParameters):
            raise TypeError("parameters must be RelaxationParameters")
        shapes = {
            "thermal_rates": (self.spin_dim, self.spin_dim),
            "driven_rates": (self.spin_dim, self.spin_dim),
            "dephasing": (self.spin_dim,),
            "decay_rates": (self.spin_dim,),
            "init_populations": (self.spin_dim,),
        }
        for name, shape in shapes.items():
            value = getattr(rates, name)
            if value is not None and tuple(value.shape) != shape:
                raise ValueError(f"{name} must have shape {shape}")
        if not settings.decay and rates.decay_rates is not None:
            raise ValueError("decay_rates supplied when decay=False")
        return population.Context(
            sample=self.sample, basis=basis,
            thermal_rates=rates.thermal_rates, driven_rates=rates.driven_rates,
            dephasing=rates.dephasing, decay_rates=rates.decay_rates,
            init_populations=rates.init_populations,
            enforce_secularity=settings.secular, dtype=self.dtype, device=self.device,
        )

    def get_reference_context(
        self, basis: str = "zfs", settings: RelaxationSettings = RelaxationSettings(),
        parameters: tp.Optional[RelaxationParameters] = None,
        include_initial: bool = True,
    ) -> population.Context:
        """Return a context with fixed relaxation parameters.

        :param basis: Basis name: "zfs", "multiplet", "zeeman", or "product".
        :param settings: Enabled relaxation mechanisms.
        :param parameters: Parameters to use; None selects the defaults.
        :param include_initial: Whether to include initial populations.
        :return: Reference context.
        """
        rates = parameters or self.parameters.get_reference_parameters(settings, include_initial)
        return self._context(basis, rates, settings)

    def get_random_context(
        self, rng: np.random.Generator, basis: str = "zfs",
        settings: RelaxationSettings = RelaxationSettings(),
        parameters: tp.Optional[RelaxationParameters] = None,
        include_initial: bool = True,
    ) -> population.Context:
        """Return a context with sampled relaxation parameters.

        :param rng: NumPy random generator.
        :param basis: Basis name: "zfs", "multiplet", "zeeman", or "product".
        :param settings: Enabled relaxation mechanisms.
        :param parameters: Parameters to use; None selects the defaults.
        :param include_initial: Whether to include initial populations.
        :return: Random context.
        """
        if not isinstance(rng, np.random.Generator):
            raise TypeError("rng must be a numpy.random.Generator")
        rates = parameters or self.parameters.get_random_parameters(rng, settings, include_initial)
        return self._context(basis, rates, settings)

    def _pair_bases(self, basis: pair_basis_type, rng: rng_type) -> tp.Tuple[str, str]:
        """Select two permitted bases.

        :param basis: One basis name or a pair of names.
        :param rng: Random generator, or None for reference parameters.
        :return: Two basis names.
        """
        if basis is None:
            if rng is None:
                return self.allowed_bases[0], self.allowed_bases[1 % len(self.allowed_bases)]
            names = rng.permutation(self.allowed_bases)
            return str(names[0]), str(names[1 % len(names)])
        names = (basis, basis) if isinstance(basis, str) else tuple(basis)
        if len(names) != 2 or any(b not in self.allowed_bases for b in names):
            raise ValueError("Pair basis must contain two permitted basis names")
        return names[0], names[1]

    def get_reference_pair(
        self, basis: pair_basis_type = None,
        settings: RelaxationSettings = RelaxationSettings(),
    ) -> ContextPair:
        """Return two additive reference contexts.

        :param basis: One basis name or a pair of names.
        :param settings: Enabled relaxation mechanisms.
        :return: Reference context pair.
        """
        basis_1, basis_2 = self._pair_bases(basis, None)
        first = self.get_reference_context(basis_1, settings)
        second_settings = RelaxationSettings(settings.thermal, settings.external,
                                             settings.secular, False)
        second = self.get_reference_context(basis_2, second_settings,
                                            include_initial=False)
        return ContextPair(first, second, basis_1, basis_2, settings)

    def get_random_pair(
        self, rng: np.random.Generator, basis: pair_basis_type = None,
        settings: RelaxationSettings = RelaxationSettings()) -> ContextPair:
        """Return two additive random contexts.

        :param rng: NumPy random generator.
        :param basis: One basis name or a pair of names.
        :param settings: Enabled relaxation mechanisms.
        :return: Random context pair.
        """
        if not isinstance(rng, np.random.Generator):
            raise TypeError("rng must be a numpy.random.Generator")
        basis_1, basis_2 = self._pair_bases(basis, rng)
        first = self.get_random_context(rng, basis_1, settings)
        second_settings = RelaxationSettings(settings.thermal, settings.external,
                                             settings.secular, False)
        second = self.get_random_context(rng, basis_2, second_settings,
                                         include_initial=False)
        return ContextPair(first, second, basis_1, basis_2, settings)
