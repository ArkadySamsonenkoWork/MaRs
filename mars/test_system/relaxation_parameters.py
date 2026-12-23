from __future__ import annotations

from dataclasses import dataclass
import typing as tp

import numpy as np
import torch

from .typing import device_type, tensor_input_type


@dataclass(frozen=True)
class RelaxationSettings:
    """Enable relaxation mechanisms and secular approximation."""

    thermal: bool = True
    external: bool = True
    secular: bool = False
    decay: bool = False


@dataclass(frozen=True)
class RelaxationRanges:
    """Random rate ranges in inverse seconds."""

    thermal: tp.Tuple[float, float] = (500.0, 2000.0)
    driven: tp.Tuple[float, float] = (10.0, 120.0)
    dephasing: tp.Tuple[float, float] = (300.0, 900.0)
    decay: tp.Tuple[float, float] = (20.0, 100.0)
    dirichlet: float = 1.3

    def __post_init__(self) -> None:
        """Validate the relaxation rate ranges."""
        for name in ("thermal", "driven", "dephasing", "decay"):
            low, high = getattr(self, name)
            if not 0 <= low <= high:
                raise ValueError(f"Invalid range for {name}")
        if self.dirichlet <= 0:
            raise ValueError("dirichlet must be positive")


@dataclass(frozen=True)
class RelaxationParameters:
    """Relaxation tensors for one context."""

    thermal_rates: tp.Optional[torch.Tensor]
    driven_rates: tp.Optional[torch.Tensor]
    dephasing: tp.Optional[torch.Tensor]
    decay_rates: tp.Optional[torch.Tensor]
    init_populations: tp.Optional[torch.Tensor]


class RelaxationParameterGenerator:
    """Generate dimension-matched reference and random rates."""

    def __init__(
        self, spin_dim: int, ranges: tp.Optional[RelaxationRanges] = None,
        dtype: torch.dtype = torch.float64, device: device_type = "cpu") -> None:
        """Initialize relaxation-rate generation.

        :param spin_dim: Fixed Hilbert-space dimension.
        :param ranges: Rate intervals; None selects the defaults.
        :param dtype: Tensor floating-point precision.
        :param device: Computation device.
        """
        if spin_dim < 2:
            raise ValueError("spin_dim must be at least 2")
        self.spin_dim = spin_dim
        self.ranges = ranges or RelaxationRanges()
        self.dtype = dtype
        self.device = torch.device(device)

    def _tensor(self, value: tensor_input_type) -> torch.Tensor:
        """Convert values to the configured tensor type.

        :param value: Values to convert.
        :return: Tensor.
        """
        return torch.as_tensor(value, dtype=self.dtype, device=self.device)

    def _constant_matrix(self, value: float) -> torch.Tensor:
        """Return a matrix with constant off-diagonal rates.

        :param value: Off-diagonal rate in inverse seconds.
        :return: Rate matrix.
        """
        result = torch.full((self.spin_dim, self.spin_dim), value,
                            dtype=self.dtype, device=self.device)
        result.fill_diagonal_(0.0)
        return result

    def _random_matrix(
        self, rng: np.random.Generator, bounds: tp.Tuple[float, float]) -> torch.Tensor:
        """Draw a symmetric matrix with zero diagonal.

        :param rng: NumPy random generator.
        :return: Random rate matrix.
        """
        values = rng.uniform(bounds[0], bounds[1], size=(self.spin_dim, self.spin_dim))
        values = (values + values.T) * 0.5
        np.fill_diagonal(values, 0.0)
        return self._tensor(values)

    def get_reference_parameters(
        self, settings: RelaxationSettings = RelaxationSettings(),
        include_initial: bool = True,
    ) -> RelaxationParameters:
        """Return deterministic relaxation rates and populations.

        :param settings: Enabled relaxation mechanisms.
        :param include_initial: Whether to include initial populations.
        :return: Reference relaxation parameters.
        """
        ranges, dim = self.ranges, self.spin_dim
        thermal = self._constant_matrix(sum(ranges.thermal) / 2) if settings.thermal else None
        driven = self._constant_matrix(sum(ranges.driven) / 2) if settings.external else None
        dephasing = self._tensor([sum(ranges.dephasing) / 2] * dim) if settings.external else None
        decay = self._tensor([sum(ranges.decay) / 2] * dim) if settings.decay else None
        populations = self._tensor(np.full(dim, 1.0 / dim)) if include_initial else None
        return RelaxationParameters(thermal, driven, dephasing, decay, populations)

    def get_random_parameters(
        self, rng: np.random.Generator, settings: RelaxationSettings = RelaxationSettings(),
        include_initial: bool = True) -> RelaxationParameters:
        """Draw relaxation rates and populations from the given RNG.

        :param rng: NumPy random generator.
        :param settings: Enabled relaxation mechanisms.
        :param include_initial: Whether to include initial populations.
        :return: Random relaxation parameters.
        """
        if not isinstance(rng, np.random.Generator):
            raise TypeError("rng must be a numpy.random.Generator")
        ranges, dim = self.ranges, self.spin_dim
        thermal = self._random_matrix(rng, ranges.thermal) if settings.thermal else None
        driven = self._random_matrix(rng, ranges.driven) if settings.external else None
        dephasing = self._tensor(rng.uniform(ranges.dephasing[0], ranges.dephasing[1],
                                              size=dim)) if settings.external else None
        decay = self._tensor(rng.uniform(ranges.decay[0], ranges.decay[1],
                                         size=dim)) if settings.decay else None
        populations = self._tensor(rng.dirichlet(np.full(dim, ranges.dirichlet))) if include_initial else None
        return RelaxationParameters(thermal, driven, dephasing, decay, populations)
