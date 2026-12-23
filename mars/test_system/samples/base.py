from __future__ import annotations

from abc import ABC, abstractmethod
import typing as tp

import numpy as np
import torch
from ... import spin_model

from ..typing import (
    context_basis_names_type, device_type, mesh_type,
    reference_parameters_type, rng_type, spin_dims_type,
)
from ..utils import SampleParameters, SampleVariation, prepare_mesh, solid_sample

if tp.TYPE_CHECKING:
    from .composite_samples import SampleCase


class SingleSampleGenerator(ABC):
    """Interface for one reference or random sample."""

    name: str
    spin_dim: int
    reference_parameters: reference_parameters_type
    parameters: SampleParameters = SampleParameters()
    variation_parameters: SampleVariation = SampleVariation()
    allowed_bases: context_basis_names_type = ("multiplet", "zfs", "product")

    @abstractmethod
    def _spin_system(
        self, rng: rng_type, dtype: torch.dtype, device: device_type) -> spin_model.SpinSystem:
        """Build this example's spin system.

        :param rng: Random generator, or None for reference parameters.
        :return: Explicit spin system.
        """

    def _make_sample(
        self, rng: rng_type, mesh: mesh_type, parameters: tp.Optional[SampleParameters], dtype: torch.dtype,
        device: device_type) -> spin_model.SolidSample:
        """Construct the requested sample.

        :param rng: Random generator, or None for reference parameters.
        :param mesh: Orientation mesh or mesh resolution; default (5, 5).
        :param parameters: Parameters to use; None selects the defaults.
        :return: Solid sample.
        """
        mesh, dtype, device = prepare_mesh(mesh, dtype, device)
        system = self._spin_system(rng, dtype, device)
        return solid_sample(system, mesh, parameters or self.parameters, dtype, device)

    def get_reference_sample(
        self, mesh: mesh_type = (5, 5), parameters: tp.Optional[SampleParameters] = None,
        dtype: torch.dtype = torch.float64, device: device_type = "cpu") -> spin_model.SolidSample:
        """Return the fixed reference sample.

        :param mesh: Orientation mesh or mesh resolution; default (5, 5).
        :param parameters: Parameters to use; None selects the defaults.
        :param dtype: Tensor floating-point precision.
        :param device: Computation device.
        :return: Reference sample.
        """
        return self._make_sample(None, mesh, parameters, dtype, device)

    def get_random_sample(
        self, rng: np.random.Generator, mesh: mesh_type = (5, 5),
        parameters: tp.Optional[SampleParameters] = None, dtype: torch.dtype = torch.float64,
        device: device_type = "cpu") -> spin_model.SolidSample:
        """Return a sample with randomly varied interactions.

        :param rng: NumPy random generator.
        :param mesh: Orientation mesh or mesh resolution; default (5, 5).
        :param parameters: Parameters to use; None selects the defaults.
        :param dtype: Tensor floating-point precision.
        :param device: Computation device.
        :return: Random sample.
        """
        if not isinstance(rng, np.random.Generator):
            raise TypeError("rng must be a numpy.random.Generator")
        return self._make_sample(rng, mesh, parameters, dtype, device)


class CompositeSampleGenerator(ABC):
    """Interface for one reference or random composite case."""

    name: str
    spin_dim: int
    reference_parameters: reference_parameters_type
    spin_dims: spin_dims_type
    parameters: SampleParameters = SampleParameters(ham_strain=0.0)
    variation_parameters: SampleVariation = SampleVariation()

    @abstractmethod
    def _make_case(
        self, rng: rng_type, mesh: mesh_type, parameters: SampleParameters, dtype: torch.dtype,
        device: device_type) -> SampleCase:
        """Construct this composite sample case.

        :param rng: Random generator, or None for reference parameters.
        :param mesh: Orientation mesh or mesh resolution; default (5, 5).
        :param parameters: Parameters to use; None selects the defaults.
        :return: Composite sample case.
        """

    def get_reference_sample(
        self, mesh: mesh_type = (5, 5), parameters: tp.Optional[SampleParameters] = None,
        dtype: torch.dtype = torch.float64, device: device_type = "cpu") -> SampleCase:
        """Return the fixed reference sample.

        :param mesh: Orientation mesh or mesh resolution; default (5, 5).
        :param parameters: Parameters to use; None selects the defaults.
        :param dtype: Tensor floating-point precision.
        :param device: Computation device.
        :return: Composite reference case.
        """
        mesh, dtype, device = prepare_mesh(mesh, dtype, device)
        return self._make_case(None, mesh, parameters or self.parameters, dtype, device)

    def get_random_sample(
        self, rng: np.random.Generator, mesh: mesh_type = (5, 5),
        parameters: tp.Optional[SampleParameters] = None, dtype: torch.dtype = torch.float64,
        device: device_type = "cpu") -> SampleCase:
        """Return a sample with randomly varied interactions.

        :param rng: NumPy random generator.
        :param mesh: Orientation mesh or mesh resolution; default (5, 5).
        :param parameters: Parameters to use; None selects the defaults.
        :param dtype: Tensor floating-point precision.
        :param device: Computation device.
        :return: Random composite case.
        """
        if not isinstance(rng, np.random.Generator):
            raise TypeError("rng must be a numpy.random.Generator")
        mesh, dtype, device = prepare_mesh(mesh, dtype, device)
        return self._make_case(rng, mesh, parameters or self.parameters, dtype, device)
