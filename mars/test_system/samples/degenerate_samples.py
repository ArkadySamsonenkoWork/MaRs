from __future__ import annotations

import typing as tp

import torch
from ... import constants, spin_model

from ..typing import device_type, reference_parameters_type, rng_type
from ..utils import SampleParameters, SampleVariation, interaction, zfs_interaction
from .base import SingleSampleGenerator


def cm_to_hz(value: float) -> float:
    """Convert wavenumbers to frequency in hertz.

    :param value: Input parameter value.
    :return: Frequency in hertz.
    """
    return constants.unit_converter(value, "cm-1_to_Hz")


class TetrahedralClusterGenerator(SingleSampleGenerator):
    """Four equivalent spin-half sites."""

    name: str = "tetrahedral_cluster"
    spin_dim: int = 16
    reference_parameters: reference_parameters_type = {
        "g": (2.0, 2.03, 2.06),
        "exchange_cm": 0.2,
        "dipolar": (3e9, 0.3e9),
        "frame": (0.4, 0.6, 0.3),
    }
    variation_parameters: SampleVariation = SampleVariation(g=0.008, exchange=0.12, dipolar=0.12)
    parameters: SampleParameters = SampleParameters(0.0012, 0.0005, None, (0.15, 0.52, 3000))

    def _spin_system(
        self, rng: rng_type, dtype: torch.dtype, device: device_type) -> spin_model.SpinSystem:
        """Build this example's spin system.

        :param rng: Random generator, or None for reference parameters.
        :return: Explicit spin system.
        """
        p, v = self.reference_parameters, self.variation_parameters
        g = interaction(p["g"], rng, v.g, dtype, device)
        exchange = interaction(cm_to_hz(p["exchange_cm"]), rng, v.exchange, dtype, device)
        dipolar = zfs_interaction(p["dipolar"], rng, v.dipolar, dtype, device,
                                  frame=p["frame"])
        coupling = exchange + dipolar
        pairs = [(i, j, coupling) for i in range(4) for j in range(i + 1, 4)]
        return spin_model.SpinSystem(
            electrons=[0.5, 0.5, 0.5, 0.5], g_tensors=[g, g, g, g],
            electron_electron=pairs, dtype=dtype, device=device,
        )


class SpinOneTriangleGenerator(SingleSampleGenerator):
    """Three equivalent spin-one sites."""

    name: str = "spin_one_triangle"
    spin_dim: int = 27
    reference_parameters: reference_parameters_type = {
        "g": (2.15, 2.15, 2.20),
        "zfs": (5e9, 0.5e9),
        "exchange_cm": 0.5,
        "frame": (0.3, 0.5, 0.2),
    }
    variation_parameters: SampleVariation = SampleVariation(g=0.005, zfs=0.15, exchange=0.15)
    parameters: SampleParameters = SampleParameters(0.0012, 0.0005, None, (0.1, 0.5, 3000))

    def _spin_system(
        self, rng: rng_type, dtype: torch.dtype, device: device_type) -> spin_model.SpinSystem:
        """Build this example's spin system.

        :param rng: Random generator, or None for reference parameters.
        :return: Explicit spin system.
        """
        p, v = self.reference_parameters, self.variation_parameters
        g = interaction(p["g"], rng, v.g, dtype, device)
        zfs = zfs_interaction(p["zfs"], rng, v.zfs, dtype, device, frame=p["frame"])
        exchange = interaction(cm_to_hz(p["exchange_cm"]), rng, v.exchange, dtype, device)
        pairs = [(0, 0, zfs), (1, 1, zfs), (2, 2, zfs),
                 (0, 1, exchange), (0, 2, exchange), (1, 2, exchange)]
        return spin_model.SpinSystem(
            electrons=[1.0, 1.0, 1.0], g_tensors=[g, g, g],
            electron_electron=pairs, dtype=dtype, device=device,
        )


class SpinHalfTriangleGenerator(SingleSampleGenerator):
    """Three equivalent spin-half sites."""

    name: str = "spin_half_triangle"
    spin_dim: int = 8
    reference_parameters: reference_parameters_type = {
        "g": (2.05, 2.10, 2.25),
        "exchange_cm": 0.25,
        "dipolar": (4e9, 0.4e9),
        "frame": (0.5, 0.8, 0.2),
    }
    variation_parameters: SampleVariation = SampleVariation(g=0.005, exchange=0.15, dipolar=0.1)
    parameters: SampleParameters = SampleParameters(0.001, 0.0005, None, (0.15, 0.5, 3000))

    def _spin_system(
        self, rng: rng_type, dtype: torch.dtype, device: device_type) -> spin_model.SpinSystem:
        """Build this example's spin system.

        :param rng: Random generator, or None for reference parameters.
        :return: Explicit spin system.
        """
        p, v = self.reference_parameters, self.variation_parameters
        g = interaction(p["g"], rng, v.g, dtype, device)
        exchange = interaction(cm_to_hz(p["exchange_cm"]), rng, v.exchange, dtype, device)
        dipolar = zfs_interaction(p["dipolar"], rng, v.dipolar, dtype, device,
                                  frame=p["frame"])
        coupling = exchange + dipolar
        return spin_model.SpinSystem(
            electrons=[0.5, 0.5, 0.5], g_tensors=[g, g, g],
            electron_electron=[(0, 1, coupling), (0, 2, coupling), (1, 2, coupling)],
            dtype=dtype, device=device,
        )


class CentralSiteClusterGenerator(SingleSampleGenerator):
    """One central site and three equivalent peripheral sites."""

    name: str = "central_site_cluster"
    spin_dim: int = 16
    reference_parameters: reference_parameters_type = {
        "g_center": 2.0023,
        "g_outer": (2.02, 2.05, 2.08),
        "exchange_center_cm": 0.12,
        "exchange_outer_cm": 0.03,
        "dipolar_center": (1.5e9, 0.15e9),
        "dipolar_outer": (0.8e9, 0.08e9),
        "frame_center": (0.2, 0.7, 0.4),
        "frame_outer": (0.6, 0.3, 0.1),
    }
    variation_parameters: SampleVariation = SampleVariation(g=0.01, exchange=0.18, dipolar=0.1)
    parameters: SampleParameters = SampleParameters(0.001, 0.0005, None, (0.26, 0.42, 3000))

    def _spin_system(
        self, rng: rng_type, dtype: torch.dtype, device: device_type) -> spin_model.SpinSystem:
        """Build this example's spin system.

        :param rng: Random generator, or None for reference parameters.
        :return: Explicit spin system.
        """
        p, v = self.reference_parameters, self.variation_parameters
        center = interaction(p["g_center"], rng, v.g, dtype, device)
        outer = interaction(p["g_outer"], rng, v.g, dtype, device)
        center_exchange = interaction(cm_to_hz(p["exchange_center_cm"]), rng,
                                      v.exchange, dtype, device)
        outer_exchange = interaction(cm_to_hz(p["exchange_outer_cm"]), rng,
                                     v.exchange, dtype, device)
        center_dipolar = zfs_interaction(p["dipolar_center"], rng, v.dipolar, dtype,
                                        device, frame=p["frame_center"])
        outer_dipolar = zfs_interaction(p["dipolar_outer"], rng, v.dipolar, dtype,
                                       device, frame=p["frame_outer"])
        center_coupling = center_exchange + center_dipolar
        outer_coupling = outer_exchange + outer_dipolar
        pairs = [(0, 1, center_coupling), (0, 2, center_coupling),
                 (0, 3, center_coupling), (1, 2, outer_coupling),
                 (1, 3, outer_coupling), (2, 3, outer_coupling)]
        return spin_model.SpinSystem(
            electrons=[0.5, 0.5, 0.5, 0.5], g_tensors=[center, outer, outer, outer],
            electron_electron=pairs, dtype=dtype, device=device,
        )


degenerate_samples: tp.Dict[str, SingleSampleGenerator] = {generator.name: generator for generator in (
    TetrahedralClusterGenerator(), SpinOneTriangleGenerator(),
    SpinHalfTriangleGenerator(), CentralSiteClusterGenerator(),
)}
