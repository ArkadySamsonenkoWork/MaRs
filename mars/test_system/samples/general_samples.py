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


class TwoElectronGenerator(SingleSampleGenerator):
    """Two exchange-coupled spin-half electrons."""

    name: str = "two_electron"
    spin_dim: int = 4
    reference_parameters: reference_parameters_type = {
        "g": (2.02, 2.04, 2.06),
        "exchange_cm": 1.0,
        "dipolar": (100e6, 10e6),
    }
    variation_parameters: SampleVariation = SampleVariation(g=0.01, exchange=0.15, dipolar=0.15)
    parameters: SampleParameters = SampleParameters(0.001, 0.001, 50e6, (0.3, 0.4, 1000))

    def _spin_system(
        self, rng: rng_type, dtype: torch.dtype, device: device_type) -> spin_model.SpinSystem:
        """Build this example's spin system.

        :param rng: Random generator, or None for reference parameters.
        :return: Explicit spin system.
        """
        p, v = self.reference_parameters, self.variation_parameters
        g = interaction(p["g"], rng, v.g, dtype, device)
        exchange = interaction(cm_to_hz(p["exchange_cm"]), rng, v.exchange, dtype, device)
        dipolar = zfs_interaction(p["dipolar"], rng, v.dipolar, dtype, device)
        return spin_model.SpinSystem(
            electrons=[0.5, 0.5], g_tensors=[g, g],
            electron_electron=[(0, 1, exchange + dipolar)], dtype=dtype, device=device,
        )


class ThreeElectronGenerator(SingleSampleGenerator):
    """Three spin-half electrons with distinct dipolar couplings."""

    name: str = "three_electron"
    spin_dim: int = 8
    reference_parameters: reference_parameters_type = {
        "g": (2.0, 2.0, 2.0),
        "exchange_cm": 0.5,
        "dipolar_01": (80e6, 8e6),
        "dipolar_02": (60e6, 6e6),
        "dipolar_12": (70e6, 7e6),
    }
    variation_parameters: SampleVariation = SampleVariation(g=0.01, exchange=0.12, dipolar=0.2)
    parameters: SampleParameters = SampleParameters(0.0015, 0.0015, 30e6, (0.3, 0.4, 1000))

    def _spin_system(
        self, rng: rng_type, dtype: torch.dtype, device: device_type) -> spin_model.SpinSystem:
        """Build this example's spin system.

        :param rng: Random generator, or None for reference parameters.
        :return: Explicit spin system.
        """
        p, v = self.reference_parameters, self.variation_parameters
        g = interaction(p["g"], rng, v.g, dtype, device)
        exchange = interaction(cm_to_hz(p["exchange_cm"]), rng, v.exchange, dtype, device)
        d01 = zfs_interaction(p["dipolar_01"], rng, v.dipolar, dtype, device)
        d02 = zfs_interaction(p["dipolar_02"], rng, v.dipolar, dtype, device)
        d12 = zfs_interaction(p["dipolar_12"], rng, v.dipolar, dtype, device)
        return spin_model.SpinSystem(
            electrons=[0.5, 0.5, 0.5], g_tensors=[g, g, g],
            electron_electron=[(0, 1, exchange + d01), (0, 2, exchange + d02),
                               (1, 2, exchange + d12)], dtype=dtype, device=device,
        )


class FourElectronGenerator(SingleSampleGenerator):
    """Four equivalent spin-half electrons."""

    name: str = "four_electron"
    spin_dim: int = 16
    reference_parameters: reference_parameters_type = {
        "g": (2.0, 2.0, 2.0),
        "exchange_cm": 0.3,
        "dipolar": (100e6, 10e6),
    }
    variation_parameters: SampleVariation = SampleVariation(g=0.006, exchange=0.1, dipolar=0.2)
    parameters: SampleParameters = SampleParameters(0.002, 0.002, 20e6, (0.3, 0.4, 1000))

    def _spin_system(
        self, rng: rng_type, dtype: torch.dtype, device: device_type) -> spin_model.SpinSystem:
        """Build this example's spin system.

        :param rng: Random generator, or None for reference parameters.
        :return: Explicit spin system.
        """
        p, v = self.reference_parameters, self.variation_parameters
        g = interaction(p["g"], rng, v.g, dtype, device)
        exchange = interaction(cm_to_hz(p["exchange_cm"]), rng, v.exchange, dtype, device)
        dipolar = zfs_interaction(p["dipolar"], rng, v.dipolar, dtype, device)
        coupling = exchange + dipolar
        pairs = [(i, j, coupling) for i in range(4) for j in range(i + 1, 4)]
        return spin_model.SpinSystem(
            electrons=[0.5, 0.5, 0.5, 0.5], g_tensors=[g, g, g, g],
            electron_electron=pairs, dtype=dtype, device=device,
        )


class ElectronPairNitrogenGenerator(SingleSampleGenerator):
    """Two spin-half electrons coupled to nitrogen-14."""

    name: str = "electron_pair_nitrogen"
    spin_dim: int = 12
    allowed_bases: tp.Tuple[str, ...] = ("zfs", "product")
    reference_parameters: reference_parameters_type = {
        "g": (2.02, 2.04, 2.06),
        "hyperfine": (20e6, 20e6, 70e6),
        "exchange_cm": 0.8,
        "dipolar": (100e6, 10e6),
    }
    variation_parameters: SampleVariation = SampleVariation(g=0.008, hyperfine=0.1,
                                            exchange=0.12, dipolar=0.15)
    parameters: SampleParameters = SampleParameters(0.0012, 0.0012, 40e6, (0.3, 0.4, 1000))

    def _spin_system(
        self, rng: rng_type, dtype: torch.dtype, device: device_type) -> spin_model.SpinSystem:
        """Build this example's spin system.

        :param rng: Random generator, or None for reference parameters.
        :return: Explicit spin system.
        """
        p, v = self.reference_parameters, self.variation_parameters
        g = interaction(p["g"], rng, v.g, dtype, device)
        hyperfine = interaction(p["hyperfine"], rng, v.hyperfine, dtype, device)
        exchange = interaction(cm_to_hz(p["exchange_cm"]), rng, v.exchange, dtype, device)
        dipolar = zfs_interaction(p["dipolar"], rng, v.dipolar, dtype, device)
        return spin_model.SpinSystem(
            electrons=[0.5, 0.5], nuclei=["14N"], g_tensors=[g, g],
            electron_nuclei=[(0, 0, hyperfine), (1, 0, hyperfine)],
            electron_electron=[(0, 1, exchange + dipolar)], dtype=dtype, device=device,
        )


class ManganeseGenerator(SingleSampleGenerator):
    """Manganese-55 hyperfine and local zero-field splitting."""

    name: str = "manganese"
    spin_dim: int = 36
    allowed_bases: tp.Tuple[str, ...] = ("zfs", "product")
    reference_parameters: reference_parameters_type = {
        "g": (2.02, 2.04, 2.10),
        "hyperfine": 300e6,
        "zfs": (500e6, 100e6),
        "zfs_strain": (50e6, 10e6),
    }
    variation_parameters: SampleVariation = SampleVariation(g=0.015, hyperfine=0.2, zfs=0.2)
    parameters: SampleParameters = SampleParameters(0.0015, 0.0015, 60e6, (0.3, 0.4, 1000))

    def _spin_system(
        self, rng: rng_type, dtype: torch.dtype, device: device_type) -> spin_model.SpinSystem:
        """Build this example's spin system.

        :param rng: Random generator, or None for reference parameters.
        :return: Explicit spin system.
        """
        p, v = self.reference_parameters, self.variation_parameters
        g = interaction(p["g"], rng, v.g, dtype, device)
        hyperfine = interaction(p["hyperfine"], rng, v.hyperfine, dtype, device)
        zfs = zfs_interaction(p["zfs"], rng, v.zfs, dtype, device, strain=p["zfs_strain"])
        return spin_model.SpinSystem(
            electrons=[2.5], nuclei=["55Mn"], g_tensors=[g],
            electron_nuclei=[(0, 0, hyperfine)], electron_electron=[(0, 0, zfs)],
            dtype=dtype, device=device,
        )


class SpinThreeHalvesPairGenerator(SingleSampleGenerator):
    """Two spin-three-halves electrons with local ZFS."""

    name: str = "spin_three_halves_pair"
    spin_dim: int = 16
    reference_parameters: reference_parameters_type = {
        "g": (2.02, 2.04, 2.12),
        "zfs_1": (500e6, 100e6),
        "zfs_2": (500e6, 100e6),
        "dipolar": (100e6, 10e6),
    }
    variation_parameters: SampleVariation = SampleVariation(g=0.015, zfs=0.18, dipolar=0.15)
    parameters: SampleParameters = SampleParameters(0.0015, 0.0015, 60e6, (0.3, 0.4, 1000))

    def _spin_system(
        self, rng: rng_type, dtype: torch.dtype, device: device_type) -> spin_model.SpinSystem:
        """Build this example's spin system.

        :param rng: Random generator, or None for reference parameters.
        :return: Explicit spin system.
        """
        p, v = self.reference_parameters, self.variation_parameters
        g = interaction(p["g"], rng, v.g, dtype, device)
        zfs_1 = zfs_interaction(p["zfs_1"], rng, v.zfs, dtype, device)
        zfs_2 = zfs_interaction(p["zfs_2"], rng, v.zfs, dtype, device)
        dipolar = zfs_interaction(p["dipolar"], rng, v.dipolar, dtype, device)
        return spin_model.SpinSystem(
            electrons=[1.5, 1.5], g_tensors=[g, g],
            electron_electron=[(0, 0, zfs_1), (1, 1, zfs_2), (0, 1, dipolar)],
            dtype=dtype, device=device,
        )


general_samples: tp.Dict[str, SingleSampleGenerator] = {generator.name: generator for generator in (
    TwoElectronGenerator(), ThreeElectronGenerator(), FourElectronGenerator(),
    ElectronPairNitrogenGenerator(), ManganeseGenerator(), SpinThreeHalvesPairGenerator(),
)}
