from __future__ import annotations

from dataclasses import dataclass
import typing as tp

import torch
from ... import concat, spin_model

from ..typing import (
    coupling_type, device_type, mesh_type, reference_parameters_type,
    rng_type, sample_quad_type, spin_dims_type,
)
from ..utils import (
    SampleParameters, SampleVariation, dipolar_interaction,
    interaction, solid_sample, vary, zfs_interaction,
)
from .base import CompositeSampleGenerator


@dataclass(frozen=True)
class SampleCase:
    """Two components, their coupled product, and their direct sum."""

    sample_1: spin_model.SolidSample
    sample_2: spin_model.SolidSample
    sample_mul: spin_model.SolidSample
    sample_direct_sum: spin_model.SolidSample
    spin_dims: spin_dims_type
    interactions_hz: tp.Tuple[coupling_type, ...]
    description: str

    @property
    def samples(self) -> sample_quad_type:
        """Return the four samples.

        :return: Four solid samples.
        """
        return self.sample_1, self.sample_2, self.sample_mul, self.sample_direct_sum

    def __iter__(self) -> tp.Iterator[spin_model.SolidSample]:
        """Iterate over the stored items.

        :return: Iterator over items.
        """
        return iter(self.samples)


def make_coupling(
    exchange_hz: float, dipolar: tp.Sequence[float], rng: rng_type, variation: SampleVariation,
    dtype: torch.dtype, device: device_type) -> tp.Tuple[spin_model.Interaction, float]:
    """Construct exchange and traceless dipolar interactions.

    :param exchange_hz: Reference exchange coupling in hertz.
    :param dipolar: Traceless dipolar principal components in hertz.
    :param rng: Random generator, or None for reference parameters.
    :param variation: Relative variation fractions.
    :param dtype: Tensor floating-point precision.
    :param device: Computation device.
    :return: Interaction and exchange frequency.
    """
    j = float(vary(exchange_hz, rng, variation.exchange))
    exchange = interaction(j, None, 0.0, dtype, device)
    dipole = dipolar_interaction(dipolar, rng, variation.dipolar, dtype, device)
    return exchange + dipole, j


def assemble_case(
    name: str, first: spin_model.SpinSystem, second: spin_model.SpinSystem,
    coupled: spin_model.SpinSystem, spin_dims: spin_dims_type,
    couplings: tp.Sequence[coupling_type], mesh: mesh_type, parameters: SampleParameters,
    dtype: torch.dtype, device: device_type) -> SampleCase:
    """Wrap three spin systems and create their direct sum.

    :param name: Registered name or case label.
    :param first: First spin system.
    :param second: Second spin system.
    :param coupled: Coupled spin system.
    :param spin_dims: Fixed dimensions of the four samples.
    :param couplings: Exchange coupling records in hertz.
    :param mesh: Orientation mesh or mesh resolution; usually (5, 5).
    :param parameters: Sample broadening parameters.
    :param dtype: Tensor floating-point precision.
    :param device: Computation device.
    :return: Composite sample case.
    """
    sample_1 = solid_sample(first, mesh, parameters, dtype, device)
    sample_2 = solid_sample(second, mesh, parameters, dtype, device)
    sample_mul = solid_sample(coupled, mesh, parameters, dtype, device)
    sample_direct_sum = concat((sample_1, sample_2))
    return SampleCase(sample_1, sample_2, sample_mul, sample_direct_sum,
                      spin_dims, tuple(couplings), name)


class PairHalfHalfGenerator(CompositeSampleGenerator):
    """Two coupled spin-half electrons."""

    name: str = "pair_half_half"
    spin_dim: int = 4
    spin_dims: spin_dims_type = (2, 2, 4, 4)
    reference_parameters: reference_parameters_type = {
        "g_0": (2.005, 2.01, 2.015),
        "g_1": (2.009, 2.014, 2.019),
        "exchange_01": -50e6,
        "dipolar_01": (5e6, -6e6, 1e6),
    }
    variation_parameters: SampleVariation = SampleVariation(
        g=0.01, exchange=0.31, dipolar=0.25, zfs=0.15, hyperfine=0.0,
    )
    parameters: SampleParameters = SampleParameters(gauss=0.001, lorentz=0.001, ham_strain=0.0)

    def _make_case(
        self, rng: rng_type, mesh: mesh_type, parameters: SampleParameters, dtype: torch.dtype,
        device: device_type) -> SampleCase:
        """Construct this composite sample case.

        :param rng: Random generator, or None for reference parameters.
        :param mesh: Orientation mesh or mesh resolution; usually (5, 5).
        :param parameters: Sample broadening parameters.
        :return: Composite sample case.
        """
        p, v = self.reference_parameters, self.variation_parameters
        g0 = interaction(p["g_0"], rng, v.g, dtype, device)
        g1 = interaction(p["g_1"], rng, v.g, dtype, device)
        c01, j01 = make_coupling(
            p["exchange_01"], p["dipolar_01"], rng, v, dtype, device)

        first = spin_model.SpinSystem(
            electrons=[0.5], g_tensors=[g0],
            dtype=dtype, device=device,
        )
        second = spin_model.SpinSystem(
            electrons=[0.5], g_tensors=[g1],
            dtype=dtype, device=device,
        )
        coupled = spin_model.SpinSystem(
            electrons=[0.5, 0.5], g_tensors=[g0, g1],
            electron_electron=[
                (0, 1, c01),
            ], dtype=dtype, device=device,
        )
        return assemble_case(
            self.name, first, second, coupled, self.spin_dims,
            [
                (0, 1, j01),
            ], mesh, parameters, dtype, device,
        )


class TripleHalfOneTwoGenerator(CompositeSampleGenerator):
    """Three spin-half electrons partitioned 1 + 2."""

    name: str = "triple_half_1_2"
    spin_dim: int = 8
    spin_dims: spin_dims_type = (2, 4, 8, 6)
    reference_parameters: reference_parameters_type = {
        "g_0": (2.005, 2.01, 2.015),
        "g_1": (2.009, 2.014, 2.019),
        "g_2": (2.013, 2.018, 2.023),
        "exchange_01": -50e6,
        "dipolar_01": (5e6, -6e6, 1e6),
        "exchange_02": 75e6,
        "dipolar_02": (5e6, -9e6, 4e6),
        "exchange_12": -100e6,
        "dipolar_12": (10e6, -9e6, -1e6),
    }
    variation_parameters: SampleVariation = SampleVariation(
        g=0.01, exchange=0.22, dipolar=0.25, zfs=0.15, hyperfine=0.0,
    )
    parameters: SampleParameters = SampleParameters(gauss=0.001, lorentz=0.001, ham_strain=0.0)

    def _make_case(
        self, rng: rng_type, mesh: mesh_type, parameters: SampleParameters, dtype: torch.dtype,
        device: device_type) -> SampleCase:
        """Construct this composite sample case.

        :param rng: Random generator, or None for reference parameters.
        :param mesh: Orientation mesh or mesh resolution; usually (5, 5).
        :param parameters: Sample broadening parameters.
        :return: Composite sample case.
        """
        p, v = self.reference_parameters, self.variation_parameters
        g0 = interaction(p["g_0"], rng, v.g, dtype, device)
        g1 = interaction(p["g_1"], rng, v.g, dtype, device)
        g2 = interaction(p["g_2"], rng, v.g, dtype, device)
        c01, j01 = make_coupling(
            p["exchange_01"], p["dipolar_01"], rng, v, dtype, device)
        c02, j02 = make_coupling(
            p["exchange_02"], p["dipolar_02"], rng, v, dtype, device)
        c12, j12 = make_coupling(
            p["exchange_12"], p["dipolar_12"], rng, v, dtype, device)

        first = spin_model.SpinSystem(
            electrons=[0.5], g_tensors=[g0],
            dtype=dtype, device=device,
        )
        second = spin_model.SpinSystem(
            electrons=[0.5, 0.5], g_tensors=[g1, g2],
            electron_electron=[(0, 1, c12)],
            dtype=dtype, device=device,
        )
        coupled = spin_model.SpinSystem(
            electrons=[0.5, 0.5, 0.5], g_tensors=[g0, g1, g2],
            electron_electron=[
                (0, 1, c01),
                (0, 2, c02),
                (1, 2, c12),
            ], dtype=dtype, device=device,
        )
        return assemble_case(
            self.name, first, second, coupled, self.spin_dims,
            [
                (0, 1, j01),
                (0, 2, j02),
                (1, 2, j12),
            ], mesh, parameters, dtype, device,
        )


class QuadHalfTwoTwoGenerator(CompositeSampleGenerator):
    """Four spin-half electrons partitioned 2 + 2."""

    name: str = "quad_half_2_2"
    spin_dim: int = 16
    spin_dims: spin_dims_type = (4, 4, 16, 8)
    reference_parameters: reference_parameters_type = {
        "g_0": (2.005, 2.01, 2.015),
        "g_1": (2.009, 2.014, 2.019),
        "g_2": (2.013, 2.018, 2.023),
        "g_3": (2.017, 2.022, 2.027),
        "exchange_01": -50e6,
        "dipolar_01": (5e6, -6e6, 1e6),
        "exchange_02": 75e6,
        "dipolar_02": (5e6, -9e6, 4e6),
        "exchange_03": -100e6,
        "dipolar_03": (5e6, -12e6, 7e6),
        "exchange_12": -100e6,
        "dipolar_12": (10e6, -9e6, -1e6),
        "exchange_13": 125e6,
        "dipolar_13": (10e6, -12e6, 2e6),
        "exchange_23": -150e6,
        "dipolar_23": (15e6, -12e6, -3e6),
    }
    variation_parameters: SampleVariation = SampleVariation(
        g=0.01, exchange=0.3, dipolar=0.25, zfs=0.15, hyperfine=0.0,
    )
    parameters: SampleParameters = SampleParameters(gauss=0.001, lorentz=0.001, ham_strain=0.0)

    def _make_case(
        self, rng: rng_type, mesh: mesh_type, parameters: SampleParameters, dtype: torch.dtype,
        device: device_type) -> SampleCase:
        """Construct this composite sample case.

        :param rng: Random generator, or None for reference parameters.
        :param mesh: Orientation mesh or mesh resolution; usually (5, 5).
        :param parameters: Sample broadening parameters.
        :return: Composite sample case.
        """
        p, v = self.reference_parameters, self.variation_parameters
        g0 = interaction(p["g_0"], rng, v.g, dtype, device)
        g1 = interaction(p["g_1"], rng, v.g, dtype, device)
        g2 = interaction(p["g_2"], rng, v.g, dtype, device)
        g3 = interaction(p["g_3"], rng, v.g, dtype, device)
        c01, j01 = make_coupling(
            p["exchange_01"], p["dipolar_01"], rng, v, dtype, device)
        c02, j02 = make_coupling(
            p["exchange_02"], p["dipolar_02"], rng, v, dtype, device)
        c03, j03 = make_coupling(
            p["exchange_03"], p["dipolar_03"], rng, v, dtype, device)
        c12, j12 = make_coupling(
            p["exchange_12"], p["dipolar_12"], rng, v, dtype, device)
        c13, j13 = make_coupling(
            p["exchange_13"], p["dipolar_13"], rng, v, dtype, device)
        c23, j23 = make_coupling(
            p["exchange_23"], p["dipolar_23"], rng, v, dtype, device)

        first = spin_model.SpinSystem(
            electrons=[0.5, 0.5], g_tensors=[g0, g1],
            electron_electron=[(0, 1, c01)],
            dtype=dtype, device=device,
        )
        second = spin_model.SpinSystem(
            electrons=[0.5, 0.5], g_tensors=[g2, g3],
            electron_electron=[(0, 1, c23)],
            dtype=dtype, device=device,
        )
        coupled = spin_model.SpinSystem(
            electrons=[0.5, 0.5, 0.5, 0.5], g_tensors=[g0, g1, g2, g3],
            electron_electron=[
                (0, 1, c01),
                (0, 2, c02),
                (0, 3, c03),
                (1, 2, c12),
                (1, 3, c13),
                (2, 3, c23),
            ], dtype=dtype, device=device,
        )
        return assemble_case(
            self.name, first, second, coupled, self.spin_dims,
            [
                (0, 1, j01),
                (0, 2, j02),
                (0, 3, j03),
                (1, 2, j12),
                (1, 3, j13),
                (2, 3, j23),
            ], mesh, parameters, dtype, device,
        )


class TripleOnePlusHalfPairGenerator(CompositeSampleGenerator):
    """One spin-one and two spin-half electrons."""

    name: str = "triple_one_plus_half_pair"
    spin_dim: int = 12
    spin_dims: spin_dims_type = (3, 4, 12, 7)
    reference_parameters: reference_parameters_type = {
        "g_0": (2.005, 2.01, 2.015),
        "zfs_0": (350e6, 35e6),
        "g_1": (2.009, 2.014, 2.019),
        "g_2": (2.013, 2.018, 2.023),
        "exchange_01": -50e6,
        "dipolar_01": (5e6, -6e6, 1e6),
        "exchange_02": 75e6,
        "dipolar_02": (5e6, -9e6, 4e6),
        "exchange_12": -100e6,
        "dipolar_12": (10e6, -9e6, -1e6),
    }
    variation_parameters: SampleVariation = SampleVariation(
        g=0.01, exchange=0.23, dipolar=0.25, zfs=0.15, hyperfine=0.0,
    )
    parameters: SampleParameters = SampleParameters(gauss=0.001, lorentz=0.001, ham_strain=0.0)

    def _make_case(
        self, rng: rng_type, mesh: mesh_type, parameters: SampleParameters, dtype: torch.dtype,
        device: device_type) -> SampleCase:
        """Construct this composite sample case.

        :param rng: Random generator, or None for reference parameters.
        :param mesh: Orientation mesh or mesh resolution; usually (5, 5).
        :param parameters: Sample broadening parameters.
        :return: Composite sample case.
        """
        p, v = self.reference_parameters, self.variation_parameters
        g0 = interaction(p["g_0"], rng, v.g, dtype, device)
        zfs0 = zfs_interaction(p["zfs_0"], rng, v.zfs, dtype, device)
        g1 = interaction(p["g_1"], rng, v.g, dtype, device)
        g2 = interaction(p["g_2"], rng, v.g, dtype, device)
        c01, j01 = make_coupling(
            p["exchange_01"], p["dipolar_01"], rng, v, dtype, device)
        c02, j02 = make_coupling(
            p["exchange_02"], p["dipolar_02"], rng, v, dtype, device)
        c12, j12 = make_coupling(
            p["exchange_12"], p["dipolar_12"], rng, v, dtype, device)

        first = spin_model.SpinSystem(
            electrons=[1.0], g_tensors=[g0],
            electron_electron=[(0, 0, zfs0)],
            dtype=dtype, device=device,
        )
        second = spin_model.SpinSystem(
            electrons=[0.5, 0.5], g_tensors=[g1, g2],
            electron_electron=[(0, 1, c12)],
            dtype=dtype, device=device,
        )
        coupled = spin_model.SpinSystem(
            electrons=[1.0, 0.5, 0.5], g_tensors=[g0, g1, g2],
            electron_electron=[
                (0, 0, zfs0),
                (0, 1, c01),
                (0, 2, c02),
                (1, 2, c12),
            ], dtype=dtype, device=device,
        )
        return assemble_case(
            self.name, first, second, coupled, self.spin_dims,
            [
                (0, 1, j01),
                (0, 2, j02),
                (1, 2, j12),
            ], mesh, parameters, dtype, device,
        )


class QuadMixedTwoTwoGenerator(CompositeSampleGenerator):
    """Two spin-one and two spin-half electrons."""

    name: str = "quad_mixed_2_2"
    spin_dim: int = 36
    spin_dims: spin_dims_type = (6, 6, 36, 12)
    reference_parameters: reference_parameters_type = {
        "g_0": (2.005, 2.01, 2.015),
        "zfs_0": (350e6, 35e6),
        "g_1": (2.009, 2.014, 2.019),
        "g_2": (2.013, 2.018, 2.023),
        "g_3": (2.017, 2.022, 2.027),
        "zfs_3": (500e6, 50e6),
        "exchange_01": -50e6,
        "dipolar_01": (5e6, -6e6, 1e6),
        "exchange_02": 75e6,
        "dipolar_02": (5e6, -9e6, 4e6),
        "exchange_03": -100e6,
        "dipolar_03": (5e6, -12e6, 7e6),
        "exchange_12": -100e6,
        "dipolar_12": (10e6, -9e6, -1e6),
        "exchange_13": 125e6,
        "dipolar_13": (10e6, -12e6, 2e6),
        "exchange_23": -150e6,
        "dipolar_23": (15e6, -12e6, -3e6),
    }
    variation_parameters: SampleVariation = SampleVariation(
        g=0.01, exchange=0.24, dipolar=0.25, zfs=0.15, hyperfine=0.0,
    )
    parameters: SampleParameters = SampleParameters(gauss=0.001, lorentz=0.001, ham_strain=0.0)

    def _make_case(
        self, rng: rng_type, mesh: mesh_type, parameters: SampleParameters, dtype: torch.dtype,
        device: device_type) -> SampleCase:
        """Construct this composite sample case.

        :param rng: Random generator, or None for reference parameters.
        :param mesh: Orientation mesh or mesh resolution; usually (5, 5).
        :param parameters: Sample broadening parameters.
        :return: Composite sample case.
        """
        p, v = self.reference_parameters, self.variation_parameters
        g0 = interaction(p["g_0"], rng, v.g, dtype, device)
        zfs0 = zfs_interaction(p["zfs_0"], rng, v.zfs, dtype, device)
        g1 = interaction(p["g_1"], rng, v.g, dtype, device)
        g2 = interaction(p["g_2"], rng, v.g, dtype, device)
        g3 = interaction(p["g_3"], rng, v.g, dtype, device)
        zfs3 = zfs_interaction(p["zfs_3"], rng, v.zfs, dtype, device)
        c01, j01 = make_coupling(
            p["exchange_01"], p["dipolar_01"], rng, v, dtype, device)
        c02, j02 = make_coupling(
            p["exchange_02"], p["dipolar_02"], rng, v, dtype, device)
        c03, j03 = make_coupling(
            p["exchange_03"], p["dipolar_03"], rng, v, dtype, device)
        c12, j12 = make_coupling(
            p["exchange_12"], p["dipolar_12"], rng, v, dtype, device)
        c13, j13 = make_coupling(
            p["exchange_13"], p["dipolar_13"], rng, v, dtype, device)
        c23, j23 = make_coupling(
            p["exchange_23"], p["dipolar_23"], rng, v, dtype, device)

        first = spin_model.SpinSystem(
            electrons=[1.0, 0.5], g_tensors=[g0, g1],
            electron_electron=[(0, 0, zfs0), (0, 1, c01)],
            dtype=dtype, device=device,
        )
        second = spin_model.SpinSystem(
            electrons=[0.5, 1.0], g_tensors=[g2, g3],
            electron_electron=[(1, 1, zfs3), (0, 1, c23)],
            dtype=dtype, device=device,
        )
        coupled = spin_model.SpinSystem(
            electrons=[1.0, 0.5, 0.5, 1.0], g_tensors=[g0, g1, g2, g3],
            electron_electron=[
                (0, 0, zfs0),
                (3, 3, zfs3),
                (0, 1, c01),
                (0, 2, c02),
                (0, 3, c03),
                (1, 2, c12),
                (1, 3, c13),
                (2, 3, c23),
            ], dtype=dtype, device=device,
        )
        return assemble_case(
            self.name, first, second, coupled, self.spin_dims,
            [
                (0, 1, j01),
                (0, 2, j02),
                (0, 3, j03),
                (1, 2, j12),
                (1, 3, j13),
                (2, 3, j23),
            ], mesh, parameters, dtype, device,
        )


composite_samples: tp.Dict[str, CompositeSampleGenerator] = {generator.name: generator for generator in (
    PairHalfHalfGenerator(),
    TripleHalfOneTwoGenerator(),
    QuadHalfTwoTwoGenerator(),
    TripleOnePlusHalfPairGenerator(),
    QuadMixedTwoTwoGenerator(),
)}
