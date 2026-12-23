from __future__ import annotations

from dataclasses import dataclass
import typing as tp

import torch
from .. import mesher, spin_model

from .typing import (
    device_type, field_sweep_type, frame_type, interaction_value_type,
    linewidth_type, mesh_type, rng_type, strain_type,
)


@dataclass(frozen=True)
class SampleParameters:
    """Sample linewidths and field sweep."""

    gauss: linewidth_type = 0.001
    lorentz: linewidth_type = 0.001
    ham_strain: strain_type = None
    field_sweep: field_sweep_type = (0.3, 0.4, 1000)


@dataclass(frozen=True)
class SampleVariation:
    """Relative ranges for random interaction parameters."""

    g: float = 0.01
    exchange: float = 0.15
    dipolar: float = 0.15
    zfs: float = 0.15
    hyperfine: float = 0.15


def prepare_mesh(
    mesh: mesh_type = (5, 5), dtype: torch.dtype = torch.float64,
    device: device_type = "cpu",
) -> tp.Tuple[mesh_type, torch.dtype, torch.device]:
    """Validate the mesh and resolve tensor settings.

    :param mesh: Orientation mesh or mesh resolution; default (5, 5).
    :param dtype: Tensor floating-point precision.
    :param device: Computation device.
    :return: Mesh, dtype, and device.
    """
    if isinstance(mesh, mesher.BaseMesh):
        rotations = getattr(mesh, "rotation_matrices", None)
        if rotations is not None:
            return mesh, rotations.dtype, rotations.device
        return mesh, getattr(mesh, "dtype", dtype), torch.device(getattr(mesh, "device", device))
    if isinstance(mesh, int) and not isinstance(mesh, bool):
        mesh = (mesh, mesh)
    if mesh is not None:
        valid = (isinstance(mesh, tuple) and len(mesh) == 2
                 and all(type(size) is int and size > 0 for size in mesh))
        if not valid:
            raise ValueError("mesh must be None, a positive integer, a pair, or BaseMesh")
    return mesh, dtype, torch.device(device)


def vary(value: interaction_value_type, rng: rng_type, fraction: float) -> interaction_value_type:
    """Apply relative variation to an interaction parameter.

    :param value: Input parameter value.
    :param rng: Random generator, or None for reference parameters.
    :param fraction: Relative half-width of the variation interval.
    :return: Reference value or varied value.
    """
    if rng is None:
        return value
    if fraction < 0:
        raise ValueError("Variation must be nonnegative")
    if isinstance(value, (tuple, list)):
        return [vary(component, rng, fraction) for component in value]
    return float(value) * float(rng.uniform(1.0 - fraction, 1.0 + fraction))


def interaction(
    value: interaction_value_type, rng: rng_type, fraction: float, dtype: torch.dtype,
    device: device_type, frame: frame_type = None, strain: strain_type = None) -> spin_model.Interaction:
    """Construct an interaction from fixed or varied values.

    :param value: Input parameter value.
    :param rng: Random generator, or None for reference parameters.
    :param fraction: Relative half-width of the variation interval.
    :param dtype: Tensor floating-point precision.
    :param device: Computation device.
    :param frame: Optional orientation of the interaction axes.
    :param strain: Optional interaction strain.
    :return: Interaction.
    """
    return spin_model.Interaction(vary(value, rng, fraction), frame=frame,
                                  strain=strain, dtype=dtype, device=device)


def zfs_interaction(
    value: interaction_value_type, rng: rng_type, fraction: float, dtype: torch.dtype,
    device: device_type, frame: frame_type = None, strain: strain_type = None) -> spin_model.DEInteraction:
    """Construct a D/E interaction from fixed or varied values.

    :param value: Input parameter value.
    :param rng: Random generator, or None for reference parameters.
    :param fraction: Relative half-width of the variation interval.
    :param dtype: Tensor floating-point precision.
    :param device: Computation device.
    :param frame: Optional orientation of the interaction axes.
    :param strain: Optional interaction strain.
    :return: D/E interaction.
    """
    return spin_model.DEInteraction(vary(value, rng, fraction), frame=frame,
                                    strain=strain, dtype=dtype, device=device)


def dipolar_interaction(
    value: tp.Sequence[float], rng: rng_type, fraction: float, dtype: torch.dtype,
    device: device_type) -> spin_model.Interaction:
    """Scale the dipolar tensor while preserving its trace.

    :param value: Input parameter value.
    :param rng: Random generator, or None for reference parameters.
    :param fraction: Relative half-width of the variation interval.
    :param dtype: Tensor floating-point precision.
    :param device: Computation device.
    :return: Traceless interaction.
    """
    scale = 1.0 if rng is None else float(rng.uniform(1.0 - fraction, 1.0 + fraction))
    return spin_model.Interaction([component * scale for component in value],
                                  dtype=dtype, device=device)


def solid_sample(
    system: spin_model.SpinSystem, mesh: mesh_type, parameters: SampleParameters,
    dtype: torch.dtype, device: device_type) -> spin_model.SolidSample:
    """Wrap a spin system in a solid sample.

    :param system: Spin system to wrap in the sample.
    :param mesh: Orientation mesh or mesh resolution.
    :param parameters: Sample broadening parameters.
    :param dtype: Tensor floating-point precision.
    :param device: Computation device.
    :return: Solid sample.
    """
    return spin_model.SolidSample(
        base_spin_system=system, mesh=mesh,
        gauss=parameters.gauss, lorentz=parameters.lorentz,
        ham_strain=parameters.ham_strain, dtype=dtype, device=device,
    )
