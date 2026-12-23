from __future__ import annotations

import math
import typing as tp

import torch
from .. import population, spin_model
from ..population.tr_utils import EvolutionSuper


def get_superoperators(
    sample: spin_model.SolidSample, context: population.Context, magnetic_field_t: float,
    temperature_k: float, thermally_corrected: bool = True, orientation: int = 0,
    hamiltonian_mode: str = "direct") -> tp.Dict[str, tp.Optional[torch.Tensor]]:
    """Calculate the thermal, driven, relaxation, and full superoperators.

    :param sample: Sample used to construct the context or case.
    :param context: Context associated with the sample.
    :param magnetic_field_t: Applied magnetic field in tesla.
    :param temperature_k: Temperature in kelvin.
    :param thermally_corrected: Whether to impose thermal balance.
    :param orientation: Powder orientation index.
    :param hamiltonian_mode: Either direct or secular Hamiltonian.
    :return: Named superoperator tensors.
    """
    if temperature_k <= 0:
        raise ValueError("temperature_k must be positive")
    if hamiltonian_mode not in ("direct", "secular"):
        raise ValueError("hamiltonian_mode must be 'direct' or 'secular'")

    terms = (sample.get_hamiltonian_terms_secular()
             if hamiltonian_mode == "secular" else sample.get_hamiltonian_terms())
    zero_field, _, _, zeeman_z = terms
    hamiltonian = zero_field + magnetic_field_t * zeeman_z
    if hamiltonian.ndim == 2:
        hamiltonian = hamiltonian.unsqueeze(0)
    energies, vectors = torch.linalg.eigh(hamiltonian)
    if not 0 <= orientation < energies.shape[0]:
        raise IndexError("Invalid powder orientation index")

    v = vectors.unsqueeze(-3)
    kw = dict(
        full_system_vectors=v,
        fields=torch.full(energies.shape[:-1] + (1,), magnetic_field_t,
                          dtype=energies.dtype, device=energies.device),
        energies=energies.unsqueeze(-2),
        temperature=torch.as_tensor(temperature_k, dtype=energies.dtype,
                                    device=energies.device),
    )
    thermal_raw = context.get_transformed_thermal_superop(
        full_system_vectors=v, fields=kw["fields"],
        energies=kw["energies"], temperature=kw["temperature"],
    )
    driven_raw = context.get_transformed_driven_superop(
        full_system_vectors=v, fields=kw["fields"],
        energies=kw["energies"], temperature=kw["temperature"],
    )
    initial_raw = context.get_transformed_init_density(full_system_vectors=v)
    n = energies.shape[-1]

    def select(tensor: tp.Optional[torch.Tensor], side: int) -> tp.Optional[torch.Tensor]:
        """Select one powder orientation.

        :param tensor: Tensor to select, or None.
        :param side: Matrix dimension.
        :return: Selected matrix, or None.
        """
        if tensor is None:
            return None
        return tensor.reshape(-1, side, side)[orientation]

    energy = energies[orientation]
    thermal_raw = select(thermal_raw, n * n)
    driven_raw = select(driven_raw, n * n)
    initial = select(initial_raw, n)
    temperature = kw["temperature"]
    evo = EvolutionSuper(energy, thermal_balance_mode=(
        "symmetric" if thermally_corrected else "skip"
    ))
    zero_h = torch.zeros((n, n), dtype=hamiltonian.dtype, device=hamiltonian.device)
    return dict(
        energies_hz=energy,
        initial_density=initial,
        thermal=evo(temperature, zero_h, thermal_superop=thermal_raw),
        driven=evo(temperature, zero_h, driven_superop=driven_raw),
        relaxation=evo(temperature, zero_h, thermal_superop=thermal_raw,
                       driven_superop=driven_raw),
        full=evo(temperature, 2 * math.pi * torch.diag(energy),
                 thermal_superop=thermal_raw, driven_superop=driven_raw),
    )

