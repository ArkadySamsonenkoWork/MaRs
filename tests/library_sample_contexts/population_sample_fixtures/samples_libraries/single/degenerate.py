from mars import constants, spin_model

from .._common import HamiltonianStrain, Linewidth, Mesh, _prepare_mesh


def _cm_to_hz(value: float) -> float:
    """Convert wavenumbers in inverse centimeters to hertz."""
    return constants.unit_converter(value, "cm-1_to_Hz")


def create_tetrahedral_cluster_sample(
        mesh: Mesh = None,
        gauss: Linewidth = 0.0012,
        lorentz: Linewidth = 0.0005,
        ham_strain: HamiltonianStrain = None
) -> spin_model.SolidSample:
    """Construct a tetrahedral cluster of four equivalent spin-1/2 electrons.

    :param mesh: MaRs mesh, a Delaunay frequency, or a pair of initial and
        interpolation frequencies. A mesh object sets the device and dtype.
    :param gauss: Gaussian FWHM in tesla. Pass None to disable.
    :param lorentz: Lorentzian FWHM in tesla. Pass None to disable.
    :param ham_strain: Hamiltonian strain FWHM in hertz. Pass a scalar,
        two or three components, or None to disable.
    :return: A powder sample with the specified mesh and linewidths.
    :rtype: spin_model.SolidSample
    """
    mesh, device, dtype = _prepare_mesh(mesh)
    g = spin_model.Interaction((2.00, 2.03, 2.06), device=device, dtype=dtype)
    coupling = (spin_model.Interaction(_cm_to_hz(0.2), device=device, dtype=dtype) +
                spin_model.DEInteraction([3e9, 0.3e9], frame=[0.4, 0.6, 0.3], device=device, dtype=dtype))

    pairs = [(i, j, coupling) for i in range(4) for j in range(i + 1, 4)]

    system = spin_model.SpinSystem(electrons=[0.5] * 4, g_tensors=[g] * 4, electron_electron=pairs, device=device, dtype=dtype)

    return spin_model.SolidSample(
        base_spin_system=system,
        ham_strain=ham_strain,
        gauss=gauss,
        lorentz=lorentz,
        mesh=mesh,
        device=device,
        dtype=dtype
    )


def create_spin_one_triangle_sample(
        mesh: Mesh = None,
        gauss: Linewidth = 0.0012,
        lorentz: Linewidth = 0.0005,
        ham_strain: HamiltonianStrain = None
) -> spin_model.SolidSample:
    """Construct three exchange-coupled S=1 spins with rotated rhombic ZFS tensors.

    :param mesh: MaRs mesh, a Delaunay frequency, or a pair of initial and
        interpolation frequencies. A mesh object sets the device and dtype.
    :param gauss: Gaussian FWHM in tesla. Pass None to disable.
    :param lorentz: Lorentzian FWHM in tesla. Pass None to disable.
    :param ham_strain: Hamiltonian strain FWHM in hertz. Pass a scalar,
        two or three components, or None to disable.
    :return: A powder sample with the specified mesh and linewidths.
    :rtype: spin_model.SolidSample
    """
    mesh, device, dtype = _prepare_mesh(mesh)
    g = spin_model.Interaction((2.15, 2.15, 2.20), device=device, dtype=dtype)

    zfs = spin_model.DEInteraction([5e9, 0.5e9], frame=[0.3, 0.5, 0.2], device=device, dtype=dtype)

    exchange = spin_model.Interaction(_cm_to_hz(0.5), device=device, dtype=dtype)

    couplings = [(i, i, zfs) for i in range(3)] + [(i, j, exchange) for i in range(3) for j in range(i + 1, 3)]

    system = spin_model.SpinSystem(electrons=[1.0] * 3, g_tensors=[g] * 3, electron_electron=couplings, device=device, dtype=dtype)

    return spin_model.SolidSample(
        base_spin_system=system,
        ham_strain=ham_strain,
        gauss=gauss,
        lorentz=lorentz,
        mesh=mesh,
        device=device,
        dtype=dtype
    )


def create_spin_half_triangle_sample(
        mesh: Mesh = None,
        gauss: Linewidth = 0.001,
        lorentz: Linewidth = 0.0005,
        ham_strain: HamiltonianStrain = None
) -> spin_model.SolidSample:
    """Construct three equivalent spin-1/2 electrons with rhombic pair interactions.

    :param mesh: MaRs mesh, a Delaunay frequency, or a pair of initial and
        interpolation frequencies. A mesh object sets the device and dtype.
    :param gauss: Gaussian FWHM in tesla. Pass None to disable.
    :param lorentz: Lorentzian FWHM in tesla. Pass None to disable.
    :param ham_strain: Hamiltonian strain FWHM in hertz. Pass a scalar,
        two or three components, or None to disable.
    :return: A powder sample with the specified mesh and linewidths.
    :rtype: spin_model.SolidSample
    """
    mesh, device, dtype = _prepare_mesh(mesh)
    g = spin_model.Interaction((2.05, 2.10, 2.25), device=device, dtype=dtype)

    coupling = (spin_model.Interaction(_cm_to_hz(0.25), device=device, dtype=dtype) +
                spin_model.DEInteraction([4e9, 0.4e9], frame=[0.5, 0.8, 0.2], device=device, dtype=dtype))

    pairs = [(i, j, coupling) for i in range(3) for j in range(i + 1, 3)]

    system = spin_model.SpinSystem(electrons=[0.5] * 3, g_tensors=[g] * 3, electron_electron=pairs, device=device, dtype=dtype)

    return spin_model.SolidSample(
        base_spin_system=system,
        ham_strain=ham_strain,
        gauss=gauss,
        lorentz=lorentz,
        mesh=mesh,
        device=device,
        dtype=dtype
    )


def create_central_site_cluster_sample(
        mesh: Mesh = None,
        gauss: Linewidth = 0.001,
        lorentz: Linewidth = 0.0005,
        ham_strain: HamiltonianStrain = None
) -> spin_model.SolidSample:
    """Construct a central spin-1/2 electron and three equivalent peripheral electrons.

    :param mesh: MaRs mesh, a Delaunay frequency, or a pair of initial and
        interpolation frequencies. A mesh object sets the device and dtype.
    :param gauss: Gaussian FWHM in tesla. Pass None to disable.
    :param lorentz: Lorentzian FWHM in tesla. Pass None to disable.
    :param ham_strain: Hamiltonian strain FWHM in hertz. Pass a scalar,
        two or three components, or None to disable.
    :return: A powder sample with the specified mesh and linewidths.
    :rtype: spin_model.SolidSample
    """
    mesh, device, dtype = _prepare_mesh(mesh)
    g_center = spin_model.Interaction(2.0023, device=device, dtype=dtype)
    g_outer = spin_model.Interaction((2.02, 2.05, 2.08), device=device, dtype=dtype)

    center_outer = (spin_model.Interaction(_cm_to_hz(0.12), device=device, dtype=dtype) +
                    spin_model.DEInteraction([1.5e9, 0.15e9], frame=[0.2, 0.7, 0.4], device=device, dtype=dtype))

    outer_outer = (spin_model.Interaction(_cm_to_hz(0.03), device=device, dtype=dtype) +
                   spin_model.DEInteraction([0.8e9, 0.08e9], frame=[0.6, 0.3, 0.1], device=device, dtype=dtype))

    pairs = [(0, i, center_outer) for i in range(1, 4)] + [(i, j, outer_outer) for i in range(1, 4)
                                                           for j in range(i + 1, 4)]
    system = spin_model.SpinSystem(electrons=[0.5] * 4, g_tensors=[g_center] + [g_outer] * 3,
                                   electron_electron=pairs, device=device, dtype=dtype)

    return spin_model.SolidSample(
        base_spin_system=system,
        ham_strain=ham_strain,
        gauss=gauss,
        lorentz=lorentz,
        mesh=mesh,
        device=device,
        dtype=dtype
    )


SAMPLES = {
    "tetrahedral_cluster": create_tetrahedral_cluster_sample,
    "spin_one_triangle": create_spin_one_triangle_sample,
    "spin_half_triangle": create_spin_half_triangle_sample,
    "central_site_cluster": create_central_site_cluster_sample,
}

FIELD_SWEEPS_DEGENERATE = {
    "tetrahedral_cluster": (0.150, 0.520, 3000),
    "spin_one_triangle": (0.100, 0.500, 3000),
    "spin_half_triangle": (0.150, 0.500, 3000),
    "central_site_cluster": (0.260, 0.420, 3000),
}