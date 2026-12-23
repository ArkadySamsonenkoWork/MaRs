from mars import constants, spin_model

from .._common import HamiltonianStrain, Linewidth, Mesh, _prepare_mesh


def create_two_electron_sample(
        mesh: Mesh = None,
        gauss: Linewidth = 0.001,
        lorentz: Linewidth = 0.001,
        ham_strain: HamiltonianStrain = 50e6
) -> spin_model.SolidSample:
    """Construct two coupled spin-1/2 electrons with isotropic exchange and dipolar coupling.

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
    g_tensor = spin_model.Interaction(
        (2.02, 2.04, 2.06),
        device=device,
        dtype=dtype
    )

    exchange = spin_model.Interaction(
        constants.unit_converter(1.0, "cm-1_to_Hz"),
        device=device,
        dtype=dtype
    )

    dipolar = spin_model.DEInteraction(
        [100e6, 10e6],
        device=device,
        dtype=dtype
    )

    total_interaction = exchange + dipolar

    spin_sys = spin_model.SpinSystem(
        electrons=[0.5, 0.5],
        g_tensors=[g_tensor, g_tensor],
        electron_electron=[(0, 1, total_interaction)],
        device=device,
        dtype=dtype
    )

    sample = spin_model.SolidSample(
        base_spin_system=spin_sys,
        ham_strain=ham_strain,
        gauss=gauss,
        lorentz=lorentz,
        mesh=mesh,
        device=device,
        dtype=dtype
    )

    return sample


def create_three_electron_sample(
        mesh: Mesh = None,
        gauss: Linewidth = 0.0015,
        lorentz: Linewidth = 0.0015,
        ham_strain: HamiltonianStrain = 30e6
) -> spin_model.SolidSample:
    """Construct three spin-1/2 electrons with pairwise exchange and distinct dipolar tensors.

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
    g_tensor = spin_model.Interaction((2.00, 2.00, 2.00), device=device, dtype=dtype)

    exchange_val = constants.unit_converter(0.5, "cm-1_to_Hz")
    exchange = spin_model.Interaction(exchange_val, device=device, dtype=dtype)

    dipolar12 = spin_model.DEInteraction([80e6, 8e6], device=device, dtype=dtype)
    dipolar13 = spin_model.DEInteraction([60e6, 6e6], device=device, dtype=dtype)
    dipolar23 = spin_model.DEInteraction([70e6, 7e6], device=device, dtype=dtype)

    spin_sys = spin_model.SpinSystem(
        electrons=[0.5, 0.5, 0.5],
        g_tensors=[g_tensor, g_tensor, g_tensor],
        electron_electron=[
            (0, 1, exchange + dipolar12),
            (0, 2, exchange + dipolar13),
            (1, 2, exchange + dipolar23)
        ],
        device=device,
        dtype=dtype
    )

    sample = spin_model.SolidSample(
        base_spin_system=spin_sys,
        ham_strain=ham_strain,
        gauss=gauss,
        lorentz=lorentz,
        mesh=mesh,
        device=device,
        dtype=dtype
    )
    return sample


def create_four_electron_sample(
        mesh: Mesh = None,
        gauss: Linewidth = 0.002,
        lorentz: Linewidth = 0.002,
        ham_strain: HamiltonianStrain = 20e6
) -> spin_model.SolidSample:
    """Construct four spin-1/2 electrons with the same exchange and dipolar tensors on every pair.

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
    g_tensor = spin_model.Interaction((2.00, 2.00, 2.00), device=device, dtype=dtype)
    exchange_val = constants.unit_converter(0.3, "cm-1_to_Hz")
    exchange = spin_model.Interaction(exchange_val, device=device, dtype=dtype)

    interactions = []
    dipolar_vals = [(100e6, 10e6), (100e6, 10e6), (100e6, 10e6), (100e6, 10e6), (100e6, 10e6), (100e6, 10e6)]

    pair_idx = 0
    for i in range(4):
        for j in range(i + 1, 4):
            dipolar = spin_model.DEInteraction(dipolar_vals[pair_idx], device=device, dtype=dtype)
            interactions.append((i, j, exchange + dipolar))
            pair_idx += 1

    spin_sys = spin_model.SpinSystem(
        electrons=[0.5, 0.5, 0.5, 0.5],
        g_tensors=[g_tensor] * 4,
        electron_electron=interactions,
        device=device,
        dtype=dtype
    )

    sample = spin_model.SolidSample(
        base_spin_system=spin_sys,
        ham_strain=ham_strain,
        gauss=gauss,
        lorentz=lorentz,
        mesh=mesh,
        device=device,
        dtype=dtype
    )
    return sample


def create_electron_pair_nitrogen_sample(
        mesh: Mesh = None,
        gauss: Linewidth = 0.0012,
        lorentz: Linewidth = 0.0012,
        ham_strain: HamiltonianStrain = 40e6
) -> spin_model.SolidSample:
    """Construct two spin-1/2 electrons coupled to one nitrogen-14 nucleus.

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
    g_tensor = spin_model.Interaction((2.02, 2.04, 2.06), device=device, dtype=dtype)
    A_tensor = spin_model.Interaction((20e6, 20e6, 70e6), device=device, dtype=dtype)

    exchange = spin_model.Interaction(
        constants.unit_converter(0.8, "cm-1_to_Hz"),
        device=device,
        dtype=dtype
    )
    dipolar = spin_model.DEInteraction([100e6, 10e6], device=device, dtype=dtype)

    spin_sys = spin_model.SpinSystem(
        electrons=[0.5, 0.5],
        nuclei=["14N"],
        g_tensors=[g_tensor, g_tensor],
        electron_nuclei=[
            (0, 0, A_tensor),
            (1, 0, A_tensor)
        ],
        electron_electron=[(0, 1, exchange + dipolar)],
        device=device,
        dtype=dtype
    )

    sample = spin_model.SolidSample(
        base_spin_system=spin_sys,
        ham_strain=ham_strain,
        gauss=gauss,
        lorentz=lorentz,
        mesh=mesh,
        device=device,
        dtype=dtype
    )
    return sample


def create_manganese_sample(
        mesh: Mesh = None,
        gauss: Linewidth = 0.0015,
        lorentz: Linewidth = 0.0015,
        ham_strain: HamiltonianStrain = 60e6
) -> spin_model.SolidSample:
    """Construct an S=5/2 electron coupled to manganese-55, with strained zero-field splitting.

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
    g_tensor = spin_model.Interaction((2.02, 2.04, 2.10), device=device, dtype=dtype)

    A_hf = spin_model.Interaction(300e6, device=device, dtype=dtype)

    zfs = spin_model.DEInteraction(
        [500e6, 100e6],
        strain=[50e6, 10e6],
        device=device,
        dtype=dtype
    )

    spin_sys = spin_model.SpinSystem(
        electrons=[5 / 2],
        nuclei=["55Mn"],
        g_tensors=[g_tensor],
        electron_nuclei=[(0, 0, A_hf)],
        electron_electron=[(0, 0, zfs)],
        device=device,
        dtype=dtype
    )

    sample = spin_model.SolidSample(
        base_spin_system=spin_sys,
        ham_strain=ham_strain,
        gauss=gauss,
        lorentz=lorentz,
        mesh=mesh,
        device=device,
        dtype=dtype
    )

    return sample


def create_spin_three_halves_pair_sample(
        mesh: Mesh = None,
        gauss: Linewidth = 0.0015,
        lorentz: Linewidth = 0.0015,
        ham_strain: HamiltonianStrain = 60e6
) -> spin_model.SolidSample:
    """Construct two coupled S=3/2 electrons. Both supplied single-ion ZFS terms act on site 0.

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
    g_tensor = spin_model.Interaction((2.02, 2.04, 2.12), device=device, dtype=dtype)

    zfs = spin_model.DEInteraction(
        [500e6, 100e6],
        device=device,
        dtype=dtype
    )

    dipolar = spin_model.DEInteraction(
        [100e6, 10e6],
        device=device,
        dtype=dtype
    )

    spin_sys = spin_model.SpinSystem(
        electrons=[3/2, 3/2],
        g_tensors=[g_tensor, g_tensor],
        electron_electron=[(0, 0, zfs), (0, 0, zfs), (0, 1, dipolar)],
        device=device,
        dtype=dtype
    )

    sample = spin_model.SolidSample(
        base_spin_system=spin_sys,
        ham_strain=ham_strain,
        gauss=gauss,
        lorentz=lorentz,
        mesh=mesh,
        device=device,
        dtype=dtype
    )
    return sample


SAMPLES = {
    "two_electron": create_two_electron_sample,
    "three_electron": create_three_electron_sample,
    "four_electron": create_four_electron_sample,
    "electron_pair_nitrogen": create_electron_pair_nitrogen_sample,
    "manganese": create_manganese_sample,
    "spin_three_halves_pair": create_spin_three_halves_pair_sample,
}

FIELD_SWEEPS_ORDINARY = {'two_electron': (0.3, 0.4, 1000),
 'three_electron': (0.3, 0.4, 1000),
 'four_electron': (0.3, 0.4, 1000),
 'electron_pair_nitrogen': (0.3, 0.4, 1000),
 'manganese': (0.3, 0.4, 1000),
 'spin_three_halves_pair': (0.3, 0.4, 1000),
                        }