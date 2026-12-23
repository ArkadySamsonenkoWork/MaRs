from __future__ import annotations

import json
import typing as tp
from pathlib import Path
import traceback

import numpy as np
import torch
from scipy.io import loadmat

from mars import spin_model, spectra_manager
from mars.test_system import get_sample_generator, SingleSampleGenerator
from mars.serialization import serialization as ser

DEVICE = torch.device("cpu")
DTYPE = torch.float64


def reference_sample(name: str, dtype: torch.dtype = DTYPE,
                     seed: tp.Optional[int] = None) -> spin_model.SolidSample:
    """Create a reference or seeded sample from mars.test_system."""
    generator = get_sample_generator(name)
    if not isinstance(generator, SingleSampleGenerator):
        raise TypeError(f"Expected a single-sample generator, got {name}")
    if seed is None:
        return generator.get_reference_sample(mesh=(5, 5), dtype=dtype, device=DEVICE)
    return generator.get_random_sample(np.random.default_rng(seed), mesh=(5, 5),
                                       dtype=dtype, device=DEVICE)


def triplet_sample(dtype: torch.dtype = DTYPE,
                   frequency_sweep: bool = False,
                   mesh: tp.Optional[tp.Tuple[int, int]] = (5, 5)) -> spin_model.SolidSample:
    """Create an anisotropic triplet sample with ZFS and strain."""
    g = spin_model.Interaction([2.013, 2.038, 2.071], frame=[0.13, 0.21, 0.37],
                               device=DEVICE, dtype=dtype)
    zfs = spin_model.DEInteraction([210e6, 43e6], frame=[0.32, 0.18, 0.44],
                                   strain=[5e6, 2e6], device=DEVICE, dtype=dtype)
    system = spin_model.SpinSystem(electrons=[1.0], g_tensors=[g],
                                   electron_electron=[(0, 0, zfs)], device=DEVICE, dtype=dtype)
    gauss, lorentz = (6e6, 9e6) if frequency_sweep else (0.0007, 0.0011)
    return spin_model.SolidSample(base_spin_system=system, mesh=mesh,
                                  gauss=gauss, lorentz=lorentz, ham_strain=[2e6, 3e6, 5e6],
                                  device=DEVICE, dtype=dtype)


def coupled_sample(dtype: torch.dtype = DTYPE) -> spin_model.SolidSample:
    """Create a coupled two-electron, two-nucleus sample with three hyperfine pairs."""
    def interaction(values: tp.Sequence[float], angles: tp.Sequence[float]) -> spin_model.Interaction:
        """Create an interaction with principal values and Euler angles."""
        return spin_model.Interaction(values, frame=angles, dtype=dtype, device=DEVICE)

    system = spin_model.SpinSystem(
        electrons=[0.5, 0.5], nuclei=["14N", "1H"],
        g_tensors=[interaction([2.01, 2.03, 2.06], [0.1, 0.2, 0.3]),
                   interaction([2.02, 2.05, 2.09], [0.2, 0.4, 0.1])],
        electron_nuclei=[(0, 1, interaction([4e6, 6e6, 9e6], [0.1, 0.3, 0.2])),
                         (1, 0, interaction([11e6, 17e6, 23e6], [0.2, 0.3, 0.4])),
                         (1, 1, interaction([13e6, 19e6, 29e6], [0.3, 0.4, 0.5]))],
        electron_electron=[(0, 1, interaction([22e6, 24e6, 29e6], [0.3, 0.2, 0.1]))],
        nuclei_nuclei=[(0, 0, interaction([-1e6, -2e6, 3e6], [0.4, 0.3, 0.2])),
                        (0, 1, interaction([-10e3, -20e3, 30e3], [0.2, 0.3, 0.4]))],
        dtype=dtype, device=DEVICE)
    return spin_model.SolidSample(base_spin_system=system, mesh=(5, 5),
                                  gauss=0.0007, lorentz=0.0011, ham_strain=[2e6, 3e6, 5e6],
                                  device=DEVICE, dtype=dtype)


def field_axis(dtype: torch.dtype = DTYPE) -> torch.Tensor:
    """Return the field grid in T."""
    return torch.linspace(0.30, 0.39, 501, dtype=dtype, device=DEVICE)


def frequency_axis(dtype: torch.dtype = DTYPE) -> torch.Tensor:
    """Return the frequency grid in Hz."""
    return torch.linspace(9.3e9, 10.7e9, 701, dtype=dtype, device=DEVICE)


def field_creator(sample: spin_model.SolidSample, harmonic: int = 0,
                  frequency: float = 9.8e9, temperature: float = 127.0) -> spectra_manager.StationarySpectra:
    """Create a thermal stationary field-sweep manager."""
    return spectra_manager.StationarySpectra(freq=frequency, sample=sample, temperature=temperature,
                                             harmonic=harmonic, dtype=sample.dtype, device=sample.device)


def assert_value(actual: torch.Tensor, expected: torch.Tensor, name: str,
                 dtype: tp.Optional[torch.dtype] = None, exact: bool = False) -> None:
    """Compare tensor shape, dtype, device and values."""
    assert isinstance(actual, torch.Tensor), f"{name}: expected a tensor"
    target = expected if dtype is None else expected.to(dtype=dtype)
    if exact or not (target.is_floating_point() or target.is_complex()):
        rtol, atol = 0.0, 0.0
    else:
        rtol = 5e-6 if target.dtype in (torch.float32, torch.complex64) else 2e-10
        scale = float(target.abs().max()) if target.numel() else 0.0
        atol = rtol * scale
    torch.testing.assert_close(actual, target, rtol=rtol, atol=atol,
                               check_dtype=True, check_device=True, msg=lambda m: f"{name}: {m}")


def assert_interaction(actual: spin_model.BaseInteraction, expected: spin_model.BaseInteraction,
                       dtype: torch.dtype, name: str) -> None:
    """Compare interaction components, molecular-frame tensor and strain."""
    assert_value(actual.components, expected.components, name + ".components", dtype)
    assert_value(actual.tensor, expected.tensor, name + ".tensor", dtype)
    a, e = actual.strain, expected.strain
    if e is None:
        assert a is None or not bool(torch.any(a != 0)), f"{name}: unexpected strain"
    elif a is None:
        assert not bool(torch.any(e != 0)), f"{name}: nonzero strain was lost"
    else:
        assert_value(a, e, name + ".strain", dtype)
        if bool(torch.any(e != 0)):
            assert_value(actual.strain_correlation, expected.strain_correlation,
                         name + ".strain_correlation", dtype)
            assert_value(actual.strained_derivatives, expected.strained_derivatives,
                         name + ".strained_derivatives", dtype)


def assert_system(actual: spin_model.SpinSystem, expected: spin_model.SpinSystem,
                  dtype: torch.dtype) -> None:
    """Compare spin identities, interactions, energy shift and spin operators."""
    assert actual.dtype == dtype and actual.device == expected.device
    assert actual.spin_system_dim == expected.spin_system_dim
    assert actual.config_shape == expected.config_shape
    assert [p.spin for p in actual.electrons] == [p.spin for p in expected.electrons]
    assert [p.nucleus_str for p in actual.nuclei] == [p.nucleus_str for p in expected.nuclei]
    assert len(actual.g_tensors) == len(expected.g_tensors)
    for i, (a, e) in enumerate(zip(actual.g_tensors, expected.g_tensors)):
        assert_interaction(a, e, dtype, f"g[{i}]")
    for name in ("electron_nuclei", "electron_electron", "nuclei_nuclei"):
        a_pairs = {(i, j): interaction for i, j, interaction in getattr(actual, name)}
        e_pairs = {(i, j): interaction for i, j, interaction in getattr(expected, name)}
        assert len(a_pairs) == len(getattr(actual, name))
        assert len(e_pairs) == len(getattr(expected, name))
        assert a_pairs.keys() == e_pairs.keys(), f"{name}: interaction pairs differ"
        for pair, interaction in e_pairs.items():
            assert_interaction(a_pairs[pair], interaction, dtype, f"{name}{pair}")
    assert_value(actual.energy_shift, expected.energy_shift, "energy_shift", dtype)
    complex_dtype = torch.complex64 if dtype == torch.float32 else torch.complex128
    assert_value(actual.operator_cache, expected.operator_cache, "spin operators", complex_dtype)


def assert_hamiltonians(actual: spin_model.SolidSample, expected: spin_model.SolidSample) -> None:
    """Compare zero-field and magnetic-field Hamiltonian terms."""
    a_terms = actual.get_hamiltonian_terms()
    e_terms = expected.get_hamiltonian_terms()
    assert len(a_terms) == len(e_terms) == 4
    dtype = torch.complex64 if actual.dtype == torch.float32 else torch.complex128
    for name, a, e in zip(("F", "Gx", "Gy", "Gz"), a_terms, e_terms):
        assert_value(a, e, name, dtype)


def assert_sample(actual: spin_model.SolidSample, expected: spin_model.SolidSample,
                  dtype: torch.dtype, check_mesh: bool = True) -> None:
    """Compare spin system, linewidths, Hamiltonian strain and optional mesh data."""
    assert type(actual) is type(expected)
    assert actual.dtype == dtype and actual.device == expected.device
    assert_system(actual.base_spin_system, expected.base_spin_system, dtype)
    for name in ("gauss", "lorentz", "base_ham_strain"):
        assert_value(getattr(actual, name), getattr(expected, name), name, dtype)
    if check_mesh:
        assert type(actual.mesh) is type(expected.mesh)
        actual_meta = dict(actual.mesh.to_json_dict())
        expected_meta = dict(expected.mesh.to_json_dict())
        for meta in (actual_meta, expected_meta):
            meta.pop("dtype", None)
            meta.pop("device", None)
        if actual.dtype == expected.dtype:
            assert json.dumps(actual_meta, sort_keys=True) == json.dumps(expected_meta, sort_keys=True)
        assert_value(actual.mesh.rotation_matrices, expected.mesh.rotation_matrices, "mesh rotations", dtype)
        assert_hamiltonians(actual, expected)


def assert_experiment(params: ser.ExperimentalParameters, axis: torch.Tensor,
                      fixed: float, sweep_type: str, harmonic: int,
                      dtype: torch.dtype = DTYPE) -> None:
    """Compare sweep coordinates, fixed resonance parameter and harmonic."""
    assert params is not None, "Experimental parameters are missing"
    assert params.sweep_type == sweep_type and params.harmonic == harmonic
    assert params.num_points == axis.shape[-1]
    assert_value(params.reconstruct_grid(), axis, "sweep coordinates", dtype)
    assert params.resonance_parameter is not None
    assert_value(params.resonance_parameter.reshape(()), axis.new_tensor(fixed), "fixed resonance parameter", dtype)


def assert_spectrum(actual: torch.Tensor, expected: torch.Tensor, rtol: float = 2e-5) -> None:
    """Compare signed spectra using the maximum error relative to the reference peak."""
    assert isinstance(actual, torch.Tensor) and isinstance(expected, torch.Tensor)
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert torch.isfinite(expected).all() and torch.isfinite(actual).all()
    peak = float(expected.abs().max())
    assert peak > 0.0, "Reference spectrum is zero; comparison would be meaningless"
    residual = float((actual - expected).abs().max()) / peak
    assert residual <= rtol, f"Maximum spectral error / reference peak = {residual:.3g} (limit {rtol:.3g})"


def mat_structs(path: Path) -> tp.Tuple[tp.Dict[str, tp.Any], tp.Dict[str, tp.Any]]:
    """Read Sys and Exp structures from a MAT file."""
    result = loadmat(path, simplify_cells=True)
    return result["Sys"], result.get("Exp", {})


def assert_array(actual: tp.Any, expected: tp.Any, name: str) -> None:
    """Compare MATLAB arrays after removing singleton dimensions."""
    actual = np.asarray(actual).squeeze()
    expected = np.asarray(expected).squeeze()
    assert actual.shape == expected.shape, f"{name}: incompatible shapes {actual.shape}, {expected.shape}"
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12, err_msg=name)


def assert_csv(path: Path, axis: torch.Tensor, spectrum: torch.Tensor) -> None:
    """Compare the saved coordinate and intensity columns."""
    data = np.loadtxt(path, delimiter=",")
    expected = np.column_stack((axis.detach().cpu().numpy(), spectrum.detach().cpu().numpy()))
    assert data.shape == expected.shape
    np.testing.assert_array_equal(data, expected)


def assert_raises(exception: tp.Type[Exception], action: tp.Callable[[], tp.Any]) -> None:
    """Check that the specified exception is raised."""
    try:
        action()
    except exception:
        return
    raise AssertionError(f"Expected {exception.__name__}")


def run_tests(tests: tp.Sequence[tp.Callable[[], None]]) -> None:
    """Run all tests and report failures."""
    failures = []
    for test in tests:
        try:
            test()
        except Exception:
            failures.append(test.__name__)
            print(f"FAIL: {test.__name__}\n{traceback.format_exc()}")
        else:
            print(f"PASS: {test.__name__}")
    print(f"{len(tests) - len(failures)}/{len(tests)} passed")
    if failures:
        raise AssertionError("Failed tests: " + ", ".join(failures))


def frequency_wave_creator(sample: spin_model.SolidSample, field: float, temperature: float,
                           harmonic: int) -> spectra_manager.StationaryFreqSpectra:
    """Create a stationary frequency-sweep manager with circular excitation."""
    calculator = spectra_manager.WaveIntensityCalculator(
        spin_system_dim=sample.spin_system_dim, disordered=sample.mesh.disordered,
        temperature=temperature, magnetization_config=spectra_manager.WaveMagnetizationConfig(
            polarization="+1", theta=0.0), device=sample.device, dtype=sample.dtype)
    return spectra_manager.StationaryFreqSpectra(field=field, sample=sample, temperature=temperature,
                                                 harmonic=harmonic, intensity_calculator=calculator,
                                                 device=sample.device, dtype=sample.dtype)
