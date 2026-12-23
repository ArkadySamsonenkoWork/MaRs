from __future__ import annotations

import typing as tp

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
import traceback
from unittest import SkipTest

import numpy as np
import torch
from scipy.io import loadmat

from mars import particles, spin_model, spectra_manager
from mars.serialization import serialization as ser
from mars.serialization.graph_representation import GraphSpinSystem
from mars.spectra_manager.spectra_manager import StationaryFreqSpectra

DEVICE = torch.device("cpu")
DTYPE = torch.float64


def assert_tensor(actual: torch.Tensor, expected: torch.Tensor, exact: bool = True,
                  rtol: float = 1e-6, atol: float = 1e-8) -> None:
    """Compare tensor shape, dtype, device and values."""
    assert isinstance(actual, torch.Tensor), f"Expected tensor, got {type(actual)}"
    torch.testing.assert_close(actual, expected, rtol=0 if exact else rtol,
                               atol=0 if exact else atol, check_dtype=True, check_device=True)


def assert_tensor_dict(actual: dict[str, torch.Tensor], expected: dict[str, torch.Tensor],
                       exact: bool = True) -> None:
    """Compare tensor dictionary keys and values."""
    assert actual.keys() == expected.keys(), f"Tensor keys differ: {actual.keys()} vs {expected.keys()}"
    for key, tensor in expected.items():
        try:
            assert_tensor(actual[key], tensor, exact=exact)
        except AssertionError as exc:
            raise AssertionError(f"Tensor field {key}: {exc}") from exc


def tensor(values: object, dtype: torch.dtype = DTYPE) -> torch.Tensor:
    """Create a CPU tensor with the specified dtype."""
    return torch.as_tensor(values, dtype=dtype, device=DEVICE)


def create_sample(kind: str = "electron", dtype: torch.dtype = DTYPE,
                  frequency_sweep: bool = False, strain: bool = False) -> spin_model.SolidSample:
    """Create an electron, triplet, hyperfine or nuclear sample in SI units."""
    def interaction(values: Sequence[float], frame: Sequence[float] = (0., 0., 0.),
                    widths: tp.Optional[Sequence[float]] = None) -> spin_model.Interaction:
        """Create an interaction with principal values and Euler angles."""
        return spin_model.Interaction(components=values, frame=frame, strain=widths,
                                      dtype=dtype, device=DEVICE)

    spins = [1.] if kind == "triplet" else ([.5, .5] if kind == "hyperfine" else [.5])
    g = [interaction((2.02 + i*.04, 2.04 + i*.04, 2.06 + i*.04),
                     widths=(.001, .002, .003) if strain else None)
         for i in range(len(spins))]
    nuclei = []
    en, ee, nn = [], [], []
    if kind == "triplet":
        ee = [(0, 0, spin_model.DEInteraction((200e6, 50e6), frame=(.1,.2,.3),
                                            dtype=dtype, device=DEVICE))]
    elif kind in ("hyperfine", "nuclear"):
        complex_dtype = torch.complex64 if dtype == torch.float32 else torch.complex128
        nuclei = [particles.Nucleus(label, device=DEVICE, complex_dtype=complex_dtype)
                  for label in ("14N", "1H")]
        if kind == "hyperfine":
            en = [(i, j, interaction(tuple((1+6*i+3*j+k)*1e6 for k in range(3)),
                                      (.1+.1*i, .2+.1*j, .3),
                                      (1e4,2e4,3e4) if strain else None))
                  for i in range(2) for j in range(2)]
        else:
            nn = [(0, 0, interaction((-1e6,-2e6,3e6), (.1,.2,.3))),
                  (0, 1, interaction((-1e4,-2e4,3e4), (.2,.3,.4)))]
    elif kind != "electron":
        raise ValueError(f"Unknown fixture: {kind}")
    system = spin_model.SpinSystem(electrons=spins, nuclei=nuclei, g_tensors=g,
                                   electron_nuclei=en, electron_electron=ee, nuclei_nuclei=nn,
                                   dtype=dtype, device=DEVICE)
    gauss, lorentz = (2e6, 3e6) if frequency_sweep else (.0002, .0003)
    return spin_model.SolidSample(base_spin_system=system, gauss=gauss, lorentz=lorentz,
                                  mesh=(4,4), ham_strain=(1e5,2e5,3e5), dtype=dtype, device=DEVICE)


def create_field_creator(sample: spin_model.SolidSample, dtype: torch.dtype = DTYPE,
                         harmonic: int = 0, context: tp.Optional[object] = None) -> spectra_manager.StationarySpectra:
    """Create a stationary field-sweep manager."""
    kwargs = {} if context is None else {"context": context}
    return spectra_manager.StationarySpectra(freq=9.8e9, sample=sample, temperature=293.,
                                            harmonic=harmonic, dtype=dtype, device=DEVICE, **kwargs)


def assert_spin_system(actual: ser.SerializedSpinSystem, expected: ser.SerializedSpinSystem,
                       exact: bool = True) -> None:
    """Compare serialized spin system metadata and tensors."""
    for key, value in expected.metadata.to_json_dict().items():
        observed = getattr(actual.metadata, key)
        if key.endswith("_pairs"):
            observed, value = [tuple(p) for p in (observed or [])], [tuple(p) for p in (value or [])]
        assert observed == value, f"Metadata field {key} differs"
    assert_tensor_dict(actual.to_tensor_dict(), expected.to_tensor_dict(), exact=exact)


def mat_structs(path: Path) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Read Sys and Exp structures from a MAT file."""
    data = loadmat(path, squeeze_me=False, struct_as_record=True)
    def fields(name: str) -> dict[str, np.ndarray]:
        """Read fields from a scalar MATLAB structure."""
        if name == "Exp" and name not in data:
            return {}
        item = data[name]
        if name == "Exp" and item.shape == (1,1) and item.dtype == object and item[0,0] is None:
            return {}
        assert item.shape == (1,1) and item.dtype.names is not None, f"Invalid {name} struct"
        return {key: item[key][0,0] for key in item.dtype.names}
    return fields("Sys"), fields("Exp")


def assert_array(actual: object, expected: object, rtol: float = 1e-10,
                 atol: float = 1e-12) -> None:
    """Compare MATLAB arrays after removing singleton dimensions."""
    a, e = np.squeeze(np.asarray(actual)), np.squeeze(np.asarray(expected))
    assert a.shape == e.shape, f"Array shape differs: {a.shape} vs {e.shape}"
    np.testing.assert_allclose(a, e, rtol=rtol, atol=atol)


def assert_raises(expected: tp.Union[type[Exception], tuple[type[Exception], ...]],
                  action: Callable[[], object]) -> None:
    """Check that the specified exception is raised."""
    try:
        action()
    except expected:
        return
    raise AssertionError(f"Expected {expected} but no exception was raised")


@dataclass(frozen=True)
class TestResult:
    """Store the test name, outcome and diagnostic details."""
    name: str
    passed: tp.Optional[bool]
    detail: str = ""


def run_tests(tests: Sequence[Callable[[], None]], raise_on_failure: bool = True) -> list[TestResult]:
    """Run all tests and report failures."""
    results = []
    for test in tests:
        try:
            test()
        except SkipTest as exc:
            results.append(TestResult(test.__name__, None, str(exc)))
            print(f"SKIP  {test.__name__}: {exc}")
        except Exception:
            detail = traceback.format_exc()
            results.append(TestResult(test.__name__, False, detail))
            print(f"FAIL  {test.__name__}\n{detail}")
        else:
            results.append(TestResult(test.__name__, True))
            print(f"PASS  {test.__name__}")
    passed = sum(result.passed is True for result in results)
    skipped = sum(result.passed is None for result in results)
    failed = [result.name for result in results if result.passed is False]
    print(f"\n{passed} passed; {len(failed)} failed; {skipped} skipped ({len(results)} tests).")
    if raise_on_failure and failed:
        raise AssertionError("Failed: " + ", ".join(failed))
    return results

def mixed_tensors() -> dict[str, torch.Tensor]:
    """Create tensors with mixed dtypes and storage layouts."""
    return {"double": tensor([1.123456789012345, -2.5]),
            "single": tensor([1.5, -2.25], torch.float32),
            "half": tensor([1.5], torch.float16),
            "bfloat": tensor([1.5], torch.bfloat16),
            "int64": tensor([2**24+1, -3], torch.int64),
            "int16": tensor([7, -9], torch.int16),
            "uint8": tensor([0, 255], torch.uint8),
            "bool": tensor([True, False], torch.bool),
            "empty": tensor([], torch.int32),
            "scalar": tensor(2.5),
            "strided": torch.arange(24, dtype=DTYPE).reshape(4,6)[:,::2]}


def field_grid() -> torch.Tensor:
    """Return the field grid in T."""
    return torch.linspace(.31,.38,101,dtype=DTYPE,device=DEVICE)


def frequency_grid() -> torch.Tensor:
    """Return the frequency grid in Hz."""
    return torch.linspace(270e9, 290e9, 101, dtype=DTYPE, device=DEVICE)


def create_frequency_creator(sample: spin_model.SolidSample, harmonic: int = 0) -> StationaryFreqSpectra:
    """Create a stationary frequency-sweep manager at 10 T."""
    return StationaryFreqSpectra(field=10., sample=sample, temperature=293.,
                                 harmonic=harmonic, device=DEVICE, dtype=DTYPE)


def serialized_fixture(batch: tuple[int,...] = (), strained: bool = False) -> ser.SerializedSpinSystem:
    """Create a serialized electron–nucleus system with optional batch dimensions and strain."""
    def feature(values: list[list[float]]) -> torch.Tensor:
        """Expand a tensor across the specified batch dimensions."""
        v = tensor(values)
        return v.expand(*batch,*v.shape).clone()
    metadata = ser.SpinSystemMetaData(electron_spins=[.5],nucleus_labels=["14N"],nuclear_spins=[1.],
                                      electron_nucleus_pairs=[(0,0)])
    interactions = ser.SpinSystemInteractions(g_tensor_components=feature([[2.01,2.02,2.03]]),
        g_tensor_orientations=feature([[.01,.02,.03]]),hyperfine_coupling_components=feature([[1e6,2e6,3e6]]),
        hyperfine_coupling_orientations=feature([[.1,.2,.3]]))
    strain = ser.SpinSystemStrains(g_tensor_strain=feature([[.001,.002,.003]])) if strained else None
    return ser.SerializedSpinSystem(metadata,interactions,strain)


def graph_fixture(batch: tuple[int,...] = ()) -> GraphSpinSystem:
    """Create an electron–nucleus graph with optional batch dimensions."""
    return GraphSpinSystem(source=tensor([2,2],torch.long),destination=tensor([0,1],torch.long),
        components=tensor([[2.01,2.02,2.03],[.4,.4,.4],[1e6,2e6,3e6]]).expand(*batch,3,3).clone(),
        angles=tensor([[.01,.02,.03],[0.,0.,0.],[.1,.2,.3]]).expand(*batch,3,3).clone(),
        spins=tensor([.5,1.,0.]).expand(*batch,3).clone(),
        node_types=tensor([0,1,2],torch.long).expand(*batch,3).clone(),nucleus_labels=["14N"])
