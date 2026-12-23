from __future__ import annotations

import dataclasses
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import inspect
import json
import math
from pathlib import Path
import platform
import typing as tp

import numpy as np
import torch


import sys
import os

root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
sys.path.insert(0, root_dir)

import mars
from mars import mesher, spectra_manager, spin_model
from mars.spectra_manager.utils import ComputationalDetails
from mars.test_system import (
    CompositeSampleGenerator, SampleCase, get_sample_generator,
    get_sample_parameters, list_samples,
)
from mars.test_system.utils import SampleParameters

from config import broadening_variants, load_config, resolve_path, solver_details
from benchmark_types import (
    broadening_type, field_sweep_type, field_sweeps_type,
    json_object_type, path_type,
)


broadening_names: tp.Tuple[str, ...] = ("gauss", "lorentz", "ham_strain")


def write_json(path: Path, data: json_object_type) -> None:
    """Write a JSON artifact.

    :param path: Output file path.
    :param data: JSON metadata.
    :return: None.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def read_json(path: Path) -> json_object_type:
    """Read a JSON artifact.

    :param path: Input file path.
    :return: JSON metadata.
    """
    with path.open(encoding="utf-8") as stream:
        return tp.cast(json_object_type, json.load(stream))


def file_hash(path: Path) -> str:
    """Return the SHA-256 digest of a file.

    :param path: Input file path.
    :return: Hexadecimal digest.
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


def runtime_metadata(device: torch.device, dtype: torch.dtype) -> json_object_type:
    """Record the MaRs build and runtime environment.

    :param device: Calculation device.
    :param dtype: Calculation dtype.
    :return: Runtime metadata.
    """
    package: Path = Path(mars.__file__).resolve().parent
    source = hashlib.sha256()
    for path in sorted(package.rglob("*.py")):
        source.update(path.relative_to(package).as_posix().encode())
        source.update(bytes.fromhex(file_hash(path)))
    try:
        version: str = metadata.version("mars-epr")
    except metadata.PackageNotFoundError:
        version = getattr(mars, "__version__", "unknown")
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mars_version": version,
        "mars_source_sha256": source.hexdigest(),
        "python_version": platform.python_version(),
        "pytorch_version": str(torch.__version__),
        "numpy_version": np.__version__,
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "device": str(device),
        "cuda_device": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "cuda_version": torch.version.cuda,
        "dtype": str(dtype),
        "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
    }


def field_sweep(sample_name: str, fields: tp.Optional[field_sweeps_type] = None) -> field_sweep_type:
    """Resolve a sample's field sweep.

    :param sample_name: Registered generator name.
    :param fields: Optional common sweep or per-sample sweeps.
    :return: Field start, stop, and number of points.
    """
    values: tp.Sequence[float] = (
        get_sample_parameters(sample_name).field_sweep if fields is None
        else fields[sample_name] if isinstance(fields, tp.Mapping) else fields
    )
    if len(values) != 3:
        raise ValueError("A field sweep must contain start, stop, and point count.")
    start, end, points = values
    if not math.isfinite(start) or not math.isfinite(end) or not 0 <= start < end:
        raise ValueError(f"Invalid field range for {sample_name}: {values}")
    if isinstance(points, bool) or not isinstance(points, (int, np.integer)) or points < 3:
        raise ValueError(f"Field points must be an integer >= 3 for {sample_name}.")
    return float(start), float(end), int(points)


def generator_fingerprint(name: str) -> str:
    """Identify a generator's reference definition.

    :param name: Registered generator name.
    :return: Reference definition checksum.
    """
    generator = get_sample_generator(name)
    definition: json_object_type = {
        "source": inspect.getsource(type(generator)),
        "parameters": generator.reference_parameters,
        "defaults": dataclasses.asdict(generator.parameters),
    }
    payload: str = json.dumps(definition, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()


def case_metadata(
    sample_name: str, variant: broadening_type, sweep: field_sweep_type,
    freq: float, temperature: float, harmonic: int,
) -> json_object_type:
    """Describe a physical reference case.

    :param sample_name: Registered generator name.
    :param variant: Sample broadening overrides.
    :param sweep: Magnetic field sweep.
    :param freq: Microwave frequency in hertz.
    :param temperature: Temperature in kelvin.
    :param harmonic: Spectrum derivative order.
    :return: Reference case metadata.
    """
    generator = get_sample_generator(sample_name)
    unknown: tp.Set[str] = set(variant).difference(broadening_names)
    if unknown:
        raise ValueError(f"Unknown broadening keys: {sorted(unknown)}")
    defaults: SampleParameters = generator.parameters
    broadening: json_object_type = {
        "gauss": variant.get("gauss", defaults.gauss),
        "lorentz": variant.get("lorentz", defaults.lorentz),
        "ham_strain": variant.get("ham_strain", defaults.ham_strain),
    }
    for key in ("gauss", "lorentz"):
        raw = broadening[key]
        value: float = float(torch.as_tensor(raw).item()) if raw is not None else 0.0
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{key} must be a finite nonnegative FWHM.")
        broadening[key] = value
    strain = broadening["ham_strain"]
    if strain is not None:
        values: np.ndarray = np.asarray(torch.as_tensor(strain).cpu().tolist(), dtype=float)
        if (values.ndim > 1 or values.size not in (1, 2, 3)
                or not np.isfinite(values).all() or (values < 0).any()):
            raise ValueError("ham_strain must contain one to three nonnegative FWHMs.")
        broadening["ham_strain"] = (
            float(values.item()) if values.size == 1 else values.tolist()
        )
    if not math.isfinite(freq) or freq <= 0 or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Frequency and temperature must be finite and positive.")
    if harmonic not in (0, 1):
        raise ValueError("harmonic must be 0 or 1.")
    family: str = (
        "composite" if isinstance(generator, CompositeSampleGenerator)
        else "degenerate" if sample_name in list_samples("degenerate") else "general"
    )
    return {
        "sample": sample_name,
        "family": family,
        "sample_kind": "coupled" if family == "composite" else "single",
        "generator_sha256": generator_fingerprint(sample_name),
        **broadening,
        "start_t": sweep[0],
        "end_t": sweep[1],
        "frequency_hz": float(freq),
        "temperature_k": float(temperature),
        "harmonic": int(harmonic),
    }


def case_id(case: json_object_type) -> str:
    """Return the stable reference identity.

    :param case: Reference case metadata.
    :return: Short SHA-256 identifier.
    """
    return hashlib.sha256(json.dumps(case, sort_keys=True, allow_nan=False).encode()).hexdigest()[:20]


def make_sample(
    case: json_object_type, mesh_size: int, device: torch.device, dtype: torch.dtype,
    interpolate: tp.Optional[bool] = None,
) -> spin_model.SolidSample:
    """Construct a reference sample using its registered generator.

    :param case: Reference case metadata.
    :param mesh_size: Initial orientation mesh frequency.
    :param device: Calculation device.
    :param dtype: Calculation dtype.
    :param interpolate: Enable angular interpolation.
    :return: Prepared solid sample.
    """
    settings: json_object_type = load_config()
    interpolate = settings["reference"]["interpolate"] if interpolate is None else interpolate
    mesh: mesher.BaseMesh = mesher.DelaunayMesh(
        initial_grid_frequency=mesh_size, interpolate=interpolate, device=device, dtype=dtype,
    )
    generator = get_sample_generator(tp.cast(str, case["sample"]))
    parameters: SampleParameters = dataclasses.replace(
        generator.parameters,
        gauss=case["gauss"], lorentz=case["lorentz"], ham_strain=case["ham_strain"],
    )
    generated: tp.Union[spin_model.SolidSample, SampleCase] = generator.get_reference_sample(
        mesh=mesh, parameters=parameters, dtype=dtype, device=device,
    )
    return generated.sample_mul if isinstance(generated, SampleCase) else generated


def make_calculation(
    sample: spin_model.SolidSample, sweep: field_sweep_type, case: json_object_type,
    computational_details: ComputationalDetails,
) -> tp.Tuple[torch.Tensor, spectra_manager.StationarySpectra]:
    """Prepare a field axis and stationary spectrum calculator.

    :param sample: Prepared solid sample.
    :param sweep: Magnetic field sweep.
    :param case: Physical case metadata.
    :param computational_details: Solver settings.
    :return: Field axis and spectrum calculator.
    """
    axis: torch.Tensor = torch.linspace(
        sweep[0], sweep[1], sweep[2], device=sample.device, dtype=sample.dtype,
    )
    creator = spectra_manager.StationarySpectra(
        freq=case["frequency_hz"], sample=sample, temperature=case["temperature_k"],
        harmonic=case["harmonic"],
        recompute_spin_parameters=load_config()["simulation"]["recompute_spin_parameters"],
        computational_details=computational_details, device=sample.device, dtype=sample.dtype,
    )
    return axis, creator


def spectrum_data(axis: torch.Tensor, spectrum: torch.Tensor) -> tp.Tuple[np.ndarray, np.ndarray]:
    """Convert a spectrum to validated NumPy arrays.

    :param axis: Field axis in tesla.
    :param spectrum: Calculated signal.
    :return: Field and signal arrays.
    """
    x: np.ndarray = axis.detach().cpu().double().numpy()
    y: np.ndarray = spectrum.detach().cpu().double().numpy()
    if y.shape != x.shape or x.ndim != 1 or not np.isfinite(y).all() or not np.isfinite(x).all():
        raise ValueError("Expected a finite spectrum with the same shape as the field axis.")
    return x, y


def save_spectrum(path: Path, axis: np.ndarray, spectrum: np.ndarray) -> None:
    """Save field values and spectrum in CSV format.

    :param path: Output CSV file.
    :param axis: Field values in tesla.
    :param spectrum: Signal values.
    :return: None.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, np.column_stack((axis, spectrum)), delimiter=",",
               header="field_t,spectrum", comments="", fmt="%.17g")


def load_spectrum(path: Path) -> tp.Tuple[np.ndarray, np.ndarray]:
    """Read and validate a saved spectrum.

    :param path: Input CSV file.
    :return: Field and signal arrays.
    """
    data: np.ndarray = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    if data.ndim != 2 or data.shape[1] != 2:
        raise ValueError(f"Expected two CSV columns in {path}.")
    x: np.ndarray = data[:, 0]
    y: np.ndarray = data[:, 1]
    if (x.size < 3 or not np.isfinite(x).all() or not np.isfinite(y).all()
            or not np.all(np.diff(x) > 0)):
        raise ValueError(f"Invalid field or spectrum data in {path}.")
    return x, y


def generate_references(
    output_dir: tp.Optional[path_type] = None,
    reference_mesh_size: tp.Optional[int] = None,
    broadenings: tp.Optional[tp.Sequence[broadening_type]] = None,
    fields: tp.Optional[field_sweeps_type] = None,
    reference_points: tp.Optional[int] = None,
    samples: tp.Optional[tp.Sequence[str]] = None,
    freq: tp.Optional[float] = None,
    temperature: tp.Optional[float] = None,
    harmonic: tp.Optional[int] = None,
    device: tp.Optional[tp.Union[str, torch.device]] = None,
    computational_details: tp.Optional[ComputationalDetails] = None,
) -> Path:
    """Generate deterministic reference spectra.

    :param output_dir: Reference directory relative to the test folder.
    :param reference_mesh_size: Orientation mesh frequency.
    :param broadenings: Sample broadening variants.
    :param fields: Common or per-sample field sweeps.
    :param reference_points: Minimum field points per reference.
    :param samples: Names of sample generators.
    :param freq: Microwave frequency in hertz.
    :param temperature: Temperature in kelvin.
    :param harmonic: Spectrum derivative order.
    :param device: Calculation device.
    :param computational_details: Reference solver settings.
    :return: Reference directory.
    """
    config: json_object_type = load_config()
    output_dir = config["reference"]["output_dir"] if output_dir is None else output_dir
    reference_mesh_size = config["reference"]["mesh_size"] if reference_mesh_size is None else reference_mesh_size
    reference_points = config["reference"]["field_points"] if reference_points is None else reference_points
    broadenings = broadening_variants(config) if broadenings is None else broadenings
    samples = tuple(list_samples("single")) if samples is None else tuple(samples)
    freq = config["simulation"]["frequency_hz"] if freq is None else freq
    temperature = config["simulation"]["temperature_k"] if temperature is None else temperature
    harmonic = config["simulation"]["harmonic"] if harmonic is None else harmonic
    device = config["reference"]["device"] if device is None else device
    computational_details = (
        solver_details("reference_solver", config)
        if computational_details is None else computational_details
    )
    if not samples or not broadenings:
        raise ValueError("Supply at least one sample and broadening variant.")
    if isinstance(reference_mesh_size, bool) or not isinstance(reference_mesh_size, int) or reference_mesh_size < 4:
        raise ValueError("reference_mesh_size must be an integer >= 4.")
    if isinstance(reference_points, bool) or not isinstance(reference_points, int) or reference_points < 3:
        raise ValueError("reference_points must be an integer >= 3.")

    plans: tp.Dict[str, tp.Tuple[json_object_type, field_sweep_type]] = {}
    for name in samples:
        sweep: field_sweep_type = field_sweep(name, fields)
        for variant in broadenings:
            case: json_object_type = case_metadata(name, variant, sweep, freq, temperature, harmonic)
            plans[case_id(case)] = (case, (sweep[0], sweep[1], max(sweep[2], reference_points)))

    target: Path = resolve_path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    if (target / "manifest.json").exists():
        raise FileExistsError(f"Reference manifest already exists: {target / 'manifest.json'}")
    device = torch.device(device)
    build: json_object_type = runtime_metadata(device, torch.float64)
    solver: json_object_type = dataclasses.asdict(computational_details)
    entries: json_object_type = {}
    with torch.inference_mode():
        for key, (case, sweep) in plans.items():
            sample: spin_model.SolidSample = make_sample(
                case, reference_mesh_size, device, torch.float64,
                interpolate=config["reference"]["interpolate"],
            )
            axis, creator = make_calculation(sample, sweep, case, computational_details)
            x, y = spectrum_data(axis, creator(sample, axis))
            relative: Path = Path(case["sample"]) / f"{key}.csv"
            path: Path = target / relative
            if path.exists():
                raise FileExistsError(path)
            save_spectrum(path, x, y)
            record: json_object_type = {
                "case": case,
                "field_points": int(len(x)),
                "mesh_size": reference_mesh_size,
                "orientation_count": math.prod(sample.mesh.initial_size),
                "angular_interpolation": config["reference"]["interpolate"],
                "computational_details": solver,
                "runtime": build,
                "run_config": config,
                "csv_sha256": file_hash(path),
            }
            write_json(path.with_suffix(".json"), record)
            entries[key] = {
                "csv": relative.as_posix(),
                "json": relative.with_suffix(".json").as_posix(),
            }
            print(f"Saved {relative.as_posix()}", flush=True)
    write_json(target / "manifest.json", {
        "schema_version": 2, "runtime": build, "run_config": config, "entries": entries,
    })
    return target
