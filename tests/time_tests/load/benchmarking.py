from __future__ import annotations

import dataclasses
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import re
import time
import typing as tp
import uuid
import sys
import os

root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
sys.path.insert(0, root_dir)

import numpy as np
import torch

from mars import spectra_manager, spin_model
from mars.spectra_manager.utils import ComputationalDetails
from mars.test_system import list_samples

from config import broadening_variants, load_config, resolve_path, solver_details, torch_dtype
from reference_spectra import (
    case_id, case_metadata, field_sweep, file_hash, load_spectrum,
    make_calculation, make_sample, read_json, runtime_metadata,
    save_spectrum, spectrum_data, write_json,
)
from benchmark_types import (
    broadening_type, comparison_type, field_sweep_type, field_sweeps_type,
    json_object_type, path_type, run_plan_type,
)


def _synchronize(device: torch.device) -> None:
    """Synchronize pending accelerator operations.

    :param device: Calculation device.
    :return: None.
    """
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def time_spectrum_calculation(
    sample: spin_model.SolidSample,
    creator: spectra_manager.StationarySpectra,
    fields: torch.Tensor,
    n_warmup: int,
    n_iterations: int,
) -> tp.Tuple[torch.Tensor, tp.List[float]]:
    """Measure spectrum evaluation time only.

    :param sample: Prepared sample.
    :param creator: Prepared stationary spectrum calculator.
    :param fields: Magnetic field axis in tesla.
    :param n_warmup: Number of untimed evaluations.
    :param n_iterations: Number of timed evaluations.
    :return: Last spectrum and elapsed times in milliseconds.
    """
    if isinstance(n_warmup, bool) or not isinstance(n_warmup, int) or n_warmup < 0:
        raise ValueError("n_warmup must be a nonnegative integer.")
    if isinstance(n_iterations, bool) or not isinstance(n_iterations, int) or n_iterations < 1:
        raise ValueError("n_iterations must be a positive integer.")
    device: torch.device = torch.device(sample.device)
    times_ms: tp.List[float] = []
    with torch.inference_mode():
        for _ in range(n_warmup):
            creator(sample, fields)
        for _ in range(n_iterations):
            _synchronize(device)
            start: float = time.perf_counter()
            spectrum: torch.Tensor = creator(sample, fields)
            _synchronize(device)
            times_ms.append((time.perf_counter() - start) * 1000)
    return spectrum, times_ms


def compare_spectrum(
    fields: np.ndarray,
    spectrum: np.ndarray,
    reference_fields: np.ndarray,
    reference_spectrum: np.ndarray,
) -> comparison_type:
    """Compute spectrum errors on a common field axis.

    :param fields: Benchmark field values in tesla.
    :param spectrum: Benchmark spectrum.
    :param reference_fields: Reference field values in tesla.
    :param reference_spectrum: Reference spectrum.
    :return: Shape and relative intensity errors.
    """
    reference: np.ndarray = (
        reference_spectrum if np.array_equal(fields, reference_fields)
        else np.interp(fields, reference_fields, reference_spectrum)
    )
    ref_norm: float = float(np.linalg.norm(reference))
    spec_norm: float = float(np.linalg.norm(spectrum))
    difference: float = float(np.linalg.norm(spectrum - reference))
    shape: tp.Optional[float] = (
        float(np.linalg.norm(spectrum / spec_norm - reference / ref_norm))
        if ref_norm and spec_norm else 0.0 if not difference else None
    )
    relative: tp.Optional[float] = difference / ref_norm if ref_norm else (0.0 if not difference else None)
    return {"shape_l2_error": shape, "relative_l2_error": relative}


def run_benchmark(
    reference_dir: tp.Optional[path_type] = None,
    mesh_sizes: tp.Optional[tp.Sequence[int]] = None,
    broadenings: tp.Optional[tp.Sequence[broadening_type]] = None,
    fields: tp.Optional[field_sweeps_type] = None,
    samples: tp.Optional[tp.Sequence[str]] = None,
    n_warmup: tp.Optional[int] = None,
    n_iterations: tp.Optional[int] = None,
    freq: tp.Optional[float] = None,
    temperature: tp.Optional[float] = None,
    harmonic: tp.Optional[int] = None,
    device: tp.Optional[tp.Union[str, torch.device]] = None,
    dtype: tp.Optional[torch.dtype] = None,
    computational_details: tp.Optional[ComputationalDetails] = None,
    result_dir: tp.Optional[path_type] = None,
    run_label: str = "mars",
    spectrum_samples: tp.Optional[tp.Sequence[str]] = None,
    spectrum_broadening_index: int = 0,
) -> Path:
    """Benchmark prepared sample spectra against saved references.

    :param reference_dir: Reference directory relative to the test folder.
    :param mesh_sizes: Orientation mesh frequencies.
    :param broadenings: Sample broadening variants.
    :param fields: Common or per-sample field sweeps.
    :param samples: Names of sample generators.
    :param n_warmup: Number of untimed evaluations.
    :param n_iterations: Number of timed evaluations.
    :param freq: Microwave frequency in hertz.
    :param temperature: Temperature in kelvin.
    :param harmonic: Spectrum derivative order.
    :param device: Calculation device.
    :param dtype: Calculation dtype.
    :param computational_details: Benchmark solver settings.
    :param result_dir: Output directory relative to the test folder.
    :param run_label: Label stored in run metadata.
    :param spectrum_samples: Samples whose edge-mesh spectra are retained.
    :param spectrum_broadening_index: Variant selected for saving spectra.
    :return: Completed benchmark directory.
    """
    config: json_object_type = load_config()
    reference_dir = config["reference"]["output_dir"] if reference_dir is None else reference_dir
    result_dir = config["benchmark"]["result_dir"] if result_dir is None else result_dir
    mesh_sizes = config["benchmark"]["mesh_sizes"] if mesh_sizes is None else mesh_sizes
    broadenings = broadening_variants(config) if broadenings is None else broadenings
    samples = tuple(list_samples("single")) if samples is None else tuple(samples)
    n_warmup = config["benchmark"]["n_warmup"] if n_warmup is None else n_warmup
    n_iterations = config["benchmark"]["n_iterations"] if n_iterations is None else n_iterations
    freq = config["simulation"]["frequency_hz"] if freq is None else freq
    temperature = config["simulation"]["temperature_k"] if temperature is None else temperature
    harmonic = config["simulation"]["harmonic"] if harmonic is None else harmonic
    device = config["benchmark"]["device"] if device is None else device
    dtype = torch_dtype(config["benchmark"]["dtype"]) if dtype is None else dtype
    computational_details = (
        solver_details("benchmark_solver", config)
        if computational_details is None else computational_details
    )
    if not mesh_sizes or not broadenings or not samples:
        raise ValueError("Supply mesh sizes, broadening variants, and sample names.")
    if any(isinstance(size, bool) or not isinstance(size, int) or size < 4 for size in mesh_sizes):
        raise ValueError("Each mesh size must be an integer >= 4.")
    mesh_sizes = tuple(dict.fromkeys(mesh_sizes))
    samples = tuple(dict.fromkeys(samples))
    if (isinstance(spectrum_broadening_index, bool)
            or not isinstance(spectrum_broadening_index, int)
            or not 0 <= spectrum_broadening_index < len(broadenings)):
        raise ValueError("spectrum_broadening_index is outside the configured variants.")
    spectrum_samples = tuple() if spectrum_samples is None else tuple(spectrum_samples)
    if not set(spectrum_samples).issubset(samples):
        raise ValueError("Spectrum selections must be included in samples.")
    if (n_warmup < 0 or n_iterations < 1):
        raise ValueError("Invalid warm-up or iteration count.")

    ref_root: Path = resolve_path(reference_dir)
    manifest: json_object_type = read_json(ref_root / "manifest.json")
    if manifest.get("schema_version") != 2:
        raise ValueError("This reference set uses the previous generator interface. Regenerate it.")
    plans: tp.List[run_plan_type] = []
    for name in samples:
        sweep: field_sweep_type = field_sweep(name, fields)
        for index, variant in enumerate(broadenings):
            case: json_object_type = case_metadata(name, variant, sweep, freq, temperature, harmonic)
            key: str = case_id(case)
            if key not in manifest["entries"]:
                raise ValueError(f"Missing reference for {name}, variant {index}, sweep {sweep[:2]}.")
            entry: json_object_type = manifest["entries"][key]
            ref_metadata: json_object_type = read_json(ref_root / entry["json"])
            csv_path: Path = ref_root / entry["csv"]
            if ref_metadata["case"] != case or file_hash(csv_path) != ref_metadata["csv_sha256"]:
                raise ValueError(f"Reference metadata or checksum mismatch: {csv_path}")
            ref_x, ref_y = load_spectrum(csv_path)
            if ((ref_x[0], ref_x[-1]) != sweep[:2]
                    or ref_x.size != ref_metadata["field_points"] or ref_x.size < sweep[2]):
                raise ValueError(f"Reference field axis differs from the requested sweep: {csv_path}")
            plans.append((key, index, case, sweep, entry, ref_metadata, ref_x, ref_y))

    device = torch.device(device)
    stamp: str = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    label: str = re.sub(r"[^a-zA-Z0-9_.-]+", "_", run_label).strip("._-") or "mars"
    run_dir: Path = resolve_path(result_dir) / f"{stamp}_{label}_{uuid.uuid4().hex[:8]}"
    run_dir.mkdir(parents=True, exist_ok=False)
    run_metadata: json_object_type = {
        "schema_version": 2,
        "run_label": run_label,
        "runtime": runtime_metadata(device, dtype),
        "reference_dir": os.path.relpath(ref_root, run_dir),
        "reference_runtime": manifest["runtime"],
        "mesh_sizes": list(mesh_sizes),
        "angular_interpolation": config["benchmark"]["interpolate"],
        "n_warmup": n_warmup,
        "n_iterations": n_iterations,
        "computational_details": dataclasses.asdict(computational_details),
        "spectrum_samples": list(spectrum_samples),
        "spectrum_broadening_index": spectrum_broadening_index,
        "run_config": config,
    }
    write_json(run_dir / "metadata.json", run_metadata)
    border_meshes: tp.Set[int] = {min(mesh_sizes), max(mesh_sizes)}
    results: tp.List[json_object_type] = []
    for key, index, case, sweep, entry, ref_metadata, ref_x, ref_y in plans:
        for mesh_size in mesh_sizes:
            # Sample and calculator setup are deliberately outside the timed function.
            sample: spin_model.SolidSample = make_sample(
                case, mesh_size, device, dtype,
                interpolate=config["benchmark"]["interpolate"],
            )
            axis, creator = make_calculation(sample, sweep, case, computational_details)
            spectrum, times = time_spectrum_calculation(
                sample, creator, axis, n_warmup, n_iterations,
            )
            x, y = spectrum_data(axis, spectrum)
            row: json_object_type = {
                **case,
                "case_id": key,
                "broadening_index": index,
                "mesh_size": mesh_size,
                "orientation_count": math.prod(sample.mesh.initial_size),
                "field_points": sweep[2],
                "mean_ms": float(np.mean(times)),
                "median_ms": float(np.median(times)),
                "std_ms": float(np.std(times)),
                "times_ms": times,
                "reference_csv": entry["csv"],
                "reference_sha256": ref_metadata["csv_sha256"],
                "reference_mesh_size": ref_metadata["mesh_size"],
                "spectrum_csv": None,
                **compare_spectrum(x, y, ref_x, ref_y),
            }
            if (case["sample"] in spectrum_samples and mesh_size in border_meshes
                    and index == spectrum_broadening_index):
                path: Path = Path("spectra") / f"{case['sample']}_variant{index}_mesh{mesh_size}.csv"
                save_spectrum(run_dir / path, x, y)
                row["spectrum_csv"] = path.as_posix()
            results.append(row)
            print(f"{case['sample']} | variant {index} | mesh {mesh_size} | {row['median_ms']:.2f} ms",
                  flush=True)
    write_json(run_dir / "results.json", {"results": results})
    return run_dir


def load_benchmark_run(run_dir: path_type) -> tp.Tuple[json_object_type, tp.List[json_object_type]]:
    """Read a completed benchmark run.

    :param run_dir: Benchmark result directory.
    :return: Run metadata and result rows.
    """
    path: Path = resolve_path(run_dir)
    metadata: json_object_type = read_json(path / "metadata.json")
    if metadata.get("schema_version") != 2:
        raise ValueError(f"Unsupported benchmark schema in {path}.")
    return metadata, tp.cast(tp.List[json_object_type], read_json(path / "results.json")["results"])
