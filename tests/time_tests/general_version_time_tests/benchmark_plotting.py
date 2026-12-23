from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import typing as tp
import warnings

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from pandas.io.formats.style import Styler

json_object_type = tp.Dict[str, tp.Any]
path_type = tp.Union[str, Path]

selection_type = tp.Optional[tp.Sequence[str]]
variant_selection_type = tp.Optional[tp.Sequence[int]]
figure_key_type = tp.Tuple[str, int, int]

PAIR_KEYS: tp.List[str] = [
    "sample", "case_id", "reference_sha256", "mesh_size", "field_points",
    "broadening_index",
]
GREEN = "#d8efda"
RED = "#f6d5d4"
YELLOW = "#fff0b8"
GRAY = "#eeeeee"


@dataclass(frozen=True)
class BenchmarkRun:
    """Saved benchmark metadata and result rows, with a unique display name."""

    path: Path
    name: str
    metadata: json_object_type
    results: pd.DataFrame


@dataclass(frozen=True)
class ComparisonTolerance:
    """Practical equality thresholds, not statistical significance tests.

    Only spectral error comparisons have configurable tolerances.
    Timing comparisons always use the quadrature sum of the saved standard
    deviations, as a descriptive threshold rather than a significance test.
    """

    error_rtol: float = 1e-6
    error_atol: float = 1e-10

    def __post_init__(self) -> None:
        """Reject nonfinite or negative tolerances."""
        values = (self.error_rtol, self.error_atol)
        if any(not np.isfinite(value) or value < 0 for value in values):
            raise ValueError("Comparison tolerances must be finite and nonnegative.")


def _run_date_label(path: Path, metadata: json_object_type) -> str:
    """Use the recorded UTC run timestamp, falling back to the directory timestamp.

    Display the date and time to minute precision. Use the directory name if
    neither timestamp is valid. Discovery distinguishes same-minute runs.
    """
    value = metadata.get("runtime", {}).get("timestamp_utc")
    stamp: tp.Optional[datetime] = None
    if isinstance(value, str):
        try:
            stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            pass
    if stamp is None:
        try:
            stamp = datetime.strptime(path.name.split("_", 1)[0], "%Y%m%dT%H%M%S%f")
        except ValueError:
            return path.name
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    stamp = stamp.astimezone(timezone.utc)
    return stamp.strftime("%Y-%m-%d %H:%M")


def load_run(run_dir: path_type, name: tp.Optional[str] = None) -> BenchmarkRun:
    """Load a completed schema-version-2 run from its directory.

    :param run_dir: Absolute path or path relative to the benchmark module.
    :param name: Optional explicit label; by default use the recorded UTC run date and time.
    :return: Validated metadata and result rows.
    """
    path = Path(run_dir).expanduser()
    if not path.is_absolute():
        path = Path(__file__).resolve().parent / path
    path = path.resolve()
    with (path / "metadata.json").open(encoding="utf-8") as stream:
        metadata = json.load(stream)
    if metadata.get("schema_version") != 2:
        raise ValueError(f"Unsupported benchmark schema in {path}.")
    with (path / "results.json").open(encoding="utf-8") as stream:
        frame = pd.DataFrame(json.load(stream)["results"])
    required = set(PAIR_KEYS + ["family", "median_ms", "std_ms", "relative_l2_error",
                               "orientation_count", "spectrum_csv", "reference_csv",
                               "reference_mesh_size", "gauss", "lorentz", "ham_strain"])
    missing = required.difference(frame.columns)
    if frame.empty or missing:
        raise ValueError(f"Empty or incomplete results in {path}: {sorted(missing)}")
    if frame[PAIR_KEYS].isna().any().any() or frame.duplicated(PAIR_KEYS).any():
        raise ValueError(f"Missing or duplicate comparison keys in {path}.")
    for column in ("median_ms", "std_ms", "relative_l2_error"):
        frame[column] = pd.to_numeric(frame[column], errors="raise")
        values = frame[column].dropna().to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"Invalid {column} in {path}.")
    if frame["median_ms"].isna().any() or (frame["median_ms"] <= 0).any():
        raise ValueError(f"Median simulation times must be positive in {path}.")
    if frame["std_ms"].isna().any():
        raise ValueError(f"Missing timing standard deviations in {path}.")
    return BenchmarkRun(path, name or _run_date_label(path, metadata), metadata, frame)


def discover_runs(result_dir: path_type) -> tp.List[BenchmarkRun]:
    """Load completed runs in chronological directory-name order.

    :param result_dir: Directory containing benchmark run directories.
    :return: All completed runs; incomplete directories are ignored.
    """
    root = Path(result_dir).expanduser()
    if not root.is_absolute():
        root = Path(__file__).resolve().parent / root
    runs = [load_run(path.resolve()) for path in sorted(root.iterdir())
            if path.is_dir() and (path / "metadata.json").is_file()
            and (path / "results.json").is_file()]
    counts = {run.name: sum(other.name == run.name for other in runs) for run in runs}
    return [replace(run, name=f"{run.name} [{run.path.name.rsplit('_', 1)[-1]}]")
            if counts[run.name] > 1 else run for run in runs]


def _check_runs(runs: tp.Sequence[BenchmarkRun]) -> None:
    """Require at least one run and distinct names."""
    if not runs or len({run.name for run in runs}) != len(runs):
        raise ValueError("Supply at least one run with unique run names.")


def metadata_table(runs: tp.Sequence[BenchmarkRun]) -> pd.DataFrame:
    """Return run dates, MaRs versions, source hashes and numerical settings.

    :param runs: Loaded runs.
    :return: One column per run and one row per metadata property.
    """
    _check_runs(runs)
    records: tp.Dict[str, json_object_type] = {}
    for run in runs:
        meta = run.metadata
        runtime = meta.get("runtime", {})
        details = meta.get("computational_details", {})
        records[run.name] = {
            "Directory": run.path.name,
            "Run label": meta.get("run_label"),
            "Date and time": _run_date_label(run.path, meta),
            "MaRs version": runtime.get("mars_version"),
            "MaRs source SHA-256": runtime.get("mars_source_sha256"),
            "Device": runtime.get("device"), "Dtype": runtime.get("dtype"),
            "Processor": runtime.get("processor"), "Platform": runtime.get("platform"),
            "CUDA device": runtime.get("cuda_device"),
            "CUDA version": runtime.get("cuda_version"),
            "PyTorch": runtime.get("pytorch_version"), "Python": runtime.get("python_version"),
            "NumPy": runtime.get("numpy_version"),
            "CPU threads": runtime.get("torch_threads"),
            "Interop threads": runtime.get("torch_interop_threads"),
            "Warm-up evaluations": meta.get("n_warmup"),
            "Timed evaluations": meta.get("n_iterations"),
            "Mesh sizes": str(meta.get("mesh_sizes")),
            "Angular interpolation": meta.get("angular_interpolation"),
            "Solver settings": json.dumps(details, sort_keys=True),
            "Reference directory": meta.get("reference_dir"),
            "Reference source SHA-256": meta.get("reference_runtime", {}).get("mars_source_sha256"),
            "Saved spectrum variant": meta.get("spectrum_broadening_index"),
            "Saved spectrum rows": int(run.results["spectrum_csv"].notna().sum()),
            "Samples": run.results["sample"].nunique(),
            "Result rows": len(run.results),
        }
    return pd.DataFrame(records)


def print_run_metadata(runs: tp.Sequence[BenchmarkRun]) -> pd.DataFrame:
    """Print metadata as plain text and return the metadata table."""
    table = metadata_table(runs)
    print(table.to_string())
    return table


def _select(frame: pd.DataFrame, samples: selection_type,
            broadening_indices: variant_selection_type) -> pd.DataFrame:
    """Select sample names and variant indices without modifying the input."""
    result = frame
    if samples is not None:
        result = result[result["sample"].isin(samples)]
    if broadening_indices is not None:
        result = result[result["broadening_index"].isin(broadening_indices)]
    return result.copy()


def _warn_settings(runs: tp.Sequence[BenchmarkRun]) -> None:
    """Warn when recorded runtime or numerical settings differ from run 1."""
    runtime_fields = ("device", "dtype", "processor", "platform", "cuda_device",
                      "cuda_version", "torch_threads", "torch_interop_threads",
                      "python_version", "pytorch_version", "numpy_version")
    meta_fields = ("angular_interpolation", "n_warmup", "n_iterations", "computational_details")
    first = runs[0]
    for run in runs[1:]:
        changed = [key for key in runtime_fields if first.metadata.get("runtime", {}).get(key)
                   != run.metadata.get("runtime", {}).get(key)]
        changed += [key for key in meta_fields if first.metadata.get(key) != run.metadata.get(key)]
        if changed:
            warnings.warn(f"{first.name} vs {run.name}: settings differ ({', '.join(changed)}). "
                          "Do not attribute changes solely to the MaRs version.", stacklevel=3)


def common_results(runs: tp.Sequence[BenchmarkRun], samples: selection_type = None,
                   broadening_indices: variant_selection_type = None) -> pd.DataFrame:
    """Return long-form rows for cases present in every selected run.

    Matching uses physical case identity, reference checksum, mesh, number
    of field points and broadening index. Unmatched rows are reported and
    excluded. Run labels are stored in the 'run' column.

    :param runs: Runs to compare, in display order.
    :param samples: Sample names, or None for all samples.
    :param broadening_indices: Variant indices, or None for all variants.
    :return: Matched result rows, including original metadata columns.
    """
    _check_runs(runs)
    selected = [_select(run.results, samples, broadening_indices) for run in runs]
    common = selected[0][PAIR_KEYS].copy()
    for frame in selected[1:]:
        common = common.merge(frame[PAIR_KEYS], on=PAIR_KEYS, validate="one_to_one")
    if common.empty:
        raise ValueError("No common cases for the selected runs, samples and broadenings.")
    frames = []
    for run, frame in zip(runs, selected):
        matched = common.merge(frame, on=PAIR_KEYS, validate="one_to_one")
        if len(matched) != len(frame):
            warnings.warn(f"{run.name}: excluded {len(frame) - len(matched)} unmatched rows.",
                          stacklevel=2)
        frames.append(matched.assign(run=run.name))
    result = pd.concat(frames, ignore_index=True)
    for key in ("orientation_count", "family"):
        if (result.groupby(PAIR_KEYS)[key].nunique() > 1).any():
            warnings.warn(f"Matched cases have different {key}; inspect results before interpreting.",
                          stacklevel=2)
    return result


def _paired(run_1: BenchmarkRun, run_2: BenchmarkRun, samples: selection_type,
            broadening_indices: variant_selection_type) -> pd.DataFrame:
    """Return one row per matched case, with run-specific numeric columns."""
    data = common_results([run_1, run_2], samples, broadening_indices)
    metrics = ["median_ms", "std_ms", "relative_l2_error"]
    first = data.loc[data.run == run_1.name, PAIR_KEYS + ["family", "gauss", "lorentz", "ham_strain"] + metrics]
    second = data.loc[data.run == run_2.name, PAIR_KEYS + metrics]
    return first.merge(second, on=PAIR_KEYS, suffixes=("_1", "_2"), validate="one_to_one")


def comparison_data(run_1: BenchmarkRun, run_2: BenchmarkRun,
                    samples: selection_type = None,
                    broadening_indices: variant_selection_type = None,
                    tolerance: ComparisonTolerance = ComparisonTolerance()) -> pd.DataFrame:
    """Calculate paired speedup, error differences and practical equality.

    :param run_1: Baseline benchmark run.
    :param run_2: Candidate benchmark run.
    :param samples: Optional sample selection.
    :param broadening_indices: Optional broadening variant selection.
    :param tolerance: Spectral error equality thresholds only.
    :return: Numeric paired data; statuses are run_1, run_2, equal or missing.
    """
    _warn_settings([run_1, run_2])
    data = _paired(run_1, run_2, samples, broadening_indices)
    a, b = data.median_ms_1, data.median_ms_2
    time_limit = np.hypot(data.std_ms_1, data.std_ms_2)
    data["time_tolerance_ms"] = time_limit
    data["speedup"] = a / b
    data["speed_change_pct"] = 100 * (data.speedup - 1)
    data["time_status"] = np.where(abs(a - b) <= time_limit, "equal",
                                    np.where(a < b, "run_1", "run_2"))
    a, b = data.relative_l2_error_1, data.relative_l2_error_2
    error_limit = np.maximum(tolerance.error_atol, tolerance.error_rtol * np.maximum(abs(a), abs(b)))
    data["error_tolerance"] = error_limit
    data["relative_error_change"] = b - a
    data["error_status"] = np.where(a.isna() | b.isna(), "missing",
                                     np.where(abs(a - b) <= error_limit, "equal",
                                              np.where(a < b, "run_1", "run_2")))
    return data.sort_values(["family", "sample", "broadening_index", "mesh_size"])


def _comparison_style(data: pd.DataFrame, columns: tp.Sequence[str], status: str,
                      labels: tp.Mapping[str, str], caption: str,
                      formats: tp.Mapping[str, str]) -> Styler:
    """Color comparison values using a fixed run-1/run-2 color convention."""
    data = data.assign(gauss_mT=data.gauss.map(lambda v: f"{1000*v:.6g}"),
                       lorentz_mT=data.lorentz.map(lambda v: f"{1000*v:.6g}"),
                       ham_strain_label=data.ham_strain.map(_strain_label))
    keys = ["family", "sample", "broadening_index", "gauss_mT", "lorentz_mT", "ham_strain_label", "mesh_size"]
    table = data[keys + list(columns)].reset_index(drop=True).rename(columns=labels)
    colors = {"run_1": GREEN, "run_2": RED, "equal": YELLOW, "missing": GRAY}
    styles = pd.DataFrame("", index=table.index, columns=table.columns)
    row_styles = data[status].map(colors).reset_index(drop=True).map(
        lambda color: f"background-color: {color}; color: #202020")
    for column in columns:
        styles[labels.get(column, column)] = row_styles
    indexed = table.set_index(keys)
    indexed.index = indexed.index.set_names(["Family", "Sample", "Variant", "Gauss (mT)", "Lorentz (mT)", "Hamiltonian strain (stored units)", "Mesh"])
    style_frame = styles.drop(columns=keys).set_axis(indexed.index)
    if not indexed.index.is_unique:
        raise ValueError("Multiple physical cases share one table row; select a unique case set.")
    return (indexed.style.apply(lambda _: style_frame, axis=None)
            .format(formats, na_rep="—").set_caption(caption)
            .set_table_styles([{"selector": "caption", "props": [("caption-side", "top"), ("text-align", "left"), ("font-weight", "bold"), ("white-space", "normal"), ("padding", "8px")]}]))


def timing_table(run_1: BenchmarkRun, run_2: BenchmarkRun,
                 samples: selection_type = None, broadening_indices: variant_selection_type = None,
                 tolerance: ComparisonTolerance = ComparisonTolerance()) -> Styler:
    """Return a colored table of median simulation times and speed changes.

    Green means run 1 is faster, red means run 2 is faster, and yellow
    means the median difference is no larger than the combined saved SD.
    """
    data = comparison_data(run_1, run_2, samples, broadening_indices, tolerance)
    labels = {"median_ms_1": f"{run_1.name} median (ms)", "std_ms_1": f"{run_1.name} SD (ms)",
              "median_ms_2": f"{run_2.name} median (ms)", "std_ms_2": f"{run_2.name} SD (ms)",
              "time_tolerance_ms": "Combined SD (ms)",
              "speed_change_pct": f"{run_2.name} vs {run_1.name}: speed change (%)"}
    return _comparison_style(data, list(labels), "time_status", labels,
                             f"Baseline: {run_1.name}. Speed change = 100 × (baseline median / candidate median − 1); positive = candidate faster. "
                             f"Green: {run_1.name} faster | Red: {run_2.name} faster | "
                             "Yellow: absolute median difference ≤ combined SD = √(SD₁² + SD₂²).",
                             {name: ("{:+.2f}" if key == "speed_change_pct" else "{:.3f}")
                              for key, name in labels.items()})


def error_table(run_1: BenchmarkRun, run_2: BenchmarkRun,
                samples: selection_type = None, broadening_indices: variant_selection_type = None,
                tolerance: ComparisonTolerance = ComparisonTolerance()) -> Styler:
    """Return a colored table of relative L² errors and absolute differences.

    Green means run 1 has lower error, red means run 2 has lower error,
    yellow means equal within tolerance, and gray means undefined error.
    """
    data = comparison_data(run_1, run_2, samples, broadening_indices, tolerance)
    labels = {"relative_l2_error_1": f"{run_1.name} error", "relative_l2_error_2": f"{run_2.name} error",
              "relative_error_change": f"Error change ({run_2.name} − {run_1.name})"}
    return _comparison_style(data, list(labels), "error_status", labels,
                             f"Baseline: {run_1.name}. Relative L² error is measured against the reference spectrum. "
                             f"Signed change = candidate error − baseline error; negative = candidate lower error. "
                             f"Green: {run_1.name} lower | Red: {run_2.name} lower | Yellow: equal within "
                             f"max({tolerance.error_atol:g}, {tolerance.error_rtol:g} × max(errors)) | Gray: undefined.",
                             {name: "{:.6e}" for name in labels.values()})


def _strain_label(value: tp.Any) -> str:
    """Format the recorded strain without treating missing values as numeric zero.

    :param value: Saved scalar, sequence or null Hamiltonian strain.
    :return: Human-readable value; JSON null may become NaN in pandas.
    """
    if value is None or (np.isscalar(value) and pd.isna(value)):
        return "not set"
    if isinstance(value, (list, tuple, np.ndarray)):
        return "[" + ", ".join(f"{v:.4g}" for v in value) + "]"
    return f"{value:.4g}"


def _variant_label(row: pd.Series) -> str:
    """Describe the actual saved broadening parameters for one physical case."""
    return (f"Gaussian: {1000 * row['gauss']:.6g} mT   |   "
            f"Lorentzian: {1000 * row['lorentz']:.6g} mT   |   "
            f"Hamiltonian strain: {_strain_label(row['ham_strain'])}")


def _run_style(index: int) -> tp.Dict[str, tp.Any]:
    """Use solid lines without markers; distinguish runs by color only."""
    return {"color": f"C{index % 10}", "linestyle": "-", "linewidth": 1.6,
            "marker": None}


def _style_axis(ax: plt.Axes) -> None:
    """Apply restrained scientific plot styling without modifying global rcParams."""
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(direction="out", labelsize=10)
    ax.grid(False)


def broadening_table(runs: tp.Sequence[BenchmarkRun], samples: selection_type = None,
                     broadening_indices: variant_selection_type = None) -> pd.DataFrame:
    """List actual saved broadening parameters and retained spectrum meshes.

    Gaussian and Lorentzian FWHMs are converted from T to mT. Hamiltonian strain
    is reported in stored units, with null displayed as not set. Each row
    describes a sample, variant and run, not the current TOML configuration.
    Spectrum availability requires an existing CSV in the saved run directory.
    """
    records: tp.List[json_object_type] = []
    for run in runs:
        rows = _select(run.results, samples, broadening_indices)
        for (sample, variant, case_id), group in rows.groupby(["sample", "broadening_index", "case_id"], sort=True):
            first = group.iloc[0]
            saved = sorted({int(row.mesh_size) for row in group.itertuples()
                            if pd.notna(row.spectrum_csv) and (run.path / row.spectrum_csv).is_file()})
            records.append({"Run": run.name, "Sample": sample, "Variant": variant,
                            "Gaussian FWHM (mT)": 1000*first.gauss,
                            "Lorentzian FWHM (mT)": 1000*first.lorentz,
                            "Hamiltonian strain (stored units)": _strain_label(first.ham_strain),
                            "Result meshes": ", ".join(map(str, sorted(group.mesh_size.unique()))),
                            "Saved spectrum meshes": ", ".join(map(str, saved)) if saved else "None"})
    return pd.DataFrame(records)


def _spectrum(path: Path, checksum: tp.Optional[str] = None) -> tp.Tuple[np.ndarray, np.ndarray]:
    """Read a saved spectrum and optionally validate its SHA-256 checksum."""
    if checksum is not None and hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
        raise ValueError(f"Reference checksum mismatch: {path}")
    data = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    if (data.shape[1] != 2 or len(data) < 3 or not np.isfinite(data).all()
            or not (np.diff(data[:, 0]) > 0).all()):
        raise ValueError(f"Invalid spectrum CSV: {path}")
    return data[:, 0], data[:, 1]


def _amplitude(y: np.ndarray, normalize: bool) -> np.ndarray:
    """Scale each curve to unit maximum absolute amplitude for shape comparison.

    :param y: Saved spectral amplitudes.
    :param normalize: Apply peak normalization if True.
    :return: Display amplitudes. An identically zero curve remains zero.
    """
    peak = float(np.max(np.abs(y)))
    return y / peak if normalize and peak > 0 else y


def _single_case(group: pd.DataFrame) -> None:
    """Reject ambiguous plots that would combine different physical cases."""
    if group["case_id"].nunique() != 1 or group["reference_sha256"].nunique() != 1:
        raise ValueError("Multiple physical cases or references share a sample/variant selection.")
    if group.duplicated(["run", "mesh_size"]).any():
        raise ValueError("Multiple field grids share a sample/variant/mesh selection.")


def plot_spectra_comparison(run_1: BenchmarkRun, run_2: BenchmarkRun,
                            samples: selection_type = None,
                            mesh_sizes: tp.Sequence[int] = (20, 80),
                            broadening_indices: variant_selection_type = None,
                            normalize: bool = True,
                            reference_dir: tp.Optional[path_type] = None) -> tp.Dict[figure_key_type, Figure]:
    """Plot reference, run 1 and run 2 for each sample, variant and mesh.

    :param run_1: Baseline run.
    :param run_2: Candidate run.
    :param samples: Samples to plot; None selects all matched samples.
    :param mesh_sizes: Requested mesh sizes, normally 20 and 80.
    :param broadening_indices: Explicit variants to request; None selects all
        variants, as in the other analysis functions.
    :param normalize: Scale each spectrum by its own maximum absolute amplitude.
    :param reference_dir: Optional replacement reference directory (checksum verified).
    :return: One single-axis overlay per (sample, variant, mesh).
    Missing CSV files are explicitly reported; incomplete overlays are skipped.
    No spectrum is reconstructed.
    """
    data = common_results([run_1, run_2], samples, broadening_indices)
    figures: tp.Dict[figure_key_type, Figure] = {}
    for (sample, variant), group in data.groupby(["sample", "broadening_index"], sort=False):
        _single_case(group)
        for mesh in mesh_sizes:
            rows = group[group.mesh_size == mesh]
            if rows.empty:
                warnings.warn(f"Missing mesh {mesh} for {sample}, variant {variant}.", stacklevel=2)
                continue
            first = rows[rows.run == run_1.name].iloc[0]
            second = rows[rows.run == run_2.name].iloc[0]
            reference_candidates = [run.path / run.metadata["reference_dir"] / row.reference_csv
                                    for run, row in ((run_1, first), (run_2, second))]
            if reference_dir is not None:
                reference_candidates.insert(0, Path(reference_dir).expanduser() / first.reference_csv)
            ref_path = next((path for path in reference_candidates if path.is_file()), None)
            if ref_path is None:
                warnings.warn(f"Reference spectrum missing for {sample}, variant {variant}, mesh {mesh}.",
                              stacklevel=2)
                continue
            ref_x, ref_y = _spectrum(ref_path, first.reference_sha256)
            curves: tp.List[tp.Optional[tp.Tuple[np.ndarray, np.ndarray]]] = [(ref_x, ref_y)]
            for run, row in ((run_1, first), (run_2, second)):
                if pd.isna(row.spectrum_csv) or not (run.path / row.spectrum_csv).is_file():
                    warnings.warn(f"{run.name}: spectrum CSV missing for {sample}, variant {variant}, "
                                  f"mesh {mesh}.", stacklevel=2)
                    curves.append(None)
                else:
                    curves.append(_spectrum(run.path / row.spectrum_csv))
            if any(curve is None for curve in curves):
                continue
            figure, ax = plt.subplots(figsize=(8.5, 4.5), layout="constrained")
            ax.set_title(f"{sample} | mesh {mesh}\n{_variant_label(first)}", fontsize=11)
            labels = [f"Reference (mesh {first.reference_mesh_size})", run_1.name, run_2.name]
            # Draw reference last so its dashed line remains visible even when curves coincide.
            handles: tp.Dict[int, tp.Any] = {}
            zero_labels: tp.List[str] = []
            for i in (1, 2, 0):
                curve = curves[i]
                if curve is None:
                    continue
                x, y = curve
                if normalize and not np.any(y):
                    zero_labels.append(labels[i])
                if i == 0:
                    style = {"color": "0.15", "linestyle": "--", "linewidth": 1.4,
                             "zorder": 5}
                else:
                    style = _run_style(i - 1)
                handles[i], = ax.plot(1000 * x, _amplitude(y, normalize), label=labels[i], **style)
            ax.set(xlabel="Magnetic field (mT)",
                   ylabel="Normalized spectrum" if normalize else "Spectrum (stored units)")
            _style_axis(ax)
            ax.legend(handles=[handles[i] for i in (0, 1, 2) if i in handles],
                      loc="best", frameon=False)
            notes = []
            if zero_labels:
                notes.append("Zero spectrum (not normalizable): " + ", ".join(zero_labels))
            if notes:
                ax.text(0.01, 0.02, "\n".join(notes), transform=ax.transAxes, fontsize=8,
                        va="bottom", bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"})
            figures[(str(sample), int(variant), int(mesh))] = figure
    return figures


def plot_mesh_dependence(runs: tp.Sequence[BenchmarkRun], samples: selection_type = None,
                         broadening_indices: variant_selection_type = None,
                         log_error: bool = False, log_time: bool = False) -> tp.Dict[tp.Tuple[str, int], Figure]:
    """Compare all runs on two adjacent axes for each sample and broadening.

    :param runs: Runs to compare on common physical cases.
    :param samples: Optional sample selection.
    :param broadening_indices: Optional broadening selection.
    :param log_error: Use a logarithmic error axis; zero values are omitted with a warning.
    :param log_time: Use a logarithmic timing axis; nonpositive lower error bars are clipped.
    :return: One figure per sample and broadening variant. Timing bars show ±1 stored SD.
        Relative L² errors are the original saved, unnormalized error values.
    """
    data = common_results(runs, samples, broadening_indices)
    figures: tp.Dict[tp.Tuple[str, int], Figure] = {}
    for (sample, variant), group in data.groupby(["sample", "broadening_index"], sort=False):
        _single_case(group)
        figure, (ax_error, ax_time) = plt.subplots(1, 2, figsize=(10, 4.5),
                                                    sharex=True, layout="constrained")
        figure.suptitle(f"{sample}\n{_variant_label(group.iloc[0])}", fontsize=11)
        for index, run in enumerate(runs):
            rows = group[group.run == run.name].sort_values("mesh_size")
            errors = rows.relative_l2_error.to_numpy(dtype=float, copy=True)
            missing = int(np.isnan(errors).sum())
            label = run.name + (f" ({missing} undefined)" if missing else "")
            if log_error and np.any(errors == 0):
                warnings.warn(f"Zero errors omitted on log axis: {sample}, B{variant}, {run.name}.",
                              stacklevel=2)
                label += f" ({int((errors == 0).sum())} zero omitted)"
                errors[errors == 0] = np.nan
            style = _run_style(index)
            ax_error.plot(rows.mesh_size, errors, label=label, **style)
            times, std = rows.median_ms.to_numpy(), rows.std_ms.to_numpy()
            lower = np.minimum(std, times*(1-1e-6)) if log_time else std
            if log_time and np.any(std >= times):
                warnings.warn("Nonpositive lower timing error bars clipped for logarithmic axis.", stacklevel=2)
            ax_time.errorbar(rows.mesh_size, times, yerr=np.vstack([lower, std]),
                             capsize=3, label=run.name, **style)
        ax_error.set(title="Spectral error (lower is better)", ylabel="Relative L² error",
                     yscale="log" if log_error else "linear")
        ax_time.set(title="Simulation time (lower is better)", ylabel="Median time ± SD (ms)",
                    yscale="log" if log_time else "linear")
        if not log_error:
            ax_error.set_ylim(bottom=0)
            ax_error.ticklabel_format(axis="y", style="sci", scilimits=(-3, 3))
        if not log_time:
            ax_time.set_ylim(bottom=min(0, float((group.median_ms - group.std_ms).min())))
        for ax in (ax_error, ax_time):
            ax.set(xlabel="Mesh size", xticks=sorted(group.mesh_size.unique()))
            _style_axis(ax)
            ax.legend(fontsize="small", frameon=False)
        if not group.relative_l2_error.notna().any():
            ax_error.text(0.5, 0.5, "No defined relative errors", ha="center", va="center",
                          transform=ax_error.transAxes)
        figures[(str(sample), int(variant))] = figure
    return figures


def _relative_results(runs: tp.Sequence[BenchmarkRun], samples: selection_type,
                      broadening_indices: variant_selection_type) -> pd.DataFrame:
    """Compute speed and error changes relative to the first run on common cases."""
    _warn_settings(runs)
    data = common_results(runs, samples, broadening_indices)
    baseline = data.loc[data.run == runs[0].name, PAIR_KEYS + ["median_ms", "std_ms", "relative_l2_error"]]
    baseline = baseline.rename(columns={"median_ms": "baseline_ms", "std_ms": "baseline_std_ms", "relative_l2_error": "baseline_error"})
    data = data.merge(baseline, on=PAIR_KEYS, validate="many_to_one")
    data["speedup"] = data.baseline_ms / data.median_ms
    data["speed_change_pct"] = 100 * (data.speedup - 1)
    data["error_change"] = data.relative_l2_error - data.baseline_error
    combined_sd = np.hypot(data.baseline_std_ms, data.std_ms)
    delta_ms = data.baseline_ms - data.median_ms
    data["faster_beyond_sd"] = delta_ms > combined_sd
    data["slower_beyond_sd"] = delta_ms < -combined_sd
    data["within_sd"] = abs(delta_ms) <= combined_sd
    return data


def speed_statistics(runs: tp.Sequence[BenchmarkRun], samples: selection_type = None,
                     broadening_indices: variant_selection_type = None,
                     spin_dimensions: tp.Optional[tp.Mapping[str, int]] = None) -> pd.DataFrame:
    """Return matched speed statistics by all cases, family, sample and optional spin dimension.

    :param runs: Runs, with the first run serving as baseline.
    :param samples: Optional sample names.
    :param broadening_indices: Optional variant indices.
    :param spin_dimensions: Optional mapping from sample names to Hilbert-space dimensions.
        Dimensions are not recorded in the existing result schema and are never inferred.
    :return: Long table with median speed change (%), quartiles and matched case counts.
        Every physical case contributes once, independently of its simulation time.
    """
    data = _relative_results(runs, samples, broadening_indices)
    data["all"] = "All samples"
    groupings = ["all", "family", "sample"]
    if spin_dimensions is not None:
        data["spin_dimension"] = data["sample"].map(spin_dimensions)
        if data.spin_dimension.isna().any():
            missing = sorted(data.loc[data.spin_dimension.isna(), "sample"].unique())
            warnings.warn(f"Spin dimensions not supplied for {missing}; excluded only from dimension statistics.",
                          stacklevel=2)
        groupings.append("spin_dimension")
    frames = []
    for grouping in groupings:
        summary = (data.groupby([grouping, "broadening_index", "mesh_size", "run"], sort=False)
                   .speed_change_pct.agg(median_pct="median", q25_pct=lambda x: x.quantile(0.25),
                                         q75_pct=lambda x: x.quantile(0.75), n="size").reset_index())
        summary = summary.rename(columns={grouping: "group"})
        summary.insert(0, "grouping", grouping)
        frames.append(summary)
    return pd.concat(frames, ignore_index=True)


def speed_tables(runs: tp.Sequence[BenchmarkRun], samples: selection_type = None,
                 broadening_indices: variant_selection_type = None,
                 spin_dimensions: tp.Optional[tp.Mapping[str, int]] = None) -> tp.Dict[str, pd.DataFrame]:
    """Return wide speed statistics with runs as columns and mesh/variant as rows.

    :return: Tables for all samples, each family, individual samples, and optional
        Hilbert-space dimension. Each cell is median relative speed change (%)
        against the first run. Matched sample counts are included in the index.
    """
    data = speed_statistics(runs, samples, broadening_indices, spin_dimensions)
    tables: tp.Dict[str, pd.DataFrame] = {}
    for grouping, frame in data.groupby("grouping", sort=False):
        if grouping == "family":
            sections = [(str(name), part) for name, part in frame.groupby("group", sort=False)]
        else:
            sections = [(str(grouping), frame)]
        for name, part in sections:
            index = ["group", "mesh_size", "broadening_index", "n"]
            wide = part.pivot(index=index, columns="run", values="median_pct")
            tables[name] = wide.reindex(columns=[run.name for run in runs]).sort_index()
    return tables


def print_speed_statistics(runs: tp.Sequence[BenchmarkRun], samples: selection_type = None,
                           broadening_indices: variant_selection_type = None,
                           spin_dimensions: tp.Optional[tp.Mapping[str, int]] = None) -> tp.Dict[str, pd.DataFrame]:
    """Print speed tables and return the numeric DataFrames for further analysis."""
    tables = speed_tables(runs, samples, broadening_indices, spin_dimensions)
    print(f"Median relative speed change (%) versus {runs[0].name}; positive = faster.")
    for name, table in tables.items():
        print(f"\n{name}\n{table.to_string(float_format=lambda value: f'{value:+.2f}')}")
    return tables


def all_run_statistics(runs: tp.Sequence[BenchmarkRun], samples: selection_type = None,
                       broadening_indices: variant_selection_type = None) -> pd.DataFrame:
    """Summarize every run against the first using a common set of cases.

    :return: Median speed change, interquartile range, fractions classified by combined SD, and
        median signed and absolute error changes. Error changes use only cases with defined
        errors in every run; counts are reported separately for timing and error.
    """
    data = _relative_results(runs, samples, broadening_indices)
    valid = data.groupby(PAIR_KEYS).relative_l2_error.transform("count") == len(runs)
    data["common_error_change"] = data.error_change.where(valid)
    summary = (data.groupby("run", sort=False).agg(
        n_cases=("speedup", "size"),
        median_speedup=("speedup", "median"),
        median_speed_change_pct=("speed_change_pct", "median"),
        q25_speed_change_pct=("speed_change_pct", lambda x: x.quantile(0.25)),
        q75_speed_change_pct=("speed_change_pct", lambda x: x.quantile(0.75)),
        fraction_faster_beyond_sd=("faster_beyond_sd", "mean"),
        fraction_slower_beyond_sd=("slower_beyond_sd", "mean"),
        fraction_within_sd=("within_sd", "mean"),
        n_error_cases=("common_error_change", "count"),
        median_error_change=("common_error_change", "median"),
        q25_error_change=("common_error_change", lambda x: x.quantile(0.25)),
        q75_error_change=("common_error_change", lambda x: x.quantile(0.75)),
        median_absolute_error_change=("common_error_change", lambda x: x.abs().median()),
    ))
    return summary.reindex([run.name for run in runs])


def plot_all_runs(runs: tp.Sequence[BenchmarkRun], samples: selection_type = None,
                  broadening_indices: variant_selection_type = None) -> tp.Dict[str, Figure]:
    """Plot overall speed, accuracy change, and family-resolved speed heatmaps.

    :param runs: All selected runs; the first is the baseline.
    :param samples: Optional sample selection.
    :param broadening_indices: Optional variant selection.
    :return: Figures keyed by 'overview' and 'family_speed'. The overview
        shows median bars and interquartile intervals across matched cases,
        not timing uncertainty. Signed error changes preserve their direction.
    """
    summary = all_run_statistics(runs, samples, broadening_indices)
    fig, axes = plt.subplots(1, 2, figsize=(11, max(3.6, 0.48*len(runs)+1.8)), layout="constrained")
    y = np.arange(len(summary))
    med = summary.median_speed_change_pct.to_numpy()
    axes[0].barh(y, med, height=0.5, color="C0", alpha=0.8,
                 xerr=np.vstack([med-summary.q25_speed_change_pct, summary.q75_speed_change_pct-med]),
                 error_kw={"capsize": 3, "elinewidth": 1, "ecolor": "0.2"})
    axes[0].axvline(0, color="black", lw=0.8)
    axes[0].set(xlabel="Median relative speed change (%) [Q1–Q3]", yticks=y, yticklabels=summary.index)
    axes[0].invert_yaxis()
    err = summary.median_error_change.to_numpy()
    valid = np.isfinite(err)
    axes[1].barh(y[valid], err[valid], height=0.5, color="C1", alpha=0.8,
                 xerr=np.vstack([err[valid]-summary.q25_error_change.to_numpy()[valid],
                                 summary.q75_error_change.to_numpy()[valid]-err[valid]]),
                 error_kw={"capsize": 3, "elinewidth": 1, "ecolor": "0.2"})
    axes[1].axvline(0, color="black", lw=0.8)
    for i in y[~valid]:
        axes[1].text(0.02, i, "Undefined", va="center", transform=axes[1].get_yaxis_transform())
    axes[1].set(xlabel="Median change in relative L² error [Q1–Q3]", yticks=y, yticklabels=summary.index)
    axes[1].invert_yaxis()
    for ax in axes:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        _style_axis(ax)
        ax.set_ylim(len(summary)-0.5, -0.5)
    axes[1].ticklabel_format(axis="x", style="sci", scilimits=(-2, 2))
    axes[0].set_title("Positive = faster")
    axes[1].set_title(f"Negative = lower error ({int(summary.n_error_cases.iloc[0])} cases)")
    fig.suptitle(f"All runs versus {runs[0].name} | {int(summary.n_cases.iloc[0])} common timing cases")
    stats = speed_statistics(runs, samples, broadening_indices)
    family = stats[stats.grouping == "family"]
    matrix = family.pivot(index=["group", "mesh_size", "broadening_index"], columns="run", values="median_pct")
    matrix = matrix.reindex(columns=[run.name for run in runs]).sort_index()
    vals = matrix.to_numpy(dtype=float)
    limit = max(float(np.nanmax(np.abs(vals))), 1e-12)
    heat, ax = plt.subplots(figsize=(max(6, 1.3*len(runs)+3), max(4, 0.32*len(matrix)+2)), layout="constrained")
    image = ax.imshow(vals, cmap="RdBu", vmin=-limit, vmax=limit, aspect="auto")
    ax.set_xticks(np.arange(len(runs)), labels=matrix.columns, rotation=30, ha="right")
    catalog = broadening_table(runs[:1], samples, broadening_indices)
    descriptions: tp.Dict[int, str] = {}
    for variant, group in catalog.groupby("Variant"):
        params = group[["Gaussian FWHM (mT)", "Lorentzian FWHM (mT)", "Hamiltonian strain (stored units)"]].drop_duplicates()
        if len(params) == 1:
            gauss, lorentz, strain = params.iloc[0]
            descriptions[int(variant)] = f"G {gauss:.6g}, L {lorentz:.6g} mT; H {strain}"
        else:
            descriptions[int(variant)] = "sample-dependent; see broadening table"
    ax.set_yticks(np.arange(len(matrix)), labels=[f"{g} | mesh {m} | B{b}" for g,m,b in matrix.index])
    for i in range(len(matrix)):
        for j in range(len(runs)):
            if np.isfinite(vals[i, j]):
                ax.text(j, i, f"{vals[i,j]:+.1f}", ha="center", va="center", fontsize=8,
                        color="white" if abs(vals[i,j]) > 0.6*limit else "black")
    heat.colorbar(image, ax=ax, label="Median relative speed change (%)")
    ax.set_title(f"Family-resolved speed versus {runs[0].name}\nPositive = faster")
    heat.supxlabel("\n".join(f"B{index}: {text}" for index, text in descriptions.items()), fontsize=9)
    return {"overview": fig, "family_speed": heat}
