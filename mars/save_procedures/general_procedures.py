import pathlib
import typing as tp

import torch
import numpy as np


from ..serialization import serialization
from ..spin_model import BaseSample
from ..spectra_manager import BaseResSpectra


from . import easyspin_procedures
from . import mars_procedures


def save(filepath: tp.Union[str, pathlib.Path],
         sample: tp.Optional[BaseSample] = None,
         spectra_creator: tp.Optional[BaseResSpectra] = None,
         field: tp.Optional[torch.Tensor] = None,
         format_type: tp.Optional[str] = "mars", *,
         frequency: tp.Optional[torch.Tensor] = None,
         initial_populations: tp.Optional[tp.Union[torch.Tensor, tp.Sequence[float]]] = None,
         population_basis: str = "eigen",
         mw_mode: tp.Optional[tp.Union[str, tp.Tuple[tp.Sequence[float], str]]] = None,
         spectrum: tp.Optional[torch.Tensor] = None,
         spectrum_path: tp.Optional[tp.Union[str, pathlib.Path]] = None) -> None:
    """Save native MaRs or EasySpin parameters and optionally a spectrum CSV.

    :param filepath: Destination directory (MaRs) or MAT file (EasySpin).
    :param sample: Sample to save.
    :param spectra_creator: Optional spectra manager.
    :param format_type: "mars" (default), "easyspin", or None to infer from the path.
    :param field: Field sweep in T.
    :param frequency: Frequency sweep in Hz.
    :param initial_populations: Nonthermal populations (EasySpin export only).
    :param population_basis: Basis for the supplied populations.
    :param mw_mode: Resonator mode or propagation angles in rad and polarization (EasySpin only).
    :param spectrum: Optional real one-dimensional spectrum.
    :param spectrum_path: Destination CSV; requires spectrum and its sweep axis.
    """
    if format_type is None:
        path = pathlib.Path(filepath)
        if path.is_dir() or path.suffix.lower() in ("", ".mars"):
            format_type = "mars"
        elif path.suffix.lower() == ".mat":
            format_type = "easyspin"
        else:
            raise ValueError(f"Cannot infer format from {path}")
    if sample is None:
        raise ValueError("sample is required")
    if field is not None and frequency is not None:
        raise ValueError("Specify either field or frequency, not both")
    if (spectrum is None) != (spectrum_path is None):
        raise ValueError("spectrum and spectrum_path must be supplied together")
    csv_data = None
    if spectrum is not None:
        axis = frequency if frequency is not None else field
        if (axis is None or axis.ndim != 1 or axis.numel() == 0
                or axis.shape != spectrum.shape or axis.is_complex() or spectrum.is_complex()):
            raise ValueError("CSV export requires matching real one-dimensional axis and spectrum")
        csv_path = pathlib.Path(spectrum_path)
        if csv_path.suffix.lower() != ".csv" or csv_path.resolve() == pathlib.Path(filepath).resolve():
            raise ValueError("spectrum_path must be a distinct .csv file")
        parameter_path = pathlib.Path(filepath).resolve()
        resolved_csv = csv_path.resolve()
        if csv_path.is_dir() or resolved_csv in parameter_path.parents:
            raise ValueError("spectrum_path conflicts with the parameter destination")
        if format_type == "easyspin" and parameter_path in resolved_csv.parents:
            raise ValueError("A MAT file cannot contain a spectrum directory")
        if any(parent.exists() and not parent.is_dir() for parent in csv_path.parents):
            raise ValueError("spectrum_path has a parent that is not a directory")
        csv_data = np.column_stack((axis.detach().cpu().to(torch.float64).numpy(),
                                    spectrum.detach().cpu().to(torch.float64).numpy()))
    if format_type == "mars":
        if initial_populations is not None or mw_mode is not None:
            raise NotImplementedError("These options currently require EasySpin export")
        mars_procedures.save_mars(
            filepath=filepath,
            sample=sample,
            spectra_creator=spectra_creator,
            field=field,
            frequency=frequency,
        )

    elif format_type == "easyspin":
        easyspin_procedures.save_easyspin(filepath, sample, spectra_creator, field,
            frequency=frequency, initial_populations=initial_populations,
            population_basis=population_basis, mw_mode=mw_mode)
    else:
        raise ValueError(f"Unsupported format: {format_type}")
    if csv_data is not None:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        np.savetxt(csv_path, csv_data, delimiter=",")


def load(filepath: tp.Union[str, pathlib.Path],
         format_type: tp.Optional[str] = None, serialized: bool = False,
         device: torch.device = torch.device("cpu"),
         dtype: torch.dtype = torch.float32
         ) -> tp.Union[serialization.SerializedMarsSession, serialization.MarsSession]:
    """Load experimental and sample parameters from a file.

    :param filepath: The file path to load data from.
    :param format_type: {'mars', 'easyspin'}, optional.
        The format of the saved data:
        - 'mars': Load data from native Mars format (.json and .safetensors).
        - 'easyspin': Load EasySpin data (.mat files).
        None (default) infers the format from the path.
    :param serialized: If True, return the serialized session without reconstructing the manager.
    :param device: Target device.
    :param dtype: Target floating point precision (float32 or float64).
    :return: SerializedMarsSession or MarsSession.
    """
    if format_type is None:
        ext = pathlib.Path(filepath).suffix.lower()
        if pathlib.Path(filepath).is_dir() or ext in [".mars", ""]:
            format_type = "mars"
        elif ext == ".mat":
            format_type = "easyspin"
        else:
            raise ValueError(f"Cannot infer format from extension {ext}. Please specify format_type.")
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("dtype must be torch.float32 or torch.float64")
    if serialized:
        if format_type == "mars":
            return mars_procedures.load_mars_serialized(filepath, device=device, dtype=dtype)
        elif format_type == "easyspin":
            return easyspin_procedures.load_easyspin_serialized(filepath, device=device, dtype=dtype)
        else:
            raise ValueError(f"Unsupported format: {format_type}")
    else:
        if format_type == "mars":
            return mars_procedures.load_mars(filepath, device=device, dtype=dtype)
        elif format_type == "easyspin":
            return easyspin_procedures.load_easyspin(filepath, device=device, dtype=dtype)
        else:
            raise ValueError(f"Unsupported format: {format_type}")
