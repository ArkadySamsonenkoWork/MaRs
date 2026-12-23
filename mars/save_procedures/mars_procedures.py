import pathlib
import typing as tp
import torch
import warnings

from ..spin_model import BaseSample
from ..spectra_manager import BaseResSpectra

from ..serialization import serialization


def save_mars(filepath: tp.Union[str, pathlib.Path],
              sample: BaseSample,
              spectra_creator: tp.Optional[BaseResSpectra],
              field: tp.Optional[torch.Tensor],
              frequency: tp.Optional[torch.Tensor] = None) -> None:
    """Save data in the native Mars format.

    :param filepath: The file path or folder to save the data.
    :param sample: BaseSample instance.
    :param spectra_creator: Spectra manager instance.
    :param field: The swept magnetic field tensor in T.
    :param frequency: The swept frequency tensor in Hz.
    """
    if sample is None:
        raise ValueError("Native MaRs saving requires a sample")
    if field is not None and frequency is not None:
        raise ValueError("Specify either field or frequency, not both")
    if spectra_creator is not None and field is None and frequency is None:
        warnings.warn(
            "No sweep grid supplied; the native session will not store experimental parameters",
            UserWarning, stacklevel=2,
        )

    session = serialization.MarsSession(
        sample=sample,
        creator=spectra_creator,
        field=field,
        frequency=frequency,
    )
    session.to_file(filepath)


def load_mars(filepath: tp.Union[str, pathlib.Path],
              device: torch.device = torch.device("cpu"),
              dtype: torch.dtype = torch.float32) -> serialization.MarsSession:
    """Load data from the native Mars format.

    :param filepath: The file path or folder to load data from.
    :param device: Torch device to place the tensors on.
    :param dtype: Torch data type for the tensors.
    :return: A fully instantiated MarsSession.
    """
    return serialization.MarsSession.from_file(filepath, device=device, dtype=dtype)


def load_mars_serialized(filepath: tp.Union[str, pathlib.Path],
                         device: torch.device = torch.device("cpu"),
                         dtype: torch.dtype = torch.float32
                         ) -> serialization.SerializedMarsSession:
    """Load serialized data from the native Mars format.

    :param filepath: The file path or folder to load data from.
    :param device: Target device.
    :param dtype: Target floating point precision (float32 or float64).
    :return: A SerializedMarsSession dataclass.
    """
    return serialization.SerializedMarsSession.from_file(filepath, device=device, dtype=dtype)
