from __future__ import annotations

from pathlib import Path
import typing as tp

import sys
import os

root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
sys.path.insert(0, root_dir)


import tomli


import torch
from mars.spectra_manager.utils import ComputationalDetails

from benchmark_types import broadening_type, json_object_type, path_type


test_root: Path = Path(__file__).resolve().parent
config_file: Path = test_root / "run_config.toml"


def resolve_path(path: path_type) -> Path:
    """Resolve a path relative to the test directory.

    :param path: Relative or absolute path.
    :return: Absolute path.
    """
    value: Path = Path(path).expanduser()
    return (test_root / value).resolve() if not value.is_absolute() else value.resolve()


def load_config(path: tp.Optional[path_type] = None) -> json_object_type:
    """Read the benchmark TOML settings.

    :param path: Optional TOML file path.
    :return: Configuration dictionary.
    """
    source: Path = config_file if path is None else resolve_path(path)
    with source.open("rb") as stream:
        return tp.cast(json_object_type, tomli.load(stream))


def broadening_variants(config: tp.Optional[json_object_type] = None) -> tp.Tuple[broadening_type, ...]:
    """Return the configured broadening variants.

    :param config: Configuration dictionary.
    :return: Broadening parameter mappings.
    """
    settings: json_object_type = load_config() if config is None else config
    return tuple(dict(variant) for variant in settings["broadening_variants"])


def solver_details(section: str, config: tp.Optional[json_object_type] = None) -> ComputationalDetails:
    """Construct the numerical solver settings.

    :param section: TOML solver section.
    :param config: Configuration dictionary.
    :return: MaRs computational details.
    """
    settings: json_object_type = load_config() if config is None else config
    return ComputationalDetails(**settings[section])


def torch_dtype(name: str) -> torch.dtype:
    """Return the configured floating-point dtype.

    :param name: Dtype name.
    :return: PyTorch dtype.
    """
    return {"float32": torch.float32, "float64": torch.float64}[name]
