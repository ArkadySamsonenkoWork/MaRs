from __future__ import annotations

import typing as tp

from ..typing import field_sweep_type
from ..utils import SampleParameters
from .base import CompositeSampleGenerator, SingleSampleGenerator
from .general_samples import general_samples
from .degenerate_samples import degenerate_samples
from .composite_samples import composite_samples

single_samples: tp.Dict[str, SingleSampleGenerator] = dict(general_samples)
single_samples.update(degenerate_samples)
sample_generators: tp.Dict[
    str, tp.Union[SingleSampleGenerator, CompositeSampleGenerator]
] = dict(single_samples)
sample_generators.update(composite_samples)


def list_samples(kind: str = "all") -> tp.List[str]:
    """List registered sample names.

    :param kind: Sample category.
    :return: Registered names.
    """
    groups = {
        "all": sample_generators,
        "single": single_samples,
        "general": general_samples,
        "degenerate": degenerate_samples,
        "composite": composite_samples,
    }
    if kind not in groups:
        raise ValueError(f"Unknown category {kind!r}")
    return list(groups[kind])


def get_sample_generator(name: str) -> tp.Union[SingleSampleGenerator, CompositeSampleGenerator]:
    """Return the named generator.

    :param name: Registered name or case label.
    :return: Sample generator.
    """
    try:
        return sample_generators[name]
    except KeyError as error:
        raise KeyError(f"Unknown generator {name!r}; choices: {list_samples()}") from error


def get_sample_parameters(name: str) -> SampleParameters:
    """Return the sample defaults.

    :param name: Registered name or case label.
    :return: Sample defaults.
    """
    return get_sample_generator(name).parameters


def field_sweep(name: str) -> field_sweep_type:
    """Return the configured field sweep.

    :param name: Registered name or case label.
    :return: Start, stop, and number of field points.
    """
    return get_sample_parameters(name).field_sweep
