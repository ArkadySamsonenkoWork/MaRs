import numpy as np

from .single import SINGLE_SAMPLES, SINGLE_FIELD_SWEEPS
from .composite import (SampleCase, COMPOSITE_SAMPLES, COMPOSITE_FIELD_SWEEPS,
                        make_sample_case, iter_sample_cases)


def list_samples(kind: str = "all") -> list[str]:
    if kind == "single":
        return list(SINGLE_SAMPLES)
    if kind == "composite":
        return list(COMPOSITE_SAMPLES)
    if kind == "all":
        return list(SINGLE_SAMPLES) + list(COMPOSITE_SAMPLES)
    raise ValueError("kind must be 'single', 'composite' or 'all'")


def is_composite(name: str) -> bool:
    if name in COMPOSITE_SAMPLES:
        return True
    if name in SINGLE_SAMPLES:
        return False
    raise KeyError(f"Unknown sample {name!r}. Known: {list_samples()}")


def get_sample(name: str, *, rng: np.random.Generator | None = None, **kwargs):
    """Build a sample by name. ``rng`` is only used by composite samples."""
    if is_composite(name):
        return COMPOSITE_SAMPLES[name](rng if rng is not None else np.random.default_rng(0), **kwargs)
    return SINGLE_SAMPLES[name](**kwargs)


def field_sweep(name: str) -> tuple[float, float, int]:
    """(B_start_T, B_stop_T, n_points) for the sample."""
    table = {**SINGLE_FIELD_SWEEPS, **COMPOSITE_FIELD_SWEEPS}
    return table[name]
