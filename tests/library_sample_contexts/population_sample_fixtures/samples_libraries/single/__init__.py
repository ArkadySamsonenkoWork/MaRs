"""Samples that are a single ``SolidSample``. Factory signature: f(mesh=..., gauss=..., ...)."""
from . import ordinary, degenerate

SINGLE_SAMPLES = {**ordinary.SAMPLES, **degenerate.SAMPLES}
SINGLE_FIELD_SWEEPS = {**ordinary.FIELD_SWEEPS_ORDINARY, **degenerate.FIELD_SWEEPS_DEGENERATE}
