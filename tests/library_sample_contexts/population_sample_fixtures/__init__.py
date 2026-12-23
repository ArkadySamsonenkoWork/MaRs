"""population_fixtures: named (sample, context) test fixtures for MaRs.

    from population_fixtures import ContextFlags, get_sample, make_contexts, iter_cases
"""
from . import _paths
from .contexts_libraries import ContextFlags, ContextPair, ContextSet, make_contexts
from .samples_libraries import (SampleCase, get_sample, list_samples,
                                is_composite, field_sweep)
from .composer import ComposedCase, iter_cases, compose_single, compose_composite
