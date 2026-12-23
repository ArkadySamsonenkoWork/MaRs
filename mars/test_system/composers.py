from __future__ import annotations

from dataclasses import dataclass
import typing as tp

import numpy as np
from .. import concat, spin_model
from ..population.contexts import BaseContext

from .contexts import ContextGenerator, ContextPair, ContextSet
from .relaxation_parameters import RelaxationRanges, RelaxationSettings
from .samples import SampleCase, get_sample_generator, list_samples
from .samples.base import CompositeSampleGenerator
from .typing import mesh_type, rng_type
from .utils import SampleParameters


@dataclass(frozen=True)
class ComposedCase:
    """A sample, its context, and its expected properties."""

    sample: spin_model.SolidSample
    context: BaseContext
    description: str
    has_decay: bool
    has_thermal: bool
    unique_thermal_equilibrium: bool


def add_pair(pair: ContextPair) -> BaseContext:
    """Add two relaxation contexts.

    :param pair: Pair of additive contexts.
    :return: Sum of the contexts.
    """
    return pair.first + pair.second


def tensor_contexts(first: ContextPair, second: ContextPair) -> BaseContext:
    """Form the tensor product of two context pairs.

    :param first: First context pair.
    :param second: Second context pair.
    :return: Tensor-product context.
    """
    return add_pair(first) @ add_pair(second)


def direct_sum_contexts(first: ContextPair, second: ContextPair) -> BaseContext:
    """Form the direct sum of two context pairs.

    :param first: First context pair.
    :param second: Second context pair.
    :return: Direct-sum context.
    """
    return concat((add_pair(first), add_pair(second)))


def compose_single(name: str, sample: spin_model.SolidSample, pair: ContextPair) -> ComposedCase:
    """Combine a sample with one context pair.

    :param name: Registered name or case label.
    :param sample: Sample used to construct the context or case.
    :param pair: Pair of additive contexts.
    :return: Composed test case.
    """
    settings = pair.settings
    return ComposedCase(
        sample, add_pair(pair),
        f"{name}: {pair.first_basis} + {pair.second_basis}",
        settings.decay, settings.thermal, settings.thermal,
    )


def compose_composite(name: str, case: SampleCase, contexts: ContextSet) -> tp.List[ComposedCase]:
    """Construct the seven composite context cases.

    :param name: Registered name or case label.
    :param case: Composite sample case.
    :param contexts: Four context pairs.
    :return: Seven composed test cases.
    """
    first, second, coupled, summed = contexts.pairs
    settings = first.settings

    def result(
        sample: spin_model.SolidSample, context: BaseContext, description: str,
        unique: tp.Optional[bool] = None) -> ComposedCase:
        """Construct one composed case.

        :param sample: Sample used to construct the context or case.
        :param context: Context associated with the sample.
        :param description: Description of the composed case.
        :param unique: Override for uniqueness of thermal equilibrium.
        :return: Composed test case.
        """
        return ComposedCase(
            sample, context, f"{name}: {description}", settings.decay,
            settings.thermal, settings.thermal if unique is None else unique,
        )

    return [
        result(case.sample_1, add_pair(first), "first subsystem"),
        result(case.sample_2, add_pair(second), "second subsystem"),
        result(case.sample_mul, add_pair(coupled), "coupled system"),
        result(case.sample_direct_sum, add_pair(summed), "direct sum"),
        result(case.sample_mul, tensor_contexts(first, second), "tensor-product contexts"),
        result(case.sample_direct_sum, direct_sum_contexts(first, second),
               "direct-sum contexts", unique=False),
        result(case.sample_direct_sum, direct_sum_contexts(first, second) + add_pair(summed),
               "summed direct-sum contexts"),
    ]


def make_context_set(
    case: SampleCase, mode: str = "reference", rng: rng_type = None,
    settings: RelaxationSettings = RelaxationSettings(),
    ranges: tp.Optional[RelaxationRanges] = None) -> ContextSet:
    """Generate contexts for the four composite samples.

    :param case: Composite sample case.
    :param mode: Either "reference" or "random".
    :param rng: Random generator, or None for reference parameters.
    :param settings: Enabled relaxation mechanisms.
    :param ranges: Rate intervals; None selects the defaults.
    :return: Four context pairs.
    """
    if mode not in ("reference", "random"):
        raise ValueError("mode must be reference or random")
    if mode == "random" and not isinstance(rng, np.random.Generator):
        raise TypeError("random mode requires a numpy.random.Generator")
    generators = (
        ContextGenerator(case.sample_1, case.spin_dims[0], ranges),
        ContextGenerator(case.sample_2, case.spin_dims[1], ranges),
        ContextGenerator(case.sample_mul, case.spin_dims[2], ranges),
        ContextGenerator(case.sample_direct_sum, case.spin_dims[3], ranges,
                         allowed_bases=("zfs", "zeeman", "multiplet")),
    )
    pairs = [generator.get_reference_pair(settings=settings) if mode == "reference"
             else generator.get_random_pair(rng, settings=settings)
             for generator in generators]
    return ContextSet(pairs[0], pairs[1], pairs[2], pairs[3])


def iter_cases(
    names: tp.Optional[tp.Iterable[str]] = None, mode: str = "reference", rng: rng_type = None,
    n: int = 1, mesh: mesh_type = (5, 5), settings: RelaxationSettings = RelaxationSettings(),
    ranges: tp.Optional[RelaxationRanges] = None,
    sample_parameters: tp.Optional[SampleParameters] = None) -> tp.Iterator[ComposedCase]:
    """Yield reference or random composed cases.

    :param names: Sample names; None selects all names.
    :param mode: Either "reference" or "random".
    :param rng: Random generator, or None for reference parameters.
    :param n: Number of cases per sample generator.
    :param mesh: Orientation mesh or mesh resolution; default (5, 5).
    :param settings: Enabled relaxation mechanisms.
    :param ranges: Rate intervals; None selects the defaults.
    :param sample_parameters: Sample parameters; None selects generator defaults.
    :return: Iterator over composed cases.
    """
    if mode not in ("reference", "random"):
        raise ValueError("mode must be reference or random")
    if mode == "random" and not isinstance(rng, np.random.Generator):
        raise TypeError("random mode requires a numpy.random.Generator")
    for name in list_samples() if names is None else names:
        generator = get_sample_generator(name)
        for _ in range(n):
            sample = (generator.get_reference_sample(mesh, sample_parameters)
                      if mode == "reference"
                      else generator.get_random_sample(rng, mesh, sample_parameters))
            if isinstance(generator, CompositeSampleGenerator):
                contexts = make_context_set(sample, mode, rng, settings, ranges)
                yield from compose_composite(name, sample, contexts)
                continue
            context_generator = ContextGenerator(
                sample, generator.spin_dim, ranges,
                allowed_bases=generator.allowed_bases,
            )
            pair = (context_generator.get_reference_pair(settings=settings)
                    if mode == "reference"
                    else context_generator.get_random_pair(rng, settings=settings))
            yield compose_single(name, sample, pair)
