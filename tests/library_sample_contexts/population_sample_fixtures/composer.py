"""Combine named samples and their contexts into (sample, context, description) cases."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Iterator

import numpy as np

from . import _paths  # noqa: F401
from .contexts_libraries import ContextFlags, ContextPair, ContextSet, make_contexts
from .samples_libraries import SampleCase, get_sample, is_composite, list_samples


@dataclass(frozen=True)
class ComposedCase:
    sample: object
    context: object
    description: str
    has_decay: bool
    has_thermal: bool = True
    unique_thermal_equilibrium: bool = True

    def __iter__(self):
        return iter((self.sample, self.context, self.description))

    @property
    def triple(self):
        return self.sample, self.context, self.description


def add_pair(pair: ContextPair):
    return pair.first + pair.second


def tensor_contexts(p1: ContextPair, p2: ContextPair):
    return add_pair(p1) @ add_pair(p2)


def direct_sum_contexts(p1: ContextPair, p2: ContextPair):
    from mars import concat
    return concat((add_pair(p1), add_pair(p2)))


def compose_single(name: str, sample, pair: ContextPair) -> ComposedCase:
    f = pair.flags
    return ComposedCase(
        sample, add_pair(pair),
        f"{name} : a[{pair.first_basis}] + b[{pair.second_basis}]"
        f" (decay={f.has_decay}, thermal={f.has_thermal}, secular={f.secular})",
        has_decay=f.has_decay, has_thermal=f.has_thermal,
        unique_thermal_equilibrium=f.has_thermal)


def compose_composite(name: str, case: SampleCase, cs: ContextSet) -> list[ComposedCase]:
    """Seven arrangements of the four samples and their contexts."""
    f = cs.sample_1.flags
    a, b, mul, ds = cs.pairs

    def mk(sample, ctx, desc, unique=f.has_thermal):
        return ComposedCase(sample, ctx, f"{name} / {desc}", f.has_decay, f.has_thermal, unique)

    return [
        mk(case.sample_1, add_pair(a), "sample_1 : c1_a + c1_b"),
        mk(case.sample_2, add_pair(b), "sample_2 : c2_a + c2_b"),
        mk(case.sample_mul, add_pair(mul), "sample_mul : cm_a + cm_b"),
        mk(case.sample_direct_sum, add_pair(ds), "sample_direct_sum : cd_a + cd_b"),
        mk(case.sample_mul, tensor_contexts(a, b), "sample_mul : (c1_a+c1_b) @ (c2_a+c2_b)"),
        mk(case.sample_direct_sum, direct_sum_contexts(a, b),
           "sample_direct_sum : concat((c1_a+c1_b, c2_a+c2_b))", unique=False),
        mk(case.sample_direct_sum, direct_sum_contexts(a, b) + add_pair(ds),
           "sample_direct_sum : concat(...) + (cd_a+cd_b)"),
    ]


def iter_cases(names: Iterable[str] | None, rng: np.random.Generator,
               flags: ContextFlags | None = None, *, n: int = 1,
               dtype=None, device="cpu", sample_kwargs: dict | None = None
               ) -> Iterator[ComposedCase]:
    """Yield ComposedCases for each named sample, ``n`` random context draws each.

    names=None means every sample in the libraries. ``sample_kwargs`` are
    forwarded to the sample factory (e.g. ``dict(mesh=(2, 3))``).
    """
    import torch
    dtype = dtype or torch.float64
    flags = flags or ContextFlags()
    for name in (list_samples() if names is None else names):
        for _ in range(n):
            if is_composite(name):
                case = get_sample(name, rng=rng, dtype=dtype, device=device, **(sample_kwargs or {}))
                cs = make_contexts(name, case, rng, flags, dtype=dtype, device=device)
                yield from compose_composite(name, case, cs)
            else:
                sample = get_sample(name, **(sample_kwargs or {}))
                pair = make_contexts(name, sample, rng, flags, dtype=dtype, device=device)
                yield compose_single(name, sample, pair)
