from __future__ import annotations

import typing as tp

import numpy as np
import torch

root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
sys.path.insert(0, root_dir)

from mars import mesher, spin_model
from mars.test_system import (
    CompositeSampleGenerator, ContextGenerator, RelaxationSettings, SampleCase,
    get_sample_generator, get_sample_parameters, iter_cases, list_samples,
)


def test_sample_catalog() -> None:
    """Check sample categories and fixed dimensions.

    :return: None.
    """
    names: tp.List[str] = list_samples()
    assert len(names) == 15
    assert len(list_samples("single")) == 10
    assert len(list_samples("general")) == 6
    assert len(list_samples("degenerate")) == 4
    assert len(list_samples("composite")) == 5
    assert all(get_sample_parameters(name).field_sweep[2] >= 3 for name in names)
    assert all(get_sample_generator(name).spin_dim > 1 for name in names)


def test_reference_and_random_samples() -> None:
    """Check the unified sample-generator methods.

    :return: None.
    """
    generator = get_sample_generator("two_electron")
    mesh: mesher.DelaunayMesh = mesher.DelaunayMesh(
        initial_grid_frequency=4, device="cpu", dtype=torch.float64,
    )
    reference: spin_model.SolidSample = generator.get_reference_sample(mesh=mesh)
    random_sample: spin_model.SolidSample = generator.get_random_sample(
        np.random.default_rng(17), mesh=(5, 5),
    )
    assert reference.mesh is mesh
    assert random_sample is not None
    assert generator.spin_dim == 4


def test_contexts_and_composition() -> None:
    """Construct a reference context and composed sample.

    :return: None.
    """
    generator = get_sample_generator("two_electron")
    sample: spin_model.SolidSample = generator.get_reference_sample(mesh=(5, 5))
    contexts: ContextGenerator = ContextGenerator(sample, generator.spin_dim)
    pair = contexts.get_reference_pair(
        basis="zfs", settings=RelaxationSettings(),
    )
    assert pair.first_basis == "zfs"
    assert pair.second_basis == "zfs"
    cases = list(iter_cases(names=["two_electron"], mode="reference", mesh=(5, 5)))
    assert len(cases) == 1
    assert cases[0].sample is not None


def test_composite_generator() -> None:
    """Check the coupled composite sample.

    :return: None.
    """
    generator = get_sample_generator("pair_half_half")
    assert isinstance(generator, CompositeSampleGenerator)
    case: SampleCase = generator.get_reference_sample(mesh=(5, 5))
    assert case.sample_mul is not None
    assert len(case.samples) == 4
    assert generator.spin_dim == case.spin_dims[2]
