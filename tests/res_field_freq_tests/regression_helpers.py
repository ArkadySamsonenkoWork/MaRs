from __future__ import annotations

import torch
from support import r as solver_module


class Sample:
    """Minimal sample stub for the derivative-bound interface."""

    def __init__(self) -> None:
        self.calls = 0

    def calculate_derivative_max(self) -> torch.Tensor:
        self.calls += 1
        return torch.tensor([0.5, 0.5, 0.5, 0.5], dtype=torch.float64)


def check_native_screening() -> bool:
    """Compare native screening with PyTorch when the CPU library is built.

    :return: True if native screening was tested; False if the optional
        extension is not available in this environment.
    """
    probe = torch.empty(1, dtype=torch.float32)
    if solver_module._native_mask_operator("candidate_mask", probe) is None:
        print("SKIP: native CPU screening extension is not built")
        return False
    for dtype in (torch.float32, torch.float64):
        for row_count, dimension in ((0, 4), (7, 1), (33, 2), (67, 9), (11, 32)):
            low = torch.randn(row_count, dimension, dtype=dtype).sort(dim=-1).values
            high = torch.randn(row_count, dimension, dtype=dtype).sort(dim=-1).values
            pairs = torch.triu_indices(dimension, dimension, 1)
            frequency = torch.tensor(1.0, dtype=dtype)
            for loop in (None, torch.arange(row_count) % 2 == 0,
                         torch.ones(row_count, dtype=torch.bool)):
                derivative_max = None if loop is None else torch.rand(row_count, dtype=dtype) * 2
                low_detuning = solver_module._transition_detuning(
                    low, pairs[0], pairs[1], frequency
                )
                high_detuning = solver_module._transition_detuning(
                    high, pairs[0], pairs[1], frequency
                )
                expected = solver_module._candidate_mask(
                    low_detuning, high_detuning, frequency, derivative_max, loop
                )
                for name, reference in (
                    ("candidate_mask", expected),
                    ("active_rows", expected.any(dim=-1)),
                ):
                    operator = solver_module._native_mask_operator(name, low)
                    if operator is None:
                        raise RuntimeError("Native CPU screening operator failed to load.")
                    actual = operator(
                        low, high, pairs, frequency, derivative_max, loop
                    )
                    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    return True


def check_mixed_branches() -> None:
    """Check mixed looping and non-looping rows for all supported chunks."""
    field_independent = torch.diag_embed(torch.tensor(
        [[0.0, 0.0], [-1.0, 1.0], [0.0, 0.0], [-1.0, 1.0]],
        dtype=torch.float64,
    ))
    zeeman = torch.diag_embed(torch.tensor(
        [[0.5, -0.5]] * 4, dtype=torch.float64
    ))
    field_low = torch.tensor([0.1, 0.1, -2.0, 0.1], dtype=torch.float64)
    field_high = torch.tensor([2.0, 4.0, 2.0, 1.5], dtype=torch.float64)
    expected = [[1.0], [1.0, 3.0], [-1.0, 1.0], [1.0]]

    for chunk_size in (None, 1, 2, 3):
        for output_full_eigenvector in (False, True):
            sample = Sample()
            solver = solver_module.ResField(
                2,
                torch.Size([4]),
                (),
                chunk_size=chunk_size,
                output_full_eigenvector=output_full_eigenvector,
                dtype=torch.float64,
            )
            result = solver(
                sample,
                torch.tensor(1.0, dtype=torch.float64),
                field_low,
                field_high,
                field_independent,
                zeeman,
            )
            fields = result[2]
            for row, expected_fields in enumerate(expected):
                valid = fields[row].isfinite()
                torch.testing.assert_close(
                    fields[row, valid],
                    torch.tensor(expected_fields, dtype=torch.float64),
                )
            if sample.calls != 1:
                raise AssertionError("calculate_derivative_max must be called once")


def check_polynomial_roots() -> None:
    """Check cubic, quadratic, linear and repeated roots."""
    cases = (
        ((1.0, -1.5, 0.66, -0.08), (0.2, 0.5, 0.8)),
        ((0.0, 1.0, -1.0, 0.1875), (0.25, 0.75)),
        ((0.0, 0.0, 1.0, -0.5), (0.5,)),
        ((0.0, 1.0, -1.0, 0.25), (0.5,)),
    )
    locator = solver_module.GeneralResonanceLocator(2)
    for coefficients, expected in cases:
        values = tuple(torch.tensor([value], dtype=torch.float64) for value in coefficients)
        indexes, roots = locator._find_resonance_roots(
            values[0], values[1], values[2], values[3], sum(values)
        )
        roots = roots.sort().values.unique_consecutive()
        if not torch.all(indexes == 0):
            raise AssertionError("Unexpected polynomial indexes")
        torch.testing.assert_close(
            roots, torch.tensor(expected, dtype=torch.float64), atol=1e-8, rtol=0
        )


def check_degenerate_derivatives() -> None:
    """Check one-sided derivatives for independent degenerate subspaces."""
    energies = torch.tensor([[0.0, 0.0, 2.0, 4.0, 4.0, 4.0]], dtype=torch.float64)
    vectors = torch.eye(6, dtype=torch.float64).unsqueeze(0)
    zeeman = torch.diag_embed(torch.tensor(
        [[0.0, 0.0, 1.0, -2.0, 0.0, 2.0]], dtype=torch.float64
    ))
    zeeman[0, 0, 1] = zeeman[0, 1, 0] = 3.0
    solver = solver_module.GeneralResonanceIntervalSolver(6, dtype=torch.float64)
    derivatives_left, derivatives_right, degenerate = solver._compute_derivative(
        vectors, energies, zeeman
    )
    torch.testing.assert_close(
        derivatives_right,
        torch.tensor([[-3.0, 3.0, 1.0, -2.0, 0.0, 2.0]], dtype=torch.float64),
    )
    torch.testing.assert_close(
        derivatives_left,
        torch.tensor([[3.0, -3.0, 1.0, 2.0, 0.0, -2.0]], dtype=torch.float64),
    )
    if not degenerate[0, 0]:
        raise AssertionError("Expected first two levels to be degenerate")
