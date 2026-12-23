from __future__ import annotations

from collections import Counter
import typing as tp

import numpy as np
import torch

import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.getcwd(), "..", "..")))    

from mars.spectra_manager import res_field_algorithm as r
from mars.spectra_manager import res_freq_algorithm as freq


class Sample:
    """Minimal sample stub exposing the analytical derivative bound."""

    def __init__(self, bound: torch.Tensor) -> None:
        self.bound = bound
        self.calls = 0

    def calculate_derivative_max(self) -> torch.Tensor:
        self.calls += 1
        return self.bound


class Checks:
    """Collect pass, failure, observation and skip results for a notebook."""

    def __init__(self) -> None:
        self.results: list[tuple[str, str, str]] = []

    def run(self, name: str, fn: tp.Callable[[], object]) -> None:
        try:
            fn()
        except AssertionError as error:
            status = "FAIL"
            detail = f"{type(error).__name__}: {error}"
        except Exception as error:  # noqa: BLE001 - report the test exception
            status = "ERROR"
            detail = f"{type(error).__name__}: {error}"
        else:
            status = "PASS"
            detail = ""
        self.results.append((name, status, detail))
        print(f"{status}: {name} {detail}")

    def observe(self, name: str, fn: tp.Callable[[], object]) -> None:
        try:
            detail = fn()
        except Exception as error:  # noqa: BLE001 - report the test exception
            self.results.append((name, "ERROR", str(error)))
            print(f"ERROR: {name}: {error}")
        else:
            self.results.append((name, "OBSERVATION", str(detail)))
            print(f"OBSERVATION: {name}: {detail}")

    def skip(self, name: str, why: str) -> None:
        self.results.append((name, "SKIP", why))
        print(f"SKIP: {name}: {why}")

    def finish(self) -> None:
        print(dict(Counter(status for _, status, _ in self.results)))
        assert not any(
            status in ("FAIL", "ERROR") for _, status, _ in self.results
        ), self.results


def roots(
    coefficients: tp.Union[tp.Sequence[float], np.ndarray],
    dtype: torch.dtype = torch.float64,
    general: bool = True,
) -> np.ndarray:
    """Calculate normalized roots of one test polynomial."""
    tensors = tuple(torch.tensor([value], dtype=dtype) for value in coefficients)
    locator_type = r.GeneralResonanceLocator if general else r.BaseResonanceLocator
    locator = locator_type(2)
    indexes, values = locator._find_resonance_roots(
        tensors[0], tensors[1], tensors[2], tensors[3], sum(tensors)
    )
    assert torch.all(indexes == 0)
    return values.detach().cpu().numpy()


def unique_roots(values: np.ndarray, tolerance: float = 1e-10) -> np.ndarray:
    """Sort roots and remove numerically coincident values."""
    ordered = np.sort(values)
    return ordered[np.r_[True, np.diff(ordered) > tolerance]] if len(ordered) else ordered
