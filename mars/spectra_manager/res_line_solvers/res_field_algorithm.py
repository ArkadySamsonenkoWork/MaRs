from __future__ import annotations

from collections import deque
from itertools import accumulate
import math
import warnings
from dataclasses import dataclass
from abc import ABC, abstractmethod
import typing as tp

import torch
from torch import nn

from ... import spin_model
from .extensions import screening_operator


_OptionalTensor = tp.Optional[torch.Tensor]
_Coefficients = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
_NativeScreen = tp.Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
                             _OptionalTensor, _OptionalTensor], torch.Tensor]
_Diagonalize = tp.Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]]
_Record = tuple[torch.Tensor, torch.Tensor, torch.Tensor, _OptionalTensor, _OptionalTensor, _OptionalTensor]
_ResonanceData = tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor],
                       torch.Tensor, torch.Tensor, _OptionalTensor]


@dataclass
class _SearchDiagnostics:
    """Record numerical conditions encountered during one interval search.

    :param degenerate: Whether degenerate or nearly degenerate levels were
        detected at a knot.
    :param depth_limit: Whether the subdivision depth was exhausted before
        the Hermite midpoint error satisfied the requested tolerance.
    """

    degenerate: bool = False
    depth_limit: bool = False


def _warn_search_diagnostics(diagnostics: _SearchDiagnostics) -> None:
    """Issue each numerical warning once for the complete search.

    :param diagnostics: Numerical conditions recorded during interval subdivision.
    :return: None.
    """
    if diagnostics.degenerate:
        warnings.warn(
            "Degenerate or nearly degenerate energy levels were detected at one or more "
            "magnetic field knots. Resonance-field results may require additional "
            "convergence checks.\n"
            "Increase the orientation mesh density, for spherical powder integration, "
            "consider increasing opt.integration_level. Tighten the resonance-field "
            "tolerance by decreasing opt.res_field_r_tol, and increase "
            "opt.res_field_split_max_iterations if necessary.\n"
            "For time-resolved EPR, check the validity of the rotating-wave approximation "
            "(RWA), since secularization may be invalid near degenerate levels. Consider "
            "the kinetic-rate approach (CoupledTimeSpectra) or the direct propagator "
            "approach (DensityTimeSpectra with populator='propagator' and "
            "hamiltonian_mode='direct'). For CW spectra, compare results with and without "
            "secularization (hamiltonian_mode='direct' versus 'secular'), if applicable.",
            UserWarning,
            stacklevel=3,
        )
    if diagnostics.depth_limit:
        warnings.warn(
            "The maximum resonance-field subdivision depth was reached before the "
            "Hermite midpoint error satisfied the requested tolerance. Resonance-field "
            "accuracy is not assured for these intervals. Consider increasing "
            "opt.res_field_split_max_iterations and checking convergence.",
            UserWarning,
            stacklevel=3,
        )


class ViewIndexator(nn.Module):
    def _is_increasing_sequence(self, tensor: torch.Tensor) -> bool:
        """Check whether the indexes form a consecutive increasing sequence.

        :param tensor: One-dimensional integer index tensor.
        :return: True if the sequence is consecutive and increasing.
        """
        if len(tensor) < 2:
            return True
        return bool(torch.all(tensor[1:] - tensor[:-1] == 1))

    def single_indexation(self, indexes: torch.Tensor, args: tp.Sequence[torch.Tensor]) -> tuple[torch.Tensor, ...]:
        """Select rows of each tensor. Consecutive indexes are represented by a slice.

        :param indexes: Row indexes.
        :param args: Sequence of tensors indexed along the first dimension.
        :return: Tuple of selected tensors, in the order of args.
        """
        if not indexes.numel():
            return tuple(arg[:0] for arg in args)

        if self._is_increasing_sequence(indexes):
            min_idx = indexes[0]
            max_idx = indexes[-1]
            return tuple(arg[min_idx:max_idx + 1] for arg in args)

        else:
            return tuple(arg.index_select(dim=0, index=indexes) for arg in args)

    def double_indexation(self, indexes_1: torch.Tensor, indexes_2: torch.Tensor,
                          args: tp.Sequence[torch.Tensor]) -> tp.Iterator[torch.Tensor]:
        """Select the first group of rows from the concatenated index selection.

        :param indexes_1: First group of row indexes.
        :param indexes_2: Second group of row indexes.
        :param args: Sequence of tensors indexed along the first dimension.
        :return: Iterator over the tensors selected by indexes_1.
        """
        idx = torch.cat((indexes_1, indexes_2), dim=0)
        n_1 = indexes_1.numel()
        reordered_array = self.single_indexation(idx, args)

        return (reordered[:n_1] for reordered in reordered_array)


def _degenerate_blocks(same: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Identify groups of adjacent degenerate energy levels.

    :param same: Boolean mask indicating whether adjacent energy
        levels belong to the same group, shape [N, K - 1].
    :return: Group indexes with shape [N, K] and a Boolean
        block mask with shape [N, K, K].
    """
    starts = torch.cat((torch.zeros_like(same[:, :1]), ~same), dim=-1)
    group = starts.cumsum(dim=-1)
    block = group.unsqueeze(-1) == group.unsqueeze(-2)
    return group, block


def _reverse_blocks(values: torch.Tensor, same: torch.Tensor) -> torch.Tensor:
    """Reverse the order of values within each degenerate group.

    :param values: Values ordered within each group, shape [N, K].
    :param same: Boolean mask of adjacent degenerate levels,
        shape [N, K - 1].
    :return: Values in reversed order within each group,
        shape [N, K].
    """
    dim = values.shape[-1]
    levels = torch.arange(dim, device=values.device)

    edge = torch.ones_like(same[:, :1])
    starts = torch.cat((edge, ~same), dim=-1)
    ends = torch.cat((~same, edge), dim=-1)
    first = torch.where(starts, levels, 0).cummax(dim=-1).values
    last = torch.where(ends, levels, dim)
    last = last.flip(-1).cummin(dim=-1).values.flip(-1)
    return values.gather(-1, first + last - levels)


class BaseEigenSolver(nn.Module, ABC):
    @abstractmethod
    def forward(self, Hamiltonian: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Calculate the eigenvalues and eigenvectors of a Hermitian Hamiltonian.

        :param Hamiltonian: Hermitian Hamiltonian, shape [..., K, K].
        :return: Calculated eigenvalues and eigenvectors.
        """
        pass

    @abstractmethod
    def compute_eigenvalues(self, F: torch.Tensor, G: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        """Calculate the eigenvalues of H(B) = F + B * G without eigenvectors.

        :param F: Field-independent part of the Hamiltonian, shape [N, K, K] (or broadcastable at the public interface).
        :param G: Field-dependent Hamiltonian coefficient, broadcastable with F.
        :param B: Magnetic field, broadcastable with the Hamiltonian.
        :return: Calculated eigenvalues in ascending order.
        """
        pass


class EighEigenSolver(BaseEigenSolver):
    """Default eigensystem solver based on torch.linalg.eigh.
    """
    def forward(self, Hamiltonian: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Calculate the eigenvalues and eigenvectors of a Hermitian Hamiltonian.

                :param Hamiltonian: Hermitian Hamiltonian, shape [..., K, K].
                :return: Eigenvalues in ascending order and corresponding
                    eigenvectors stored in columns.
                """
        return torch.linalg.eigh(Hamiltonian)

    def compute_eigenvalues(self, F: torch.Tensor, G: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        """Calculate the eigenvalues of H(B) = F + B * G without eigenvectors.

        :param F: Field-independent part of the Hamiltonian, shape [N, K, K] (or broadcastable at the public interface).
        :param G: Field-dependent Hamiltonian coefficient, broadcastable with F.
        :param B: Magnetic field, broadcastable with the Hamiltonian.
        :return: Calculated eigenvalues in ascending order.
        """
        return torch.linalg.eigvalsh(F + G * B)


def has_sign_change(res_low: torch.Tensor, res_high: torch.Tensor) -> torch.Tensor:
    """Check Eq. (13) of Stoll and Schweiger (2003) for all state pairs.

    An interval is retained if R_uv(B_low) * R_uv(B_high) <= 0
    for at least one pair. Direct sign comparisons avoid multiplication overflow.

    :param res_low: Resonance function at the lower field, shape [..., num_pairs].
    :param res_high: Resonance function at the upper field, shape [..., num_pairs].
    :return: Boolean mask with shape [...]; True indicates at least one sign change.
    """
    mask = (((res_low <= 0) & (res_high >= 0)) |
            ((res_low >= 0) & (res_high <= 0))).any(dim=-1)
    return mask


def has_rapid_variation(res_low: torch.Tensor, res_high: torch.Tensor, derivative_max: torch.Tensor,
                        B_low: torch.Tensor, B_high: torch.Tensor) -> torch.Tensor:
    """Check the resonance exclusion criterion of Eq. (15) of Stoll and Schweiger (2003).

    With lambda = max |dE_u/dB| and delta_B = B_high - B_low,
    a resonance cannot be excluded if |(R_low + R_high)/2| <= lambda * delta_B.

    :param res_low: Resonance function at the lower field, shape [..., num_pairs].
    :param res_high: Resonance function at the upper field, shape [..., num_pairs].
    :param derivative_max: Maximum absolute state energy derivative lambda, shape [...].
    :param B_low: Lower magnetic field, shape [..., 1, 1].
    :param B_high: Upper magnetic field, shape [..., 1, 1].
    :return: Boolean mask, shape [...].
    """
    threshold = (derivative_max * (B_high - B_low).squeeze(dim=(-2, -1))).unsqueeze(-1)
    mask = (((res_low + res_high) / 2).abs() <= threshold).any(dim=(-1))
    return mask


class _Knot(tp.NamedTuple):
    field: torch.Tensor
    energies: torch.Tensor
    vectors: torch.Tensor
    derivatives_left: torch.Tensor
    derivatives_right: torch.Tensor
    degenerate: torch.Tensor

    def select(self, rows: torch.Tensor) -> _Knot:
        """Select an ordered subset of rows of the knot. The full ordered selection reuses the knot.

        :param rows: Row indexes of the current intervals.
        :return: Knot with the selected rows.
        """
        if rows.numel() == self.field.numel():
            return self
        return _Knot(*(value.index_select(0, rows) for value in self))


_IntervalBatch = tuple[_Knot, _Knot, torch.Tensor, int]


def _transition_detuning(energies: torch.Tensor, lower: torch.Tensor, upper: torch.Tensor,
                         frequency: torch.Tensor) -> torch.Tensor:
    """Calculate R_uv(B) = E_v(B) - E_u(B) - frequency for the selected state pairs.

    :param energies: Sorted state energies, shape [N, K].
    :param lower: Lower state indexes, shape [num_pairs].
    :param upper: Upper state indexes, shape [num_pairs].
    :param frequency: Scalar resonance frequency, in the same units as the energies.
    :return: Calculated resonance functions, shape [N, num_pairs].
    """
    return energies.index_select(1, upper).sub_(energies.index_select(1, lower)).sub_(frequency)


def _candidate_mask(a: torch.Tensor, b: torch.Tensor, frequency: tp.Union[torch.Tensor, float],
                    bound: _OptionalTensor, loop: _OptionalTensor) -> torch.Tensor:
    """Check each state pair for a sign change and, when applicable, rapid variation.

    For looping rows, retain a pair if |a + b| <= bound + margin,
    where bound = 2 * lambda * (B_high - B_low). The margin accounts for rounding.
    A sign change is always retained.

    :param a: Resonance function at the lower endpoint, shape [N, num_pairs].
    :param b: Resonance function at the upper endpoint, shape [N, num_pairs].
    :param frequency: Scalar resonance frequency, in the same units as the energies.
    :param bound: Optional transition energy variation bound 2*lambda*delta_B, shape [N].
    :param loop: Optional Boolean flags indicating possible looping transitions, shape [N].
    :return: Boolean candidate mask with shape [N, num_pairs].
    """
    valid = ((a <= 0) & (b >= 0)).logical_or_((a >= 0) & (b <= 0))
    if loop is not None:
        limit = a.abs().add_(b.abs()).add_(frequency).mul_(8 * torch.finfo(a.dtype).eps)
        limit.add_(bound[:, None])
        valid.logical_or_(loop[:, None] & ((a + b).abs_() <= limit))
    return valid


def _native_mask_operator(name: str, energies: torch.Tensor) -> tp.Optional[_NativeScreen]:
    """Return the optional native screening operator for the tensor device and dtype.

    :param name: Name of the native screening operator.
    :param energies: Sorted state energies, shape [N, K].
    :return: Native screening callable, or None if unavailable.
    """
    if energies.real.dtype in (torch.float32, torch.float64):
        return screening_operator(name, energies.device)
    return None


class BaseResonanceIntervalSolver(nn.Module, ABC):
    """Bisect field intervals and reuse the eigensystem and energy derivatives at each knot."""

    def __init__(self, spin_dim: int, eigen_finder: tp.Optional[BaseEigenSolver] = None,
                 r_tol: float = 1e-05, max_iterations: int = 20,
                 device: torch.device = torch.device('cpu'), dtype: torch.dtype = torch.float32) -> None:
        """Initialize the common adaptive interval solver.

        :param spin_dim: Dimension K of the spin system.
        :param eigen_finder: Optional eigensystem solver; None selects EighEigenSolver.
        :param r_tol: Relative tolerance of the Hermite interpolation error.
        :param max_iterations: Maximum subdivision depth.
        :param device: Device of the solver buffers.
        :param dtype: Real floating-point dtype of the tolerance.
        """
        super().__init__()
        self.eigen_finder = EighEigenSolver() if eigen_finder is None else eigen_finder
        self.register_buffer("r_tol", torch.tensor(r_tol, dtype=dtype, device=device), persistent=False)
        self.register_buffer("_triu_indices", torch.triu_indices(spin_dim, spin_dim, 1, device=device),
                             persistent=False)
        self.max_iterations = int(max_iterations)

    @staticmethod
    def _degenerate_derivatives(
            vectors: torch.Tensor,
            product: torch.Tensor,
            rows: torch.Tensor,
            same: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Calculate one-sided derivatives within degenerate subspaces.

        The eigenvalues of V_d^H Gz V_d determine the first-order
        energy corrections within each degenerate subspace V_d.
        Their ascending and descending orders give the right and
        left derivatives, respectively.

        :param vectors: Eigenvectors in columns, shape [N, K, K].
        :param product: Product Gz @ vectors, shape [N, K, K].
        :param rows: Indexes of rows containing degenerate levels,
            shape [M].
        :param same: Adjacent degeneracy mask for the selected rows,
            shape [M, K - 1].
        :return: Left and right derivatives, each with shape [M, K].
        """
        group, block = _degenerate_blocks(same)

        projected = (vectors.index_select(0, rows).mH @ product.index_select(0, rows))
        projected = projected.masked_fill(~block, 0)
        radius = projected.abs().sum(dim=-1).amax(dim=-1, keepdim=True)
        shift = group * (2 * radius + 1)
        projected.diagonal(dim1=-2, dim2=-1).add_(shift)
        right = torch.linalg.eigvalsh(projected) - shift
        left = _reverse_blocks(right, same)

        return left, right

    def _compute_derivative(
            self,
            vectors: torch.Tensor,
            energies: torch.Tensor,
            zeeman: torch.Tensor,
            diagnostics: tp.Optional[_SearchDiagnostics] = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Calculate the left and right derivatives of the sorted energy levels.

        For a nondegenerate level, E_u'(B) = <u|Gz|u> (Hellmann-Feynman theorem).
        For a degenerate subspace V_d, first-order perturbation theory gives
        M_d = V_d^H Gz V_d and E_i(B + dB) = E_d + gamma_i*dB + O(dB**2),
        where gamma_i are the eigenvalues of M_d in ascending order.
        The right derivatives are gamma_i, the left derivatives are gamma_(m-1-i)
        within a subspace of dimension m, because dB < 0 reverses energy ordering.

        To diagonalize all groups at once, form the block diagonal matrix M and
        R = max_i sum_j |M_ij|. Its eigenvalues lie in [-R, R]. Add k*C to
        each diagonal element of group k, with C = 2*R + 1. The shifted spectra
        lie in [k*C-R, k*C+R] and do not overlap. Subtract the same shifts from
        the sorted eigenvalues to recover the derivatives in group order.
        The treatment of distinct energies within the degeneracy tolerance is approximate.

        :param vectors: Eigenvectors in columns, shape [N, K, K].
        :param energies: Sorted state energies, shape [N, K].
        :param zeeman: Field-dependent Hamiltonian coefficient, shape [N, K, K].
        :param diagnostics: Optional search diagnostics updated when degeneracy is detected.
        :return: Left derivatives, right derivatives and Boolean degeneracy flags, each shape [N, K].
        """
        product = zeeman @ vectors
        right = (vectors.conj() * product).sum(dim=-2).real.contiguous()
        scale = energies.abs().amax(dim=-1, keepdim=True).clamp_min(1)
        tolerance = 8 * torch.finfo(energies.dtype).eps * scale
        same = energies.diff(dim=-1) <= tolerance
        rows = same.any(dim=-1).nonzero(as_tuple=True)[0]
        degenerate = torch.zeros_like(energies, dtype=torch.bool)
        if not rows.numel():
            return right, right, degenerate
        if diagnostics is not None:
            diagnostics.degenerate = True
        degenerate[:, :-1] = same
        degenerate[:, 1:] |= same
        left = right.clone()
        left[rows], right[rows] = self._degenerate_derivatives(vectors, product, rows, same.index_select(0, rows))
        return left, right, degenerate

    def _knot(self, F: torch.Tensor, Gz: torch.Tensor, field: torch.Tensor,
              diagnostics: tp.Optional[_SearchDiagnostics] = None) -> _Knot:
        """Diagonalize H(B) = F + B*Gz and store the eigensystem and one-sided energy derivatives.

        :param F: Field-independent part of the Hamiltonian, shape [N, K, K] (or broadcastable at the public interface).
        :param Gz: Zeeman interaction coefficient along z, with the same shape as F and units of frequency per field.
        :param field: Magnetic field at the knot, shape [N].
        :param diagnostics: Optional search diagnostics shared by all knots.
        :return: Calculated knot containing field, energies, eigenvectors and derivatives.
        """
        energies, vectors = self.eigen_finder(torch.addcmul(F, Gz, field[:, None, None]))
        return _Knot(field, energies, vectors, *self._compute_derivative(vectors, energies, Gz, diagnostics))

    @staticmethod
    def _has_monotonically_rule(low: torch.Tensor, high: torch.Tensor, frequency: torch.Tensor) -> torch.Tensor:
        """Check whether the total energy splitting permits a resonance in the interval.

        Define Delta_1N(B) = E_N(B) - E_1(B). Since E_N is convex and E_1
        is concave for H(B) = F + B*Gz, Delta_1N is convex. For 0 <= t <= 1,
        B = (1-t)*B_low + t*B_high,
        Delta_1N(B) <= (1-t)*Delta_1N(B_low) + t*Delta_1N(B_high)
                     <= max(Delta_1N(B_low), Delta_1N(B_high)).

        If this maximum is smaller than the resonance frequency, no state pair
        can satisfy E_v(B) - E_u(B) = frequency. For time reversal invariant F
        and time reversal odd Gz, Delta_1N is even and nondecreasing for B >= 0.
        The test then reduces to the right endpoint criterion in Section 4.1 of
        Stoll and Schweiger (2003). A numerical margin is used at the boundary.

        :param low: Sorted energies at the lower magnetic field, shape [N, K].
        :param high: Sorted energies at the upper magnetic field, shape [N, K].
        :param frequency: Scalar resonance frequency, in the same units as the energies.
        :return: Boolean mask [N]; True means a resonance cannot be excluded by total splitting.
        """
        width_low = low[:, -1] - low[:, 0]
        width_high = high[:, -1] - high[:, 0]
        margin = 8 * torch.finfo(low.dtype).eps * torch.maximum(
            torch.maximum(low[:, 0].abs(), low[:, -1].abs()), torch.maximum(high[:, 0].abs(), high[:, -1].abs())).clamp_min(1)
        return torch.maximum(width_low, width_high) >= frequency - margin

    def _screen_rows(self, low: torch.Tensor, high: torch.Tensor, frequency: torch.Tensor,
                     bound: _OptionalTensor, loop: _OptionalTensor, native: tp.Optional[_NativeScreen]) -> torch.Tensor:
        """Check whether at least one state pair in each row satisfies the resonance criteria.

        :param low: Sorted energies at the lower magnetic field, shape [N, K].
        :param high: Sorted energies at the upper magnetic field, shape [N, K].
        :param frequency: Scalar resonance frequency, in the same units as the energies.
        :param bound: Optional transition energy variation bound 2*lambda*delta_B, shape [N].
        :param loop: Optional Boolean flags indicating possible looping transitions, shape [N].
        :param native: Optional native screening operator; None selects PyTorch.
        :return: Boolean mask with shape [N]; True indicates at least one candidate pair.
        """
        if native is not None:
            native_bound = None if bound is None else bound.to(low.dtype)
            return native(low, high, self._triu_indices, frequency.to(low.dtype), native_bound, loop)
        lower, upper = self._triu_indices
        a = _transition_detuning(low, lower, upper, frequency)
        b = _transition_detuning(high, lower, upper, frequency)
        return _candidate_mask(a, b, frequency, bound, loop).any(dim=-1)

    def _active_rows(self, low: torch.Tensor, high: torch.Tensor, span: torch.Tensor,
                     frequency: torch.Tensor, loop: _OptionalTensor, derivatives: _OptionalTensor,
                     native: tp.Optional[_NativeScreen]) -> torch.Tensor:
        """Apply the total splitting criterion before testing individual state pairs.

        :param low: Sorted energies at the lower magnetic field, shape [N, K].
        :param high: Sorted energies at the upper magnetic field, shape [N, K].
        :param span: Field interval width, shape [N].
        :param frequency: Scalar resonance frequency, in the same units as the energies.
        :param loop: Optional Boolean flags indicating possible looping transitions, shape [N].
        :param derivatives: Optional maximum absolute state energy derivative lambda, shape [N].
        :param native: Optional native screening operator; None selects PyTorch.
        :return: Boolean mask with shape [N]; True indicates at least one candidate pair.
        """
        possible = self._has_monotonically_rule(low, high, frequency)
        indices = possible.nonzero(as_tuple=True)[0]
        if not indices.numel():
            return possible
        if indices.numel() == low.shape[0]:
            return self.loop_dependant_mask(low, high, span, frequency, loop, derivatives, native)
        flags = None if loop is None else loop[indices]
        bounds = None if derivatives is None else derivatives[indices]
        possible[indices] = self.loop_dependant_mask(
            low[indices], high[indices], span[indices], frequency, flags, bounds, native)
        return possible

    @abstractmethod
    def loop_dependant_mask(self, low: torch.Tensor, high: torch.Tensor, span: torch.Tensor,
                            frequency: torch.Tensor, loop: _OptionalTensor, derivatives: _OptionalTensor,
                            native: tp.Optional[_NativeScreen]) -> torch.Tensor:
        """Check the resonance criterion appropriate to the interval solver.

        :param low: Sorted energies at the lower magnetic field, shape [N, K].
        :param high: Sorted energies at the upper magnetic field, shape [N, K].
        :param span: Field interval width, shape [N].
        :param frequency: Scalar resonance frequency, in the same units as the energies.
        :param loop: Optional Boolean flags indicating possible looping transitions, shape [N].
        :param derivatives: Optional maximum absolute state energy derivative lambda, shape [N].
        :param native: Optional native screening operator; None selects PyTorch.
        :return: Boolean mask with shape [N]; True indicates at least one candidate pair.
        """
        pass

    def _initial_knots(self, F: torch.Tensor, Gz: torch.Tensor,
                       B_low: torch.Tensor, B_high: torch.Tensor,
                       diagnostics: tp.Optional[_SearchDiagnostics] = None
                       ) -> tuple[_Knot, _Knot]:
        """Calculate the eigensystems and one-sided energy derivatives at both endpoints.

        H(B) = F + B*Gz. Both endpoint Hamiltonian batches are diagonalized
        in one eigensolver call with input shape [2, N, K, K].

        :param F: Field-independent Hamiltonian, shape [N, K, K].
        :param Gz: Zeeman coefficient, shape [N, K, K], in energy per field.
        :param B_low: Lower magnetic fields, shape [N].
        :param B_high: Upper magnetic fields, shape [N].
        :param diagnostics: Optional search diagnostics.
        :return: Lower and upper endpoint knots.
        """
        fields = torch.stack((B_low, B_high))
        energies, vectors = self.eigen_finder(
            torch.addcmul(F.unsqueeze(0), Gz.unsqueeze(0), fields[..., None, None]))
        low = _Knot(B_low, energies[0], vectors[0],
                    *self._compute_derivative(vectors[0], energies[0], Gz, diagnostics))
        high = _Knot(B_high, energies[1], vectors[1],
                     *self._compute_derivative(vectors[1], energies[1], Gz, diagnostics))
        return low, high

    def _evaluate_midpoint(self, low: _Knot, high: _Knot, rows: torch.Tensor,
                           F: torch.Tensor, Gz: torch.Tensor, tolerance: torch.Tensor,
                           depth: int, diagnostics: tp.Optional[_SearchDiagnostics]
                           ) -> tuple[_Knot, torch.Tensor]:
        """Calculate the midpoint knot and test the Hermite interpolation error.

        For delta_B = B_high - B_low, calculate
        B_mid = B_low + delta_B/2 and the energy estimate
        E_est = (E_low + E_high)/2 + delta_B*(E_low'_right - E_high'_left)/8.
        The midpoint error is epsilon = 2*max_u |E_est,u - E_mid,u|
        (Eqs. 9-12 of Stoll and Schweiger, 2003).
        An interval satisfies the error criterion when epsilon <= tolerance.
        Intervals without a separately representable midpoint are also terminal.
        The depth-limit diagnostic records failure of the error criterion
        before testing midpoint representability.

        :param low: Lower endpoint knot of the current interval batch.
        :param high: Upper endpoint knot of the current interval batch.
        :param rows: Hamiltonian row indexes of the current intervals, shape [M].
        :param F: Field-independent Hamiltonian, shape [N, K, K].
        :param Gz: Zeeman coefficient, shape [N, K, K].
        :param tolerance: Scalar energy error tolerance r_tol*frequency.
        :param depth: Current subdivision depth.
        :param diagnostics: Optional search diagnostics.
        :return: Midpoint knot and Boolean convergence mask, shape [M].
        """
        width = high.field - low.field
        midpoint = low.field + width / 2
        middle = self._knot(F.index_select(0, rows), Gz.index_select(0, rows), midpoint, diagnostics)
        estimate = torch.addcmul((low.energies + high.energies) / 2, width[:, None] / 8,
                                 low.derivatives_right - high.derivatives_left)
        converged = (2 * (estimate - middle.energies).abs()).amax(dim=-1) <= tolerance
        if (depth >= self.max_iterations and diagnostics is not None
                and not diagnostics.depth_limit):
            diagnostics.depth_limit = bool((~converged).any())
        converged |= (midpoint <= low.field) | (midpoint >= high.field)
        return middle, converged

    def _split_pending_intervals(self, low: _Knot, middle: _Knot, high: _Knot,
                                 rows: torch.Tensor, pending: _OptionalTensor,
                                 frequency: torch.Tensor, loop: _OptionalTensor,
                                 derivatives: _OptionalTensor, native: tp.Optional[_NativeScreen],
                                 depth: int) -> list[_IntervalBatch]:
        """Screen the two halves of each pending interval for possible resonances.

        Divide [B_low, B_high] into [B_low, B_mid] and [B_mid, B_high].
        Apply the resonance exclusion criteria of the selected interval solver
        independently to each half. Retain both halves if both can contain a
        resonance. Endpoint eigensystems and derivatives are reused unchanged.

        :param low: Lower endpoint knot of the current interval batch.
        :param middle: Midpoint knot of the current interval batch.
        :param high: Upper endpoint knot of the current interval batch.
        :param rows: Hamiltonian row indexes of the current intervals, shape [M].
        :param pending: Ordered indexes of unconverged intervals, or None if all are pending.
        :param frequency: Scalar resonance frequency in energy units.
        :param loop: Optional looping flags indexed by Hamiltonian row, shape [N].
        :param derivatives: Optional maximum absolute energy derivatives, shape [N].
        :param native: Optional native screening operator.
        :param depth: Current subdivision depth.
        :return: Nonempty child batches (lower knot, upper knot, row indexes, depth + 1).
        """
        pending_rows = rows if pending is None else rows.index_select(0, pending)
        flags = None if loop is None else loop.index_select(0, pending_rows)
        bounds = None if derivatives is None else derivatives.index_select(0, pending_rows)
        knots = (low, middle, high)
        energies = [k.energies if pending is None else k.energies.index_select(0, pending) for k in knots]
        children: list[_IntervalBatch] = []
        for before, after, start, end in zip(knots, knots[1:], energies, energies[1:]):
            span = after.field - before.field
            if pending is not None:
                span = span.index_select(0, pending)
            active = self._active_rows(start, end, span, frequency, flags, bounds, native).nonzero(as_tuple=True)[0]
            if active.numel():
                selected = active if pending is None else pending.index_select(0, active)
                children.append((before.select(selected), after.select(selected), rows[selected], depth + 1))
        return children

    @staticmethod
    def _merge_child_batches(children: list[_IntervalBatch], max_rows: int) -> list[_IntervalBatch]:
        """Combine two child batches when their total size does not exceed the initial batch size.

        Concatenate the right and left child batches in that order, as in the
        original subdivision procedure. Repeated
        Hamiltonian row indexes are retained because both halves can contain
        resonances for the same orientation. No eigensystems are recalculated.

        :param children: Nonempty child batches produced at the same subdivision depth.
        :param max_rows: Number of Hamiltonians in the initial batch.
        :return: Merged child batch or the original child batches.
        """
        if len(children) != 2 or sum(child[2].numel() for child in children) > max_rows:
            return children
        left, right = children
        before = _Knot(*(torch.cat(pair) for pair in zip(right[0], left[0])))
        after = _Knot(*(torch.cat(pair) for pair in zip(right[1], left[1])))
        return [(before, after, torch.cat((right[2], left[2])), left[3])]

    def iter_intervals(self, F: torch.Tensor, Gz: torch.Tensor, B_low: torch.Tensor,
                       B_high: torch.Tensor, frequency: torch.Tensor, loop: _OptionalTensor = None,
                       derivatives: _OptionalTensor = None,
                       diagnostics: tp.Optional[_SearchDiagnostics] = None
                       ) -> tp.Iterator[tuple[_Knot, _Knot, torch.Tensor, torch.Tensor]]:
        """Find terminal intervals by adaptive bisection and reuse the endpoint knots.

        For each interval, calculate the midpoint energy estimate
        E_est = (E_low + E_high)/2 + delta_B*(E_low'_right - E_high'_left)/8.
        The error is epsilon = 2*max_u |E_est,u - E_mid,u| (Eqs. 9-12).
        An interval is accepted when epsilon <= r_tol*frequency, the midpoint
        cannot be represented separately, or the maximum subdivision depth is reached.
        Acceptance at the depth limit does not certify the requested accuracy.

        :param F: Field-independent part of the Hamiltonian, shape [N, K, K] (or broadcastable at the public interface).
        :param Gz: Zeeman interaction coefficient along z, with the same shape as F and units consistent with the energies per field.
        :param B_low: Lower magnetic field of each interval, shape [N] (broadcastable at the public interface).
        :param B_high: Upper magnetic field of each interval, shape [N] (broadcastable at the public interface).
        :param frequency: Scalar resonance frequency, in the same units as the energies.
        :param loop: Optional Boolean flags indicating possible looping transitions, shape [N].
        :param derivatives: Optional maximum absolute state energy derivative lambda, shape [N].
        :param diagnostics: Optional search diagnostics updated at each knot and at the depth limit.
            Warnings are issued by the calling solver after the search.
        :return: Iterator yielding two knots, original local row indexes and terminal row indexes.
        """
        low, high = self._initial_knots(F, Gz, B_low, B_high, diagnostics)
        native = _native_mask_operator("active_rows", low.energies)
        active = self._active_rows(low.energies, high.energies, B_high - B_low, frequency,
                                   loop, derivatives, native)
        rows = (active & (B_high > B_low)).nonzero(as_tuple=True)[0]
        if not rows.numel():
            return
        stack: list[_IntervalBatch] = [(low.select(rows), high.select(rows), rows, 0)]
        del low, high
        tolerance = self.r_tol * frequency
        while stack:
            low, high, rows, depth = stack.pop()
            middle, converged = self._evaluate_midpoint(low, high, rows, F, Gz, tolerance, depth, diagnostics)
            if depth >= self.max_iterations:
                finished = torch.arange(rows.numel(), device=rows.device)
            else:
                finished = converged.nonzero(as_tuple=True)[0]
            if finished.numel():
                yield low, middle, rows, finished
                yield middle, high, rows, finished
            if finished.numel() == rows.numel():
                continue
            pending = (~converged).nonzero(as_tuple=True)[0] if finished.numel() else None
            children = self._split_pending_intervals(low, middle, high, rows, pending,
                                                     frequency, loop, derivatives, native, depth)
            stack.extend(self._merge_child_batches(children, F.shape[0]))

    def forward(self, F: torch.Tensor, Gz: torch.Tensor, B_low: torch.Tensor, B_high: torch.Tensor,
                resonance_frequency: torch.Tensor, baseline_sign: _OptionalTensor = None,
                derivative_max: _OptionalTensor = None) -> list[tuple[_Knot, _Knot, torch.Tensor]]:
        """Calculate terminal intervals containing at least one possible resonance.

        :param F: Field-independent part of the Hamiltonian, shape [N, K, K] (or broadcastable at the public interface).
        :param Gz: Zeeman interaction coefficient along z, with the same shape as F and units of frequency per field.
        :param B_low: Lower magnetic field of each interval, shape [N] (broadcastable at the public interface).
        :param B_high: Upper magnetic field of each interval, shape [N] (broadcastable at the public interface).
        :param resonance_frequency: Positive scalar resonance frequency.
        :param baseline_sign: Optional Boolean flags indicating possible looping transitions, shape [N].
        :param derivative_max: Optional maximum absolute state energy derivative lambda, shape [N].
        :return: List of (lower knot, upper knot, local row indexes).
        """
        result = []
        diagnostics = _SearchDiagnostics()
        native = _native_mask_operator("active_rows", F)
        for low, high, rows, finished in self.iter_intervals(
                F, Gz, B_low, B_high, resonance_frequency, baseline_sign, derivative_max, diagnostics):
            before, after = low.select(finished), high.select(finished)
            rows = rows.index_select(0, finished)
            loop = None if baseline_sign is None else baseline_sign[rows]
            bound = None if derivative_max is None else derivative_max[rows]
            active = self._active_rows(before.energies, after.energies, after.field - before.field,
                                       resonance_frequency, loop, bound, native).nonzero(as_tuple=True)[0]
            if active.numel():
                result.append((before.select(active), after.select(active), rows[active]))
        _warn_search_diagnostics(diagnostics)
        if B_low.numel() and not result:
            warnings.warn("No intervals containing possible resonances were found.",
                          UserWarning, stacklevel=2)
        return result


class GeneralResonanceIntervalSolver(BaseResonanceIntervalSolver):
    """Screen possible looping transitions with the derivative bound."""

    def loop_dependant_mask(self, low: torch.Tensor, high: torch.Tensor, span: torch.Tensor,
                            frequency: torch.Tensor, loop: _OptionalTensor, derivatives: _OptionalTensor,
                            native: tp.Optional[_NativeScreen]) -> torch.Tensor:
        """Check sign changes and the derivative bound for possible looping transitions.

        :param low: Sorted energies at the lower magnetic field, shape [N, K].
        :param high: Sorted energies at the upper magnetic field, shape [N, K].
        :param span: Field interval width, shape [N].
        :param frequency: Scalar resonance frequency, in the same units as the energies.
        :param loop: Optional Boolean flags indicating possible looping transitions, shape [N].
        :param derivatives: Optional maximum absolute state energy derivative lambda, shape [N].
        :param native: Optional native screening operator; None selects PyTorch.
        :return: Boolean mask with shape [N]; True indicates at least one candidate pair.
        """
        if loop is None or derivatives is None:
            raise ValueError("General solver requires looping flags and derivative bounds.")
        return self._screen_rows(low, high, frequency, 2 * derivatives * span, loop, native)


class ZeroFreeResonanceIntervalSolver(BaseResonanceIntervalSolver):
    """Screen non-looping transitions only by endpoint sign changes."""

    def loop_dependant_mask(self, low: torch.Tensor, high: torch.Tensor, span: torch.Tensor,
                            frequency: torch.Tensor, loop: _OptionalTensor, derivatives: _OptionalTensor,
                            native: tp.Optional[_NativeScreen]) -> torch.Tensor:
        """Check only endpoint sign changes for non-looping transitions.

        :param low: Sorted energies at the lower magnetic field, shape [N, K].
        :param high: Sorted energies at the upper magnetic field, shape [N, K].
        :param span: Field interval width, shape [N].
        :param frequency: Scalar resonance frequency, in the same units as the energies.
        :param loop: Optional Boolean flags indicating possible looping transitions, shape [N].
        :param derivatives: Optional maximum absolute state energy derivative lambda, shape [N].
        :param native: Optional native screening operator; None selects PyTorch.
        :return: Boolean mask with shape [N]; True indicates at least one candidate pair.
        """
        return self._screen_rows(low, high, frequency, None, None, native)


class BaseResonanceLocator(nn.Module):
    """Find one bracketed Hermite root for a non-looping transition."""

    def __init__(self, spin_dim: int, output_full_eigenvector: bool = False,
                 device: torch.device = torch.device('cpu')) -> None:
        """Initialize the locator and precompute the upper triangular state pairs.

        :param spin_dim: Dimension K of the spin system.
        :param output_full_eigenvector: If True, return the full eigenvector matrix at each resonance field.
        :param device: Device of the solver buffers.
        """
        super().__init__()
        self.output_full_eigenvector = output_full_eigenvector
        self.register_buffer("_pairs", torch.triu_indices(spin_dim, spin_dim, 1, device=device),
                             persistent=False)

    @staticmethod
    def _coefficients(low: torch.Tensor, high: torch.Tensor, derivative_low: torch.Tensor,
                      derivative_high: torch.Tensor) -> _Coefficients:
        """Calculate the Hermite coefficients of P(t) = a*t**3 + b*t**2 + c*t + d.

        Here t = (B - B_low)/delta_B. Endpoint derivatives must be multiplied by
        delta_B before calling this method. The input values may be state energies
        or resonance functions.

        :param low: Function values at t = 0.
        :param high: Function values at t = 1.
        :param derivative_low: Derivative at the lower endpoint multiplied by the field interval width.
        :param derivative_high: Derivative at the upper endpoint multiplied by the field interval width.
        :return: Coefficients (a, b, c, d), broadcastable with t.
        """
        delta = high - low
        return derivative_low + derivative_high - 2 * delta, 3 * delta - 2 * derivative_low - derivative_high, derivative_low, low

    @staticmethod
    def _evaluate(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, d: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Evaluate a cubic polynomial by Horner's method.

        :param a: Cubic coefficient.
        :param b: Quadratic coefficient.
        :param c: Linear coefficient.
        :param d: Constant coefficient.
        :param t: Normalized field coordinate, shape [N] or broadcastable with the coefficients.
        :return: Calculated polynomial values.
        """
        return ((a * t + b) * t + c) * t + d

    def _find_one_root_newton(self, coefficients: _Coefficients, low: torch.Tensor, high: torch.Tensor,
                              at_low: torch.Tensor, at_high: torch.Tensor, tolerance: torch.Tensor) -> torch.Tensor:
        """Find one root of P(t) in each bracket by safeguarded Newton-Raphson.

        The initial point is obtained by linear interpolation of the endpoint values.
        At each iteration, t_new = t - P(t)/P'(t). If t_new is outside the updated
        bracket or is not finite, use its midpoint. Stop at an accepted endpoint,
        a residual within tolerance, a bracket that cannot be refined, or 32 iterations.

        :param coefficients: Tuple (a, b, c, d) of cubic polynomial coefficients, each shape [N].
        :param low: Lower normalized bracket boundaries, shape [N].
        :param high: Upper normalized bracket boundaries, shape [N].
        :param at_low: Polynomial values at the lower bracket boundaries.
        :param at_high: Polynomial values at the upper bracket boundaries.
        :param tolerance: Residual tolerance per polynomial.
        :return: Calculated normalized root coordinates.
        """
        a, b, c, d = coefficients
        root = low + (high - low) * (at_low / (at_low - at_high)).nan_to_num(0.5).clamp(0, 1)
        left_root = at_low.abs() <= tolerance
        right_root = at_high.abs() <= tolerance
        root = torch.where(left_root, low, root)
        root = torch.where(right_root, high, root)
        endpoint_root = left_root | right_root
        for _ in range(32):
            value = self._evaluate(a, b, c, d, root)
            midpoint = low + (high - low) / 2
            converged = (endpoint_root | (value.abs() <= tolerance)
                         | (midpoint <= low) | (midpoint >= high))
            if bool(converged.all()):
                break
            same_side = (value < 0) == (at_low < 0)
            low = torch.where(same_side & ~converged, root, low)
            high = torch.where(~same_side & ~converged, root, high)
            polynomial_derivative = (3 * a * root + 2 * b) * root + c
            proposal = root - value / polynomial_derivative
            inner = (proposal > low) & (proposal < high)
            root = torch.where(converged, root, torch.where(inner, proposal, low + (high - low) / 2))
        return root

    def _find_resonance_roots(self, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, d: torch.Tensor,
                              exact_high: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Find one Hermite root per candidate transition in the interval 0 <= t <= 1.

        This branch is used when looping transitions cannot occur. Only endpoint
        sign changes or endpoint roots are required; stationary points are not computed.

        :param a: Cubic coefficient.
        :param b: Quadratic coefficient.
        :param c: Linear coefficient.
        :param d: Constant coefficient.
        :param exact_high: Resonance function at t = 1, evaluated from the upper endpoint energies.
        :return: Candidate polynomial indexes and corresponding normalized roots, both shape [num_roots].
        """
        tolerance = self._root_tolerance(a, b, c, d)
        left_zero = d.abs() <= tolerance
        right_zero = exact_high.abs() <= tolerance
        valid = ((left_zero ^ right_zero)
                 | (((d < 0) != (exact_high < 0)) & ~(left_zero & right_zero)))
        ids = valid.nonzero(as_tuple=True)[0]
        if ids.numel() != d.numel():
            a, b, c, d, exact_high, tolerance = (
                x.index_select(0, ids) for x in (a, b, c, d, exact_high, tolerance))
        roots = self._find_one_root_newton(
            (a, b, c, d), torch.zeros_like(d), torch.ones_like(d),
            d, exact_high, tolerance)
        return ids, roots

    @staticmethod
    def _root_tolerance(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        """Calculate a residual tolerance from the polynomial coefficient scale and dtype.

        :param a: Cubic coefficient.
        :param b: Quadratic coefficient.
        :param c: Linear coefficient.
        :param d: Constant coefficient.
        :return: Calculated residual tolerance per polynomial.
        """
        return 4 * torch.finfo(a.dtype).eps * (a.abs() + b.abs() + c.abs() + d.abs()).clamp_min(1)

    def get_resonance_mask(self, low: torch.Tensor, high: torch.Tensor, frequency: torch.Tensor,
                           baseline_sign: _OptionalTensor, derivative_max: _OptionalTensor,
                           span: torch.Tensor, native: tp.Optional[_NativeScreen]) -> torch.Tensor:
        """Select non-looping transitions by endpoint sign changes.

        :param low: Sorted energies at the lower magnetic field, shape [N, K].
        :param high: Sorted energies at the upper magnetic field, shape [N, K].
        :param frequency: Scalar resonance frequency, in the same units as the energies.
        :param baseline_sign: Optional Boolean flags indicating possible looping transitions, shape [N].
        :param derivative_max: Optional maximum absolute state energy derivative lambda, shape [N].
        :param span: Field interval width, shape [N].
        :param native: Optional native screening operator; None selects PyTorch.
        :return: Boolean candidate mask with shape [N, num_pairs].
        """
        return self._screen_transitions(low, high, frequency, None, None, native)

    def _screen_transitions(self, low: torch.Tensor, high: torch.Tensor, frequency: torch.Tensor,
                            bound: _OptionalTensor, loop: _OptionalTensor,
                            native: tp.Optional[_NativeScreen]) -> torch.Tensor:
        """Apply the common transition screening equations using PyTorch or the native operator.

        :param low: Sorted energies at the lower magnetic field, shape [N, K].
        :param high: Sorted energies at the upper magnetic field, shape [N, K].
        :param frequency: Scalar resonance frequency, in the same units as the energies.
        :param bound: Optional transition energy variation bound 2*lambda*delta_B, shape [N].
        :param loop: Optional Boolean flags indicating possible looping transitions, shape [N].
        :param native: Optional native screening operator; None selects PyTorch.
        :return: Boolean candidate mask with shape [N, num_pairs].
        """
        if native is not None:
            native_bound = None if bound is None else bound.to(low.dtype)
            return native(low, high, self._pairs, frequency.to(low.dtype), native_bound, loop)
        lower, upper = self._pairs
        a = _transition_detuning(low, lower, upper, frequency)
        b = _transition_detuning(high, lower, upper, frequency)
        return _candidate_mask(a, b, frequency, bound, loop)

    @staticmethod
    def _align_vectors(low: torch.Tensor, high: torch.Tensor, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Interpolate two normalized eigenvectors after aligning their relative phase.

        With z = <v_low|v_high>, rotate v_high by conj(z)/|z| when |z| exceeds the numerical tolerance.
        Normalize the linear interpolation (1-t)*v_low + t*v_high_aligned.

        :param low: Eigenvectors at the lower magnetic field, shape [N, K] or [N, K, K] with states in rows.
        :param high: Eigenvectors at the upper magnetic field, with the same shape as low.
        :param t: Normalized field coordinate, shape [N] for individual vectors or [N, 1] for full matrices.
        :return: Normalized interpolated vectors and absolute endpoint overlaps.
        """
        overlap = (low.conj() * high).sum(dim=-1, keepdim=True)
        magnitude = overlap.abs()
        tiny = 8 * torch.finfo(magnitude.dtype).eps
        phase = torch.where(magnitude > tiny, overlap / magnitude.clamp_min(tiny), 1.0)
        vectors = low * (1 - t[:, None]) + high * phase.conj() * t[:, None]
        return vectors / torch.linalg.vector_norm(vectors, dim=-1, keepdim=True).clamp_min(tiny), magnitude.squeeze(-1)

    def _find_candidate_transitions(
            self, low: _Knot, high: _Knot, rows: torch.Tensor,
            finished: torch.Tensor, span: torch.Tensor, baseline: _OptionalTensor,
            derivatives: _OptionalTensor, unit: torch.Tensor,
            native: tp.Optional[_NativeScreen]
    ) -> tp.Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor,
                           torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Select candidate transitions in the terminal intervals.

        For each state pair (u, v), calculate the resonance function
        R_uv(B) = E_v(B) - E_u(B) - unit.
        The non-looping locator retains pairs with an endpoint sign change,
        including zero endpoint values. The general locator also applies the
        rapid variation criterion |R_uv(B_low) + R_uv(B_high)| <= 2*lambda*delta_B
        to looping rows, with the numerical margin defined by the screening
        method. In the general branch, the total energy splitting criterion
        is also applied. Intervals with delta_B <= 0 are excluded.

        :param low: Lower endpoint knot of the current interval batch.
        :param high: Upper endpoint knot of the current interval batch.
        :param rows: Local Hamiltonian row indexes, shape [N].
        :param finished: Ordered indexes of terminal intervals, shape [M].
        :param span: Interval widths delta_B = B_high - B_low, shape [N].
        :param baseline: Optional looping flags indexed by local Hamiltonian row.
        :param derivatives: Optional normalized maximum absolute energy derivatives
            lambda indexed by local Hamiltonian row.
        :param unit: Scalar normalized resonance frequency (equal to 1).
        :param native: Optional native transition screening operator.
        :return: Tuple (row, pair, u, v, f0, f1), each shape [C], where row
            indexes the current interval batch, pair indexes self._pairs, u and v
            are state indexes, and f0 and f1 are endpoint resonance function
            values. None if no candidates exist.
        """
        lower, upper = self._pairs
        e_low, e_high = low.energies, high.energies
        all_finished = finished.numel() == rows.numel()
        if not all_finished:
            e_low, e_high = (e.index_select(0, finished) for e in (e_low, e_high))
        solved = rows if all_finished else rows.index_select(0, finished)
        flags = None if baseline is None else baseline.index_select(0, solved)
        bounds = None if derivatives is None else derivatives.index_select(0, solved)
        widths = span if all_finished else span.index_select(0, finished)
        valid = self.get_resonance_mask(e_low, e_high, unit, flags, bounds, widths, native)
        if baseline is None:
            valid &= (widths > 0)[:, None]
        else:
            possible = BaseResonanceIntervalSolver._has_monotonically_rule(e_low, e_high, unit)
            valid &= (possible & (widths > 0))[:, None]
        row, pair = valid.nonzero(as_tuple=True)
        if not row.numel():
            return None
        u, v = lower[pair], upper[pair]
        f0, f1 = (e[row, v] - e[row, u] - unit for e in (e_low, e_high))
        row = row if all_finished else finished.index_select(0, row)
        return row, pair, u, v, f0, f1

    def _find_interval_roots(
            self, low: _Knot, high: _Knot, span: torch.Tensor,
            row: torch.Tensor, pair: torch.Tensor, u: torch.Tensor, v: torch.Tensor,
            f0: torch.Tensor, f1: torch.Tensor
    ) -> tp.Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Locate the roots of the Hermite resonance polynomials.

        Define t = (B - B_low)/delta_B and approximate the resonance function
        by P(t) = a*t**3 + b*t**2 + c*t + d, with
        d0 = delta_B*(E_v'(B_low+) - E_u'(B_low+)),
        d1 = delta_B*(E_v'(B_high-) - E_u'(B_high-)),
        a = d0 + d1 - 2*(f1 - f0), b = 3*(f1 - f0) - 2*d0 - d1,
        c = d0, and d = f0.
        The locator-specific root solver finds roots in 0 <= t <= 1.
        The general locator can return several roots for a single candidate.

        :param low: Lower endpoint knot of the current interval batch.
        :param high: Upper endpoint knot of the current interval batch.
        :param span: Field interval widths, shape [N].
        :param row: Candidate interval indexes in the current batch, shape [C].
        :param pair: Candidate state pair indexes, shape [C].
        :param u: Lower state indexes, shape [C].
        :param v: Upper state indexes, shape [C].
        :param f0: Resonance function at the lower endpoints, shape [C].
        :param f1: Resonance function at the upper endpoints, shape [C].
        :return: Tuple (row, pair, t), each shape [R], indexed by root rather
            than candidate. Row and pair indexes can be repeated. None if no
            roots are found.
        """
        d0 = span[row] * (low.derivatives_right[row, v] - low.derivatives_right[row, u])
        d1 = span[row] * (high.derivatives_left[row, v] - high.derivatives_left[row, u])
        ids, t = self._find_resonance_roots(*self._coefficients(f0, f1, d0, d1), f1)
        if not ids.numel():
            return None
        return row[ids], pair[ids], t

    def _interpolate_energies(
            self, low: _Knot, high: _Knot, row: torch.Tensor,
            width: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        """Interpolate all energy levels at the estimated resonance fields.

        For each state s, let e0 = E_s(B_low), e1 = E_s(B_high),
        d0 = delta_B*E_s'(B_low+), and d1 = delta_B*E_s'(B_high-).
        The cubic Hermite interpolation is
        E_s(t) = (2*t**3 - 3*t**2 + 1)*e0 + (t**3 - 2*t**2 + t)*d0
               + (-2*t**3 + 3*t**2)*e1 + (t**3 - t**2)*d1.
        The polynomial is evaluated by Horner's method.

        :param low: Lower endpoint knot of the current interval batch.
        :param high: Upper endpoint knot of the current interval batch.
        :param row: Interval index of each resonance, shape [R].
        :param width: Field interval width of each resonance, shape [R].
        :param t: Normalized resonance field coordinates, shape [R].
        :return: Interpolated state energies, shape [R, K].
        """
        e0, e1 = low.energies[row], high.energies[row]
        d0 = low.derivatives_right[row] * width[:, None]
        d1 = high.derivatives_left[row] * width[:, None]
        return self._evaluate(*self._coefficients(e0, e1, d0, d1), t[:, None])

    def _interpolate_full_basis(
            self, low: _Knot, high: _Knot, row: torch.Tensor, t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Interpolate every column of the eigenvector matrix.

        For state s, z_s = <v_s(B_low)|v_s(B_high)> is the endpoint overlap.
        For nonzero overlap above the numerical tolerance, align the upper
        eigenvector by multiplying it by conj(z_s)/|z_s|. The interpolated
        vector is the normalized linear combination of the aligned endpoints,
        with weights 1-t and t. See _align_vectors for the zero-overlap case.
        A resonance is flagged if any |z_s| < 0.95 or any state degeneracy
        flag changes. Individual normalization does not enforce mutual
        orthogonality of the interpolated columns.

        :param low: Lower endpoint knot of the current interval batch.
        :param high: Upper endpoint knot of the current interval batch.
        :param row: Interval index of each resonance, shape [R].
        :param t: Normalized resonance field coordinates, shape [R].
        :return: Interpolated eigenvector matrices, shape [R, K, K], with
            eigenvectors in columns, and unstable resonance indexes, shape [U].
        """
        aligned, overlap = self._align_vectors(
            low.vectors[row].transpose(-1, -2),
            high.vectors[row].transpose(-1, -2), t[:, None])
        basis = aligned.transpose(-1, -2)
        changed = (low.degenerate[row] != high.degenerate[row]).any(dim=-1)
        unstable = ((overlap < 0.95).any(dim=-1) | changed).nonzero(as_tuple=True)[0]
        return basis, unstable

    def _interpolate_transition_vectors(
            self, low: _Knot, high: _Knot, row: torch.Tensor,
            u: torch.Tensor, v: torch.Tensor, t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Interpolate only the lower and upper transition eigenvectors.

        Apply the phase alignment and normalized linear interpolation of
        _align_vectors separately to states u and v. Let z_u and z_v denote
        their respective endpoint overlaps. Flag a resonance if
        min(|z_u|, |z_v|) < 0.95 or either state's degeneracy flag changes.

        :param low: Lower endpoint knot of the current interval batch.
        :param high: Upper endpoint knot of the current interval batch.
        :param row: Interval index of each resonance, shape [R].
        :param u: Lower state indexes, shape [R].
        :param v: Upper state indexes, shape [R].
        :param t: Normalized resonance field coordinates, shape [R].
        :return: Interpolated lower and upper eigenvectors, each shape [R, K],
            and unstable resonance indexes, shape [U].
        """
        left, overlap_u = self._align_vectors(low.vectors[row, :, u], high.vectors[row, :, u], t)
        right, overlap_v = self._align_vectors(low.vectors[row, :, v], high.vectors[row, :, v], t)
        changed = ((low.degenerate[row, u] != high.degenerate[row, u])
                   | (low.degenerate[row, v] != high.degenerate[row, v]))
        unstable = ((torch.minimum(overlap_u, overlap_v) < 0.95) | changed).nonzero(as_tuple=True)[0]
        return left, right, unstable

    @staticmethod
    def _replace_unstable_eigensystems(
            F: torch.Tensor, Gz: torch.Tensor, actual_rows: torch.Tensor,
            resonance: torch.Tensor, u: torch.Tensor, v: torch.Tensor,
            unstable: torch.Tensor, diagonalize: _Diagonalize,
            energies: torch.Tensor, left: _OptionalTensor, right: _OptionalTensor,
            basis: _OptionalTensor
    ) -> None:
        """Replace unreliable interpolated energies and eigenvectors in place.

        For each unstable resonance at B_res, solve
        H(B_res)*V = V*diag(E), where H(B_res) = F + B_res*Gz.
        Replace the interpolated energies and either the full eigenvector
        matrix or the two transition eigenvectors. The estimated resonance
        field is not refined: diagonalization alone does not solve
        E_v(B_res) - E_u(B_res) = unit exactly.

        :param F: Field-independent Hamiltonian, shape [N, K, K].
        :param Gz: Zeeman coefficient, shape [N, K, K].
        :param actual_rows: Local Hamiltonian row indexes, shape [R].
        :param resonance: Estimated resonance fields, shape [R].
        :param u: Lower state indexes, shape [R].
        :param v: Upper state indexes, shape [R].
        :param unstable: Indexes of resonances requiring diagonalization, shape [U].
        :param diagonalize: Callable returning eigenvalues and column eigenvectors.
        :param energies: Interpolated energies to update in place, shape [R, K].
        :param left: Lower transition eigenvectors, shape [R, K], or None.
        :param right: Upper transition eigenvectors, shape [R, K], or None.
        :param basis: Full eigenvector matrices, shape [R, K, K], or None.
        :return: None. Only rows indexed by unstable are modified.
        """
        rd = actual_rows[unstable]
        exact_e, exact_v = diagonalize(torch.addcmul(
            F[rd], Gz[rd], resonance[unstable, None, None]))
        energies[unstable] = exact_e
        if basis is not None:
            basis[unstable] = exact_v
        else:
            index = torch.arange(unstable.numel(), device=unstable.device)
            left[unstable] = exact_v[index, :, u[unstable]]
            right[unstable] = exact_v[index, :, v[unstable]]

    def _interpolate_states(
            self, low: _Knot, high: _Knot, row: torch.Tensor,
            u: torch.Tensor, v: torch.Tensor, t: torch.Tensor, width: torch.Tensor,
            F: torch.Tensor, Gz: torch.Tensor, actual_rows: torch.Tensor,
            resonance: torch.Tensor, diagonalize: _Diagonalize
    ) -> tuple[torch.Tensor, _OptionalTensor, _OptionalTensor, _OptionalTensor]:
        """Calculate the energies and requested eigenvectors for a batch of resonances.

        Use cubic Hermite interpolation for energies and phase-aligned linear
        interpolation for eigenvectors. Replace only unstable results by
        diagonalization. The output flag determines which eigenvectors are
        interpolated, not whether diagonalization is required.

        :param low: Lower endpoint knot of the current interval batch.
        :param high: Upper endpoint knot of the current interval batch.
        :param row: Interval index of each resonance, shape [R].
        :param u: Lower state indexes, shape [R].
        :param v: Upper state indexes, shape [R].
        :param t: Normalized resonance field coordinates, shape [R].
        :param width: Field interval widths, shape [R].
        :param F: Field-independent Hamiltonian, shape [N, K, K].
        :param Gz: Zeeman coefficient, shape [N, K, K].
        :param actual_rows: Local Hamiltonian row indexes, shape [R].
        :param resonance: Estimated resonance fields, shape [R].
        :param diagonalize: Callable returning eigenvalues and column eigenvectors.
        :return: Tuple (energies, left, right, basis). Energies have shape
            [R, K]. If full output is requested, basis has shape [R, K, K]
            and left and right are None; otherwise basis is None and the
            transition eigenvectors have shape [R, K].
        """
        energies = self._interpolate_energies(low, high, row, width, t)
        basis: _OptionalTensor = None
        left: _OptionalTensor = None
        right: _OptionalTensor = None
        if self.output_full_eigenvector:
            basis, unstable = self._interpolate_full_basis(low, high, row, t)
        else:
            left, right, unstable = self._interpolate_transition_vectors(low, high, row, u, v, t)
        if unstable.numel():
            self._replace_unstable_eigensystems(
                F, Gz, actual_rows, resonance, u, v, unstable,
                diagonalize, energies, left, right, basis)
        return energies, left, right, basis

    def iter_records(self, low: _Knot, high: _Knot, rows: torch.Tensor, finished: torch.Tensor,
                     F: torch.Tensor, Gz: torch.Tensor, diagonalize: _Diagonalize,
                     baseline: _OptionalTensor, derivatives: _OptionalTensor,
                     offset: tp.Union[int, torch.Tensor], unit: torch.Tensor,
                     native: tp.Optional[_NativeScreen]) -> tp.Iterator[_Record]:
        """Yield resonance records from terminal intervals.

        Screen candidate state pairs, locate the roots of their Hermite
        resonance polynomials, and calculate B_res = B_low + t*delta_B.
        Interpolate all located resonance energies and requested eigenvectors
        together, with selective diagonalization for unstable eigenvector interpolation.
        Several records may share a global transition key when looping occurs.

        :param low: Lower endpoint knot of the current interval batch.
        :param high: Upper endpoint knot of the current interval batch.
        :param rows: Local Hamiltonian row indexes, shape [N].
        :param finished: Ordered indexes of terminal intervals, shape [M].
        :param F: Field-independent Hamiltonian, shape [L, K, K].
        :param Gz: Zeeman coefficient, shape [L, K, K].
        :param diagonalize: Callable returning eigenvalues and column eigenvectors.
        :param baseline: Optional looping flags, shape [L].
        :param derivatives: Optional normalized maximum absolute energy
            derivatives lambda, shape [L].
        :param offset: Global row offset or tensor mapping local indexes to
            global indexes, shape [L] when a tensor.
        :param unit: Scalar normalized resonance frequency (equal to 1).
        :param native: Optional native transition screening operator.
        :return: Iterator yielding (global transition key, field, energies,
            lower eigenvector, upper eigenvector, full basis). When the full
            basis is stored, transition eigenvectors are extracted during assembly.
        """
        span = high.field - low.field
        candidates = self._find_candidate_transitions(
            low, high, rows, finished, span, baseline, derivatives, unit, native)
        if candidates is None:
            return
        roots = self._find_interval_roots(low, high, span, *candidates)
        if roots is None:
            return
        row, pair, t = roots
        lower, upper = self._pairs
        u, v = lower[pair], upper[pair]
        widths = span[row]
        resonance = low.field[row] + t * widths
        actual_rows = rows[row]
        global_rows = actual_rows + offset if isinstance(offset, int) else offset[actual_rows]
        key = global_rows * self._pairs.shape[-1] + pair

        energies, left, right, basis = self._interpolate_states(
            low, high, row, u, v, t, widths, F, Gz, actual_rows, resonance, diagonalize)
        yield key, resonance, energies, left, right, basis


class GeneralResonanceLocator(BaseResonanceLocator):
    """Locate resonance fields when looping transitions are possible."""

    def get_resonance_mask(self, low: torch.Tensor, high: torch.Tensor, frequency: torch.Tensor,
                           baseline_sign: _OptionalTensor, derivative_max: _OptionalTensor,
                           span: torch.Tensor, native: tp.Optional[_NativeScreen]) -> torch.Tensor:
        """Select possible resonances by sign changes and the rapid variation criterion.

        :param low: Sorted energies at the lower magnetic field, shape [N, K].
        :param high: Sorted energies at the upper magnetic field, shape [N, K].
        :param frequency: Scalar resonance frequency, in the same units as the energies.
        :param baseline_sign: Optional Boolean flags indicating possible looping transitions, shape [N].
        :param derivative_max: Optional maximum absolute state energy derivative lambda, shape [N].
        :param span: Field interval width, shape [N].
        :param native: Optional native screening operator; None selects PyTorch.
        :return: Boolean candidate mask with shape [N, num_pairs].
        """
        if baseline_sign is None or derivative_max is None:
            raise ValueError("General locator requires looping flags and derivative bounds.")
        return self._screen_transitions(low, high, frequency, 2 * derivative_max * span, baseline_sign, native)

    def _roots_in_segments(self, coefficients: _Coefficients, nodes: torch.Tensor,
                           exact_high: torch.Tensor, tolerance: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Locate roots in nonempty segments with a sign change or one endpoint root.

        A segment with both endpoint values within tolerance is not reported,
        since the isolated roots cannot be resolved by this criterion.

        :param coefficients: Tuple (a, b, c, d) of cubic polynomial coefficients, each shape [N].
        :param nodes: Ordered segment boundaries, shape [N, num_nodes].
        :param exact_high: Resonance function at t = 1, evaluated from the upper endpoint energies.
        :param tolerance: Residual tolerance per polynomial.
        :return: Polynomial indexes and normalized roots, both shape [num_roots].
        """
        a, b, c, d = coefficients
        values = self._evaluate(a[:, None], b[:, None], c[:, None], d[:, None], nodes)
        values[:, 0] = d
        values = torch.where(nodes == 1, exact_high[:, None], values)
        low, high = nodes[:, :-1], nodes[:, 1:]
        at_low, at_high = values[:, :-1], values[:, 1:]
        left_zero, right_zero = at_low.abs() <= tolerance[:, None], at_high.abs() <= tolerance[:, None]
        sign_change = (at_low < 0) != (at_high < 0)
        valid = (high > low) & ((left_zero ^ right_zero) | (sign_change & ~(left_zero & right_zero)))
        ids, segment = valid.nonzero(as_tuple=True)
        coefficients = (a[ids], b[ids], c[ids], d[ids])
        roots = self._find_one_root_newton(coefficients, low[ids, segment], high[ids, segment],
                                         at_low[ids, segment], at_high[ids, segment], tolerance[ids])
        return ids, roots

    def _find_resonance_roots(self, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, d: torch.Tensor,
                              exact_high: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Find Hermite roots for transitions for which looping resonances are possible.

        For P(t) = a*t**3 + b*t**2 + c*t + d, calculate the stationary points
        from P'(t) = 3*a*t**2 + 2*b*t + c = 0. If a = 0, solve the linear
        derivative equation. A stable quadratic formula is used when a != 0.
        The real stationary points in (0, 1), together with 0 and 1, divide
        the interval into monotonic segments. Each segment with a sign change
        or one endpoint within tolerance is solved by safeguarded Newton-Raphson.
        A cubic can have up to three distinct roots. Repeated boundary roots are
        removed during result assembly. Segments with both endpoint residuals
        within tolerance are numerically unresolved and are not reported.
        The roots refer to the interpolated polynomial, not the exact Hamiltonian.

        :param a: Cubic coefficient.
        :param b: Quadratic coefficient.
        :param c: Linear coefficient.
        :param d: Constant coefficient.
        :param exact_high: Resonance function at t = 1, evaluated from the upper endpoint energies.
        :return: Candidate polynomial indexes and corresponding normalized roots, both shape [num_roots].
        """
        tolerance = self._root_tolerance(a, b, c, d)
        zero, one = torch.zeros_like(d), torch.ones_like(d)
        qa, qb = 3 * a, 2 * b
        disc = qb.square() - 4 * qa * c
        q = -0.5 * (qb + torch.copysign(disc.clamp_min(0).sqrt(), qb))
        first = torch.where(qa != 0, q / qa, -c / qb)
        second = torch.where((qa != 0) & (q != 0), c / q, 1.0)
        first = torch.where((disc >= 0) & (first > 0) & (first < 1), first, 1.0)
        second = torch.where((disc >= 0) & (second > 0) & (second < 1), second, 1.0)
        nodes = torch.stack((zero, torch.minimum(first, second), torch.maximum(first, second), one), dim=-1)
        return self._roots_in_segments((a, b, c, d), nodes, exact_high, tolerance)


class ResField(nn.Module):
    """Find field-swept resonances with separate looping and non-looping searches."""

    def __init__(self, spin_system_dim: int, mesh_size: torch.Size, batch_dims: tp.Sequence[int],
                 eigen_finder: tp.Optional[BaseEigenSolver] = None,
                 output_full_eigenvector: bool = False, r_tol: float = 1e-05,
                 splitting_max_iterations: int = 20, chunk_size: tp.Optional[tp.Union[int, str]] = None,
                 device: torch.device = torch.device('cpu'), dtype: torch.dtype = torch.float32) -> None:
        """Initialize the field-swept resonance solver with separate search branches.

        :param spin_system_dim: Dimension K of the spin system.
        :param mesh_size: Shape of the orientation mesh.
        :param batch_dims: Shape of the independent sample dimensions.
        :param eigen_finder: Optional eigensystem solver; None selects EighEigenSolver.
        :param output_full_eigenvector: If True, return the full eigenvector matrix at each resonance field.
        :param r_tol: Relative tolerance of the Hermite interpolation error.
        :param splitting_max_iterations: Maximum subdivision depth.
        :param chunk_size: Number of orientations per chunk, "auto", or None.
        :param device: Device of the solver buffers.
        :param dtype: Real floating-point dtype of the tolerance.
        """
        super().__init__()
        self.register_buffer("spin_system_dim", torch.tensor(spin_system_dim, device=device))
        self.mesh_size, self.batch_dims = tuple(mesh_size), tuple(batch_dims)
        self.output_full_eigenvector = output_full_eigenvector
        self.general_solver = GeneralResonanceIntervalSolver(
            spin_system_dim, eigen_finder, r_tol, splitting_max_iterations, device, dtype)
        self.general_locator = GeneralResonanceLocator(spin_system_dim, output_full_eigenvector, device)
        self.zerofree_solver = ZeroFreeResonanceIntervalSolver(
            spin_system_dim, self.general_solver.eigen_finder, r_tol,
            splitting_max_iterations, device, dtype)
        self.zerofree_locator = BaseResonanceLocator(spin_system_dim, output_full_eigenvector, device)
        if isinstance(chunk_size, str) and chunk_size.lower() == "auto":
            chunk_size = max(64, 65536 // spin_system_dim ** 2)
        if chunk_size is not None and (not isinstance(chunk_size, int) or chunk_size < 1):
            raise ValueError("chunk_size must be a positive integer, 'auto', or None.")
        self.chunk_size = chunk_size
        self.register_buffer("_pairs", torch.triu_indices(spin_system_dim, spin_system_dim, 1, device=device),
                             persistent=False)
        if eigen_finder is not None:
            self.general_solver.to(device=device)

    @property
    def interval_solver(self) -> GeneralResonanceIntervalSolver:
        """Return the general interval solver (compatibility alias).


        :return: The general interval solver.
        """
        return self.general_solver

    @property
    def locator(self) -> GeneralResonanceLocator:
        """Return the general resonance locator (compatibility alias).


        :return: The general resonance locator.
        """
        return self.general_locator

    @property
    def device(self) -> torch.device:
        """Return the device of the solver buffers.


        :return: The current torch.device.
        """
        return self._pairs.device

    @property
    def eigen_finder(self) -> BaseEigenSolver:
        """Return the shared eigensystem solver.


        :return: The shared eigensystem solver.
        """
        return self.general_solver.eigen_finder

    @staticmethod
    def _lowdin_orthogonalization(vectors: torch.Tensor) -> torch.Tensor:
        """Perform symmetric Löwdin orthogonalization of eigenvectors.
        :param vectors: Eigenvectors stored in columns, shape [..., K, K].
        :return: Orthonormalized eigenvectors with the same shape.
        """
        overlap = vectors.mH @ vectors
        eigenvalues, eigenvectors = torch.linalg.eigh(overlap)
        inverse_sqrt = (eigenvectors * eigenvalues.rsqrt_().unsqueeze(-2)) @ eigenvectors.mH
        return vectors @ inverse_sqrt

    def _prepare_assembly_indexes(
            self, batches: deque[_Record]
    ) -> tuple[torch.Tensor, torch.Tensor, set[int], int]:
        """Determine the output columns and destination indexes of resonance records.

        Each record has an integer index equal to
        row_index * pair_count + pair_index. Sort records by this index and
        magnetic field. For each row and state pair, remove adjacent roots
        B_i and B_j if

            |B_i - B_j| <= 8 * eps * max(|B_i|, |B_j|),

        where eps is the machine epsilon of the field dtype. Reserve for each
        state pair as many output columns as the maximum number of retained
        roots of that pair in any row.

        :param batches: Deque of nonempty resonance records. The first two
            tensors in each record contain integer indexes and resonance
            fields, both of shape [M], where M is the number of roots.
        :return: Tuple of state pair indexes [2, num_transitions], flattened
            destination indexes [num_records] (-1 for removed records),
            indexes of batches containing removed records, and num_transitions.
        """
        pairs = self._pairs
        if not batches:
            return pairs[:, :0], pairs[0, :0], set(), 0

        pair_count = pairs.shape[-1]
        ids = torch.cat([batch[0] for batch in batches])
        roots = torch.cat([batch[1] for batch in batches])

        perm = ids.argsort()
        ordered = ids[perm]
        if bool((ordered[:-1] == ordered[1:]).any()):
            perm = roots.argsort(stable=True)
            perm = perm[ids[perm].argsort(stable=True)]
        ordered_ids, ordered_roots = ids[perm], roots[perm]

        eps = 8 * torch.finfo(roots.dtype).eps
        same = ordered_ids[:-1] == ordered_ids[1:]
        near = ordered_roots.diff() <= eps * torch.maximum(
            ordered_roots[:-1].abs(), ordered_roots[1:].abs())
        keep = torch.cat((same.new_ones(1), ~(same & near)))
        perm, ordered_ids = perm[keep], ordered_ids[keep]

        pair = ordered_ids.remainder(pair_count)
        starts = torch.cat((keep.new_ones(1), ordered_ids[1:] != ordered_ids[:-1]))
        pos = torch.arange(perm.numel(), device=ids.device)
        slot = pos - torch.where(starts, pos, 0).cummax(dim=0).values
        counts = torch.zeros(pair_count, dtype=torch.long, device=ids.device)
        counts.scatter_reduce_(0, pair, slot + 1, reduce="amax")
        ncols = int(counts.sum())
        column = (counts.cumsum(0) - counts)[pair] + slot
        destinations = torch.full_like(ids, -1)
        destinations[perm] = (ordered_ids // pair_count) * ncols + column
        pairs = torch.repeat_interleave(pairs, counts, dim=1, output_size=ncols)

        masked_batches: set[int] = set()
        if perm.numel() != ids.numel():
            ends = list(accumulate(batch[0].numel() for batch in batches))
            dropped = (destinations < 0).nonzero(as_tuple=True)[0]
            affected = torch.bucketize(dropped, ids.new_tensor(ends), right=True)
            masked_batches = set(affected.unique().tolist())
        return pairs, destinations, masked_batches, ncols

    def _write_resonance_records(
            self, batches: deque[_Record], destinations: torch.Tensor,
            masked_batches: set[int], frequency: torch.Tensor,
            fields: torch.Tensor, energies: torch.Tensor,
            lower: torch.Tensor, upper: torch.Tensor, basis: _OptionalTensor) -> None:
        """Write retained interpolated resonance records into preallocated tensors.

        Filter only batches containing duplicate roots. The full basis, when
        requested, is already calculated by the locator. Extract its transition
        columns so that both returned representations use the same eigenvectors.
        No Hamiltonian is diagonalized during assembly.

        :param batches: Deque of resonance records, consumed by this method.
        :param destinations: Flattened output indexes (-1 for removed records).
        :param masked_batches: Indexes of batches containing removed roots.
        :param frequency: Positive scalar resonance frequency.
        :param fields: Output resonance fields.
        :param energies: Output energies.
        :param lower: Output lower state eigenvectors.
        :param upper: Output upper state eigenvectors.
        :param basis: Output full eigenvector matrices, or None.
        """
        cursor = 0
        complex_dtype = lower.dtype
        for batch in range(len(batches)):
            ids, roots, e, u, v, vectors = batches.popleft()
            dest = destinations[cursor:cursor + ids.numel()]
            cursor += ids.numel()
            if batch in masked_batches:
                valid = (dest >= 0).nonzero(as_tuple=True)[0]
                ids, roots, dest, e = (x.index_select(0, valid) for x in (ids, roots, dest, e))
                if vectors is None:
                    u, v = (x.index_select(0, valid) for x in (u, v))
                else:
                    vectors = vectors.index_select(0, valid)
            fields[dest] = roots
            energies[dest] = e * frequency
            if basis is not None:
                vectors = self._lowdin_orthogonalization(vectors.to(complex_dtype))
                vectors = vectors.to(complex_dtype)
                i, j = self._pairs[:, ids.remainder(self._pairs.shape[-1])]
                ix = torch.arange(ids.numel(), device=ids.device)
                basis[dest] = vectors
                lower[dest], upper[dest] = vectors[ix, :, i], vectors[ix, :, j]
            else:
                lower[dest], upper[dest] = u.to(complex_dtype), v.to(complex_dtype)

    def _assemble(self, batches: deque[_Record], frequency: torch.Tensor, F: torch.Tensor,
                  Gz: torch.Tensor) -> _ResonanceData:
        """Combine resonance records into tensors indexed by orientation and state pair.

        Determine output indexes, allocate the output tensors once, and write
        the retained records. Missing fields and energies are NaN; missing
        eigenvectors are zero. Restore the batch and orientation dimensions
        using views. The deque is consumed during assembly.

        :param batches: Deque of resonance records.
        :param frequency: Positive scalar resonance frequency, in the input energy units.
        :param F: Field-independent Hamiltonian, shape [N, K, K].
        :param Gz: Zeeman coefficient, shape [N, K, K], in frequency per field.
        :return: Resonance data as described in ResField.forward().
        """
        dims = (*self.batch_dims, *self.mesh_size)
        nrows, dim = math.prod(dims), F.shape[-1]
        pairs, destinations, masked_batches, ncols = self._prepare_assembly_indexes(batches)
        complex_dtype = torch.complex64 if F.real.dtype == torch.float32 else torch.complex128
        fields = F.real.new_full((nrows * ncols,), torch.nan)
        energies = F.real.new_full((nrows * ncols, dim), torch.nan)
        lower = F.new_zeros((nrows * ncols, dim), dtype=complex_dtype)
        upper = torch.zeros_like(lower)
        basis = F.new_zeros((nrows * ncols, dim, dim), dtype=complex_dtype) if self.output_full_eigenvector else None
        self._write_resonance_records(batches, destinations, masked_batches, frequency,
                                      fields, energies, lower, upper, basis)
        shape = (*dims, ncols)
        return ((lower.view(*shape, dim), upper.view(*shape, dim)), (pairs[0], pairs[1]),
                fields.view(shape), energies.view(*shape, dim),
                None if basis is None else basis.view(*shape, dim, dim))

    def _collect_resonance_records(
            self, sample: spin_model.BaseSample, resonance_frequency: torch.Tensor,
            B_low: torch.Tensor, B_high: torch.Tensor, F: torch.Tensor, Gz: torch.Tensor,
            diagnostics: tp.Optional[_SearchDiagnostics] = None) -> deque[_Record]:
        """Search the flattened magnetic field intervals in chunks.

        Normalize the Hamiltonian of each chunk by the resonance frequency.
        Classify each row using the total zero-field splitting. Assign rows
        containing both positive and negative magnetic fields to the general
        solver. Process the non-looping rows and the general rows separately.
        Calculate the normalized maximum state energy derivative only once,
        when the first chunk requiring the general solver is encountered.
        The native screening operator is selected once for the complete search.

        :param sample: Sample providing calculate_derivative_max().
        :param resonance_frequency: Positive scalar resonance frequency.
        :param B_low: Lower magnetic field of each interval, shape [N].
        :param B_high: Upper magnetic field of each interval, shape [N].
        :param F: Field-independent Hamiltonian, shape [N, K, K], in input frequency units.
        :param Gz: Zeeman coefficient, shape [N, K, K], in frequency per field.
        :param diagnostics: Optional search diagnostics shared by all chunks and search branches.
        :return: Deque of resonance records with global row and state pair
            indexes, unnormalized fields and normalized energies if stored.
        """
        dims = (*self.batch_dims, *self.mesh_size)
        nrows = math.prod(dims)
        unit = F.real.new_ones(())
        native = _native_mask_operator("candidate_mask", F)
        batches: deque[_Record] = deque()
        step = self.chunk_size or max(nrows, 1)
        derivative_max: _OptionalTensor = None
        for first in range(0, nrows, step):
            last = first + step
            low, high = B_low[first:last], B_high[first:last]
            f, g = F[first:last] / resonance_frequency, Gz[first:last] / resonance_frequency
            loop = self._compute_zero_field_resonance(f, unit)
            loop |= (low < 0) & (high > 0)

            has_loop = bool(loop.any())
            has_nonloop = not bool(loop.all()) if has_loop else True
            if has_loop and derivative_max is None:
                derivative_max = self._flatten(sample.calculate_derivative_max(), dims).to(
                    device=F.device, dtype=F.real.dtype) / resonance_frequency
            if has_nonloop:
                selected = (~loop).nonzero(as_tuple=True)[0] if has_loop else None
                self._search_branch(batches, self.zerofree_solver, self.zerofree_locator,
                                    f, g, low, high, unit, native, first, selected,
                                    diagnostics=diagnostics)
            if has_loop:
                selected = loop.nonzero(as_tuple=True)[0] if has_nonloop else None
                self._search_branch(batches, self.general_solver, self.general_locator,
                                    f, g, low, high, unit, native, first, selected,
                                    loop, derivative_max[first:last], diagnostics)
        return batches

    def forward(self, sample: spin_model.BaseSample, resonance_frequency: torch.Tensor,
                B_low: torch.Tensor, B_high: torch.Tensor, F: torch.Tensor, Gz: torch.Tensor) -> _ResonanceData:
        """Find resonance fields in the supplied magnetic field intervals.

        Normalize F and Gz by the resonance frequency and classify the rows using
        the total splitting of F. Use separate interval solvers and locators for
        looping and non-looping transitions. For looping rows, calculate the
        analytical state energy derivative bound lambda/frequency once. The
        screening operator receives 2*lambda*delta_B/frequency.
        Fields are not normalized. Returned energies are restored to the input
        frequency units. Numerical warnings are issued once after processing all
        chunks and branches. A warning is also issued if no resonance fields are found.

        :param sample: Sample providing calculate_derivative_max() in the input frequency units per field.
        :param resonance_frequency: Positive scalar resonance frequency.
        :param B_low: Lower magnetic field of each interval, shape [N] (broadcastable at the public interface).
        :param B_high: Upper magnetic field of each interval, shape [N] (broadcastable at the public interface).
        :param F: Field-independent part of the Hamiltonian, shape [N, K, K] (or broadcastable at the public interface).
        :param Gz: Zeeman interaction coefficient along z, with the same shape as F and units of frequency per field.
        :return: Tuple of (lower and upper transition eigenvectors), (lower and upper
            level indexes), resonance fields, energies and full eigenvector matrices or None.
            For S = (*batch_dims, *mesh_size, num_transitions), fields have shape S,
            energies and transition eigenvectors have shape [*S, K], indexes have
            shape [num_transitions], and full eigenvector matrices have shape [*S, K, K].
        """
        dim = F.shape[-1]
        dims = (*self.batch_dims, *self.mesh_size)
        F, Gz = (self._flatten(matrix, dims, (dim, dim)) for matrix in (F, Gz))
        B_low, B_high = (self._flatten(field, dims) for field in (B_low, B_high))
        diagnostics = _SearchDiagnostics()
        batches = self._collect_resonance_records(sample, resonance_frequency, B_low, B_high, F, Gz, diagnostics)
        result = self._assemble(batches, resonance_frequency, F, Gz)
        _warn_search_diagnostics(diagnostics)
        if B_low.numel() and result[2].shape[-1] == 0:
            warnings.warn(
                "No resonance fields were found in the supplied magnetic field intervals. "
                "Check the field range, resonance frequency and spin Hamiltonian parameters.",
                UserWarning,
                stacklevel=2,
            )
        return result

    @staticmethod
    def _compute_zero_field_resonance(F: torch.Tensor, resonance_frequency: torch.Tensor) -> torch.Tensor:
        """Determine whether looping transitions can be excluded on one field semiaxis.

        At a positive resonance B_res, the Hellmann-Feynman theorem implies
        B_res*Delta_uv'(B_res) = frequency - (<v|F|v> - <u|F|u>)
                               >= frequency - Delta_1N(0).
        If Delta_1N(0) < frequency, all crossings have positive energy derivatives,
        so at most one resonance per pair is possible on B > 0. On B < 0
        all crossings have negative energy derivatives. Equality and near-equality are
        assigned to the general solver. Intervals crossing zero are handled
        separately by forward().

        :param F: Field-independent part of the Hamiltonian, shape [N, K, K] (or broadcastable at the public interface).
        :param resonance_frequency: Positive scalar resonance frequency.
        :return: Boolean mask indicating rows that require the general solver.
        """
        energies = torch.linalg.eigvalsh(F)
        span = energies[..., -1] - energies[..., 0]
        margin = 8 * torch.finfo(energies.dtype).eps * energies.abs().amax(dim=-1).clamp_min(1)
        return span >= resonance_frequency - margin

    def _search_branch(self, batches: deque[_Record], solver: BaseResonanceIntervalSolver,
                       locator: BaseResonanceLocator, f: torch.Tensor, g: torch.Tensor,
                       low: torch.Tensor, high: torch.Tensor, unit: torch.Tensor,
                       native: tp.Optional[_NativeScreen], offset: tp.Union[int, torch.Tensor],
                       selected: _OptionalTensor = None, loop: _OptionalTensor = None,
                       derivative_max: _OptionalTensor = None,
                       diagnostics: tp.Optional[_SearchDiagnostics] = None) -> None:
        """Run one interval solver and its corresponding locator for the selected rows.

        Local row indexes are mapped to the original flattened orientation indexes
        before appending resonance records.

        :param batches: Deque of resonance records.
        :param solver: Interval solver for the selected branch.
        :param locator: Resonance locator for the selected branch.
        :param f: Normalized field-independent Hamiltonian, shape [N, K, K].
        :param g: Normalized Zeeman coefficient, shape [N, K, K].
        :param low: Lower magnetic field of each interval, shape [N].
        :param high: Upper magnetic field of each interval, shape [N].
        :param unit: Scalar normalized resonance frequency (equal to 1).
        :param native: Optional native screening operator; None selects PyTorch.
        :param offset: Global row offset or tensor mapping local indexes to global indexes.
        :param selected: Optional ordered indexes selecting the rows of this branch.
        :param loop: Optional Boolean flags indicating possible looping transitions, shape [N].
        :param derivative_max: Optional normalized maximum state energy derivative lambda/frequency, shape [N].
        :param diagnostics: Optional search diagnostics shared by all branches.
        """
        if selected is not None:
            f, g, low, high = (x.index_select(0, selected) for x in (f, g, low, high))
            if loop is not None:
                loop, derivative_max = loop[selected], derivative_max[selected]
            offset = selected + offset
        for before, after, rows, finished in solver.iter_intervals(
                f, g, low, high, unit, loop, derivative_max, diagnostics):
            batches.extend(locator.iter_records(before, after, rows, finished, f, g,
                                               self.eigen_finder, loop, derivative_max, offset, unit, native))

    @staticmethod
    def _flatten(tensor: torch.Tensor, dims: tp.Sequence[int], tail: tp.Sequence[int] = ()) -> torch.Tensor:
        """Broadcast and flatten batch and orientation dimensions, preserving trailing dimensions.

        :param tensor: Input tensor.
        :param dims: Batch and orientation dimensions.
        :param tail: Trailing dimensions to preserve.
        :return: Calculated tensor with flattened batch and orientation dimensions.
        """
        rows = math.prod(dims)
        if tensor.numel() == rows * math.prod(tail):
            return tensor.reshape(rows, *tail)
        if tensor.numel() == math.prod(tail):
            return tensor.reshape(1, *tail).expand(rows, *tail)
        return tensor.expand(*dims, *tail).reshape(rows, *tail)