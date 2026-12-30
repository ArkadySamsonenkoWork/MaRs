from __future__ import annotations

import math
import typing as tp
from abc import ABC, abstractmethod

import torch
from torch import nn


class BaseEigenSolver(nn.Module, ABC):
    """Interface for the energy levels and eigenstates of a spin Hamiltonian."""

    @abstractmethod
    def forward(self, Hamiltonian: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ascending eigenvalues and the corresponding column eigenvectors."""
        raise NotImplementedError

    @abstractmethod
    def compute_eigenvalues(self, F: torch.Tensor, G: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        """Return the eigenvalues of F + B G at each field B."""
        raise NotImplementedError


class EighEigenSolver(BaseEigenSolver):
    """Select an orthonormal basis for each numerically degenerate energy level.

    A single real symmetric operator X defines the basis convention for all
    magnetic fields and molecular orientations expressed in the same coordinates.
    For a block of eigenvectors V, the columns of V U are ordered by the
    ascending eigenvalues of V^H X V, where U diagonalizes this projection.

    A simple projected spectrum determines the columns up to individual phases.
    Repeated projected eigenvalues leave a basis ambiguity. This convention
    does not track states through crossings or guarantee continuity with field.
    """

    def __init__(self, degeneracy_rel_tol: float = 1e-9) -> None:
        """Set the relative threshold for grouping adjacent energy levels.

        :param degeneracy_rel_tol: Finite nonnegative multiplier of the energy
            scale defined in forward. Zero disables basis selection.
        """
        super().__init__()
        if not math.isfinite(degeneracy_rel_tol) or degeneracy_rel_tol < 0:
            raise ValueError("degeneracy_rel_tol must be finite and nonnegative.")
        self.degeneracy_rel_tol = float(degeneracy_rel_tol)
        self._aux_cache: dict[tuple[int, torch.dtype, torch.device], torch.Tensor] = {}

    def _apply(self, fn: tp.Callable[[torch.Tensor], torch.Tensor], recurse: bool = True) -> EighEigenSolver:
        """Release cached operators when the module changes device or dtype."""
        self._aux_cache.clear()
        super()._apply(fn, recurse=recurse)
        return self

    def _aux_operator(self, K: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        """Return the fixed K by K auxiliary operator in the requested precision.

        An orthonormal cosine transform followed by a Householder reflection
        defines Q. The operator X = Q diag(s) Q^T has equally spaced eigenvalues
        s in [-1, 1]. Cache one representation per dimension, dtype and device.
        """
        key = (K, dtype, device)
        cached = self._aux_cache.get(key)
        if cached is not None:
            return cached

        with torch.inference_mode(False):
            idx = torch.arange(K, dtype=torch.float64, device=device)
            phase = torch.outer(idx + 0.5, idx).mul_(math.pi / K)
            q = phase.cos_().mul_(math.sqrt(2.0 / K))
            q[:, 0].div_(math.sqrt(2.0))

            direction = (idx + 1.0).sqrt_()
            direction.div_(torch.linalg.vector_norm(direction))
            q.addr_(direction, direction @ q, alpha=-2.0)

            spectrum = torch.linspace(-1.0, 1.0, K, dtype=torch.float64, device=device)
            operator = (q * spectrum) @ q.T
            operator = (operator + operator.T).mul_(0.5).to(dtype=dtype)

        self._aux_cache[key] = operator
        return operator

    @torch.no_grad()
    def _degenerate_blocks(self, energies: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Find maximal runs of adjacent gaps below the grouping threshold.

        For each sorted spectrum, its two endpoints determine max_i |E_i|.
        Each run of D - 1 small gaps defines D consecutive states. Padding
        the gap mask with false values exposes both ends of every run in
        a single nonzero operation, including runs at a spectrum boundary.

        :param energies: Ascending energies of shape [N, K], with K >= 2.
        :return: Three integer tensors of shape [M] giving the row, first
            column and dimension of each of the M blocks with D >= 2.
        """
        threshold = torch.maximum(energies[:, :1].abs(), energies[:, -1:].abs())
        threshold.clamp_min_(1.0).mul_(self.degeneracy_rel_tol)
        small = energies.diff(dim=-1) < threshold
        padded = torch.nn.functional.pad(small, (1, 1), value=False)
        boundaries = padded[:, 1:] ^ padded[:, :-1]
        indices = torch.nonzero(boundaries, as_tuple=False)
        rows = indices[::2, 0]
        starts = indices[::2, 1]
        sizes = (indices[1::2, 1] - starts).add_(1)
        return rows, starts, sizes

    @staticmethod
    def _doublet_rotation(projected: torch.Tensor) -> torch.Tensor:
        """Return the ordered eigenvectors of Hermitian 2 by 2 projections.

        Write the lower triangle as a, z, d, with real diagonal entries a
        and d. Set delta = (d - a)/2 and r = hypot(delta, |z|). The lower
        eigenvalue is (a + d)/2 - r. Its eigenvector is proportional to
        (1, -w) for delta >= 0 and (-conj(w), 1) otherwise, with
        w = z / (r + |delta|). This choice avoids subtracting nearly equal
        numbers and ensures |w| <= 1. A scalar matrix gives the identity.

        :param projected: Hermitian matrices of shape [M, 2, 2].
        :return: Unitary matrices of shape [M, 2, 2] with the eigenvectors
            in columns, ordered by increasing auxiliary eigenvalue.
        """
        delta = (projected[:, 1, 1].real - projected[:, 0, 0].real) * 0.5
        z = projected[:, 1, 0]
        denominator = torch.hypot(delta, z.abs()) + delta.abs()
        w = z / torch.where(denominator == 0, 1.0, denominator)
        cosine = torch.rsqrt(1.0 + w.abs().square())
        sine = w * cosine

        first = delta >= 0
        x = torch.where(first, cosine, -sine.conj())
        y = torch.where(first, -sine, cosine)
        return torch.stack((x, -y.conj(), y, x.conj()), dim=-1).reshape(-1, 2, 2)

    def _rotate_subspaces(self, vectors: torch.Tensor, auxiliary: torch.Tensor) -> torch.Tensor:
        """Project the fixed operator and rotate a batch of equal-size blocks.

        :param vectors: Orthonormal columns of shape [M, K, D].
        :param auxiliary: Fixed operator of shape [K, K].
        :return: Rotated columns of shape [M, K, D] spanning the same spaces.
        """
        projected = vectors.mH @ (auxiliary @ vectors)
        if vectors.shape[-1] == 2:
            rotation = self._doublet_rotation(projected)
        else:
            _, rotation = torch.linalg.eigh(projected)
        return vectors @ rotation

    @staticmethod
    def _group_blocks(rows: torch.Tensor, starts: torch.Tensor, sizes: torch.Tensor,
                      dim: int) -> tuple[torch.Tensor, torch.Tensor, list[tuple[int, int]]]:
        """Group degenerate subspaces by dimension.

        Transfer the counts to the host once. Sort the block indices only
        when the batch contains subspaces of different dimensions.

        :param rows: Hamiltonian indices of shape [M].
        :param starts: First column of each block, shape [M].
        :param sizes: Number of states in each block, shape [M].
        :param dim: Dimension of the Hilbert space.
        :return: Grouped row and column indices and a list of (dimension, count)
            pairs in ascending order of subspace dimension.
        """
        counts = sizes.new_zeros(dim + 1)
        counts.scatter_add_(0, sizes, torch.ones_like(sizes))
        host_counts: list[int] = counts[2:].tolist()
        groups = [(d, n) for d, n in enumerate(host_counts, start=2) if n]

        if len(groups) > 1:
            order = sizes.argsort()
            rows = rows.index_select(0, order)
            starts = starts.index_select(0, order)

        return rows, starts, groups

    @staticmethod
    def _iter_block_indices(rows: torch.Tensor, starts: torch.Tensor,
                            groups: tp.Sequence[tuple[int, int]]) -> tp.Iterator[tuple[torch.Tensor, torch.Tensor]]:
        """Yield indices for batches of equally sized subspaces.

        :param rows: Hamiltonian indices grouped by subspace dimension.
        :param starts: First column of each block in the same order as rows.
        :param groups: Nonempty sequence of (dimension, count) pairs in
            ascending order of subspace dimension.
        :yield: Row indices of shape [C, 1] and column indices of shape [C, D]
            for C subspaces of dimension D.
        """
        offsets = torch.arange(groups[-1][0], device=rows.device)
        first = 0
        for size, count in groups:
            last = first + count
            batch = rows[first:last, None]
            columns = starts[first:last, None] + offsets[:size]
            yield batch, columns
            first = last

    def _resolve_degeneracy(self, vectors: torch.Tensor, rows: torch.Tensor,
                            starts: torch.Tensor, sizes: torch.Tensor) -> torch.Tensor:
        """Rotate the eigenvectors in each degenerate block and preserve isolated states.

        :param vectors: Column eigenvectors of shape [N, K, K]. The method
            reuses their storage when they do not require gradients.
        :param rows: Hamiltonian indices of shape [M].
        :param starts: First column of each block, shape [M].
        :param sizes: Number of states in each block, shape [M], with M > 0.
        :return: Eigenvectors of shape [N, K, K] in the selected bases.
        """
        dim = vectors.shape[-1]
        auxiliary = self._aux_operator(dim, vectors.dtype, vectors.device)
        rows, starts, groups = self._group_blocks(rows, starts, sizes, dim)

        output = vectors.clone() if vectors.requires_grad else vectors
        source = vectors.transpose(-1, -2)
        target = output.transpose(-1, -2)

        for batch, columns in self._iter_block_indices(rows, starts, groups):
            block = source[batch, columns].transpose(-1, -2)
            rotated = self._rotate_subspaces(block, auxiliary)
            target[batch, columns] = rotated.transpose(-1, -2)

        return output

    def forward(self, Hamiltonian: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute ascending energies and orthonormal column eigenvectors.

        For each Hamiltonian, let E_i denote its ordered eigenvalues. Consecutive
        levels belong to the same block if their gap is strictly smaller than
        degeneracy_rel_tol * max(1, max_i |E_i|). The threshold applies to
        adjacent gaps, so a block can span a larger energy interval.

        The auxiliary rotation preserves the eigenvalue equation within an
        exactly degenerate block. For unequal energies grouped by tolerance,
        the returned energies are unchanged and the rotated eigenvectors are
        approximate. In exact arithmetic, each unit vector's eigenvalue
        residual norm is bounded by the energy span of its block.

        :param Hamiltonian: Real symmetric or complex Hermitian matrices of
            shape [..., K, K]. The lower triangle defines each matrix.
        :return: Energies of shape [..., K] and eigenvectors of shape
            [..., K, K]. Column i corresponds to energy E_i.
        """
        values, vectors = torch.linalg.eigh(Hamiltonian)
        dim = values.shape[-1]
        if dim < 2 or self.degeneracy_rel_tol == 0.0:
            return values, vectors

        rows, starts, sizes = self._degenerate_blocks(values.reshape(-1, dim))
        if rows.numel() == 0:
            return values, vectors

        result = self._resolve_degeneracy(vectors.reshape(-1, dim, dim), rows, starts, sizes)
        return values, result.reshape_as(vectors)

    def compute_eigenvalues(self, F: torch.Tensor, G: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        """Compute the energy levels of H(B) = F + B G without eigenvectors.

        :param F: Field-independent Hamiltonian of shape [..., K, K].
        :param G: Field coefficient of shape [..., K, K] in energy per field.
        :param B: Scalar tensor or field values broadcastable with the batch
            dimensions. A field tensor of the same rank as the broadcast
            Hamiltonian with two trailing singleton axes is also accepted.
        :return: Ascending energies of shape [..., K] after broadcasting.
        """
        expanded = B.ndim == max(F.ndim, G.ndim) and B.shape[-2:] == (1, 1)
        field = B if expanded else B[..., None, None]
        return torch.linalg.eigvalsh(torch.addcmul(F, G, field))
