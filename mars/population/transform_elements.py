import math
import typing as tp

import torch


ElementPair = tp.Tuple[torch.Tensor, torch.Tensor]


def _indices(indices_i: torch.Tensor, indices_j: torch.Tensor,
             device: torch.device) -> ElementPair:
    """Validate integer indices and broadcast corresponding pairs."""
    for indices in (indices_i, indices_j):
        if not isinstance(indices, torch.Tensor):
            raise TypeError("Indices must be torch.Tensor objects")
        if indices.dtype not in (torch.int32, torch.int64):
            raise TypeError("Indices must have dtype torch.int32 or torch.int64")
    i = indices_i.to(device=device, dtype=torch.long)
    j = indices_j.to(device=device, dtype=torch.long)
    return torch.broadcast_tensors(i.reshape(1) if i.ndim == 0 else i,
                                   j.reshape(1) if j.ndim == 0 else j)


def _matrix(matrix: torch.Tensor, name: str, size: tp.Optional[int] = None) -> None:
    """Check matrix dimensions without inspecting its values."""
    if matrix.ndim < 2 or matrix.shape[-1] != matrix.shape[-2]:
        raise ValueError(f"{name} must have shape [..., N, N]")
    if size is not None and matrix.shape[-1] != size:
        raise ValueError(f"{name} has an incompatible matrix dimension")


def _rows(matrix: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Select rows with broadcasting over batch dimensions."""
    if matrix.ndim < 2:
        raise ValueError("A matrix must have at least two dimensions")
    if torch.any((indices < 0) | (indices >= matrix.shape[-2])):
        raise IndexError("State indices must satisfy 0 <= index < number of states")
    batch = torch.broadcast_shapes(matrix.shape[:-2], indices.shape[:-1])
    matrix = matrix.expand(*batch, *matrix.shape[-2:])
    indices = indices.expand(*batch, indices.shape[-1])
    return torch.gather(matrix, -2, indices.unsqueeze(-1).expand(
        *indices.shape, matrix.shape[-1]))


def _promote(*tensors: torch.Tensor) -> tp.Tuple[torch.Tensor, ...]:
    """Promote numerical dtypes without moving data between devices."""
    dtype = tensors[0].dtype
    for tensor in tensors[1:]:
        if tensor.device != tensors[0].device:
            raise ValueError("Numerical inputs must be on the same device")
        dtype = torch.promote_types(dtype, tensor.dtype)
    return tuple(tensor.to(dtype=dtype) for tensor in tensors)


def _bilinear(left: torch.Tensor, matrix: torch.Tensor,
              right: torch.Tensor) -> torch.Tensor:
    """Evaluate left @ matrix @ right.conj() for corresponding rows."""
    left, matrix, right = _promote(left, matrix, right)
    return ((left @ matrix) * right.conj()).sum(dim=-1)


def _dephasing_pair(values_ij: torch.Tensor, values_ji: torch.Tensor,
                    i: torch.Tensor, j: torch.Tensor) -> ElementPair:
    """Return real damping coefficients with the population entries zeroed."""
    return (torch.where(i != j, values_ij.real, 0.0),
            torch.where(i != j, values_ji.real, 0.0))


def basis_transformation_rows(
    basis_old: torch.Tensor,
    basis_new: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    """Compute selected rows of the basis transformation matrix.

    :param basis_old: Original orthonormal basis. Shape [..., N, N].
        Columns are basis vectors.
    :param basis_new: Target orthonormal basis. Shape [..., N, N].
        Columns are basis vectors.
    :param indices: Target-state indices. Shape [M] or [..., M].
    :return: Selected transformation rows. Shape [..., M, N].

    Mathematical Formulation:
    -------------------------
    U_selected[p, a] = sum_x basis_new[x, indices[p]]* * basis_old[x, a]

    Notes:
    ------
    The complete U is not constructed. For two sets of indices, call this
    function separately for indices_i and indices_j.
    """
    _matrix(basis_old, "basis_old")
    _matrix(basis_new, "basis_new", basis_old.shape[-1])
    indices, _ = _indices(indices, indices, basis_new.device)
    selected = _rows(basis_new.transpose(-1, -2), indices).conj()
    selected, basis_old = _promote(selected, basis_old)
    return selected @ basis_old


def transform_operator_elements_to_new_basis(
    density_old: torch.Tensor,
    coeffs: torch.Tensor,
    indices_i: torch.Tensor,
    indices_j: torch.Tensor,
) -> ElementPair:
    """Transform selected Hilbert-operator elements to a new basis.

    :param density_old: Operator in the original basis. Shape [..., N, N].
        A density matrix is a particular case; Hermiticity is not assumed.
    :param coeffs: Basis transformation U. Shape [..., N, N].
    :param indices_i: Row-state indices. Shape [M] or [..., M].
    :param indices_j: Column-state indices, broadcastable with indices_i.
    :return: (density_ij, density_ji), each of shape [..., M].

    Mathematical Formulation:
    -------------------------
    rho_new[i, j] = sum_(a,b) U[i,a] * rho_old[a,b] * U[j,b]*

    Notes:
    ------
    Only selected rows of U enter the contractions. Both directions are
    evaluated, so this function also applies to non-Hermitian operators.
    Auxiliary storage scales as O(M*N), excluding existing input tensors.
    """
    _matrix(coeffs, "coeffs")
    _matrix(density_old, "density_old", coeffs.shape[-1])
    i, j = _indices(indices_i, indices_j, coeffs.device)
    ui, uj = _rows(coeffs, i), _rows(coeffs, j)
    return _bilinear(ui, density_old, uj), _bilinear(uj, density_old, ui)


def construct_dephasing_elements(
    dephasing: torch.Tensor,
    indices_i: torch.Tensor,
    indices_j: torch.Tensor,
) -> ElementPair:
    """Construct selected pure-dephasing rates in their original basis.

    :param dephasing: Projector Lindblad coefficients gamma. Shape [..., N].
    :param indices_i: First state indices. Shape [M] or [..., M].
    :param indices_j: Second state indices, broadcastable with indices_i.
    :return: (Gamma_ij, Gamma_ji), each of shape [..., M], real.

    Mathematical Formulation:
    -------------------------
    Gamma[i,j] = (gamma[i] + gamma[j]) / 2, for i != j.
    Gamma[i,i] = 0.

    This is the selected-element counterpart of construct_dephasing_matrix.
    """
    if dephasing.ndim < 1:
        raise ValueError("dephasing must have shape [..., N]")
    i, j = _indices(indices_i, indices_j, dephasing.device)
    vector = dephasing.unsqueeze(-1)
    rates = 0.5 * (_rows(vector, i).squeeze(-1)
                   + _rows(vector, j).squeeze(-1))
    return _dephasing_pair(rates, rates, i, j)


def transform_dephasing_elements_to_new_basis(
    init_dephasing: tp.Optional[torch.Tensor],
    init_pop_transfer: tp.Optional[torch.Tensor],
    probabilities: torch.Tensor,
    unitary: torch.Tensor,
    indices_i: torch.Tensor,
    indices_j: torch.Tensor,
) -> ElementPair:
    """Transform selected dephasing rates including population transfer.

    :param init_dephasing: Initial coherence damping Gamma_old.
        Shape [..., N, N], with zero diagonal. None omits this term.
    :param init_pop_transfer: Initial population generator K_old.
        Shape [..., N, N], including its negative diagonal. None omits it.
    :param probabilities: Squared overlaps |U|^2. Shape [..., N, N].
    :param unitary: Complex basis transformation U. Shape [..., N, N].
    :param indices_i: First state indices. Shape [M] or [..., M].
    :param indices_j: Second state indices, broadcastable with indices_i.
    :return: (Gamma_ij, Gamma_ji), each of shape [..., M], real.

    Mathematical Formulation:
    -------------------------
    Gamma_A[i,j] = sum_(a,b) P[i,a] * Gamma_old[a,b] * P[j,b]
    z[a] = U[i,a] * U[j,a]*
    Gamma_B[i,j] = -Re sum_(a,b) z[a] * K_old[a,b] * z[b]*
    Gamma_new[i,j] = Gamma_A[i,j] + Gamma_B[i,j], for i != j.

    Notes:
    ------
    Matches transform_dephasing_to_new_basis for the retained population
    block and coherence diagonal. For a general superoperator with other
    nonzero entries, use transform_superop_dephasing_elements_to_new_basis.
    Existing dense inputs are accepted, but no new N by N rate matrix is
    formed. For vector Lindblad inputs, use
    transform_lindblad_dephasing_elements_to_new_basis instead.
    """
    _matrix(unitary, "unitary")
    n = unitary.shape[-1]
    _matrix(probabilities, "probabilities", n)
    i, j = _indices(indices_i, indices_j, unitary.device)
    ui, uj = _rows(unitary, i), _rows(unitary, j)
    pi, pj = _rows(probabilities, i), _rows(probabilities, j)
    forward = pi.sum(dim=-1) * 0.0
    reverse = pj.sum(dim=-1) * 0.0
    if init_dephasing is not None:
        _matrix(init_dephasing, "init_dephasing", n)
        forward = forward + _bilinear(pi, init_dephasing, pj).real
        reverse = reverse + _bilinear(pj, init_dephasing, pi).real
    if init_pop_transfer is not None:
        _matrix(init_pop_transfer, "init_pop_transfer", n)
        z = ui * uj.conj()
        forward = forward - _bilinear(z, init_pop_transfer, z).real
        reverse = reverse - _bilinear(z.conj(), init_pop_transfer, z.conj()).real
    return _dephasing_pair(forward, reverse, i, j)


def _local_rows(rows: torch.Tensor, dims: tp.Sequence[int],
                subsystem: int) -> torch.Tensor:
    """Isolate a subsystem in selected rows: [..., M, d_s, N/d_s]."""
    shaped = rows.reshape(*rows.shape[:-1], *dims)
    shaped = shaped.movedim(-len(dims) + subsystem, -len(dims))
    return shaped.reshape(*rows.shape[:-1], dims[subsystem],
                          math.prod(dims) // dims[subsystem])


def _subsystem_dims(dims: tp.Sequence[int], coeffs: torch.Tensor) -> tp.List[int]:
    """Check a product-space decomposition."""
    _matrix(coeffs, "coeffs")
    dims = list(dims)
    if not dims or any(not isinstance(d, int) or d <= 0 for d in dims):
        raise ValueError("subsystem_dims must contain positive integers")
    if math.prod(dims) != coeffs.shape[-1]:
        raise ValueError("Subsystem dimensions do not match coeffs")
    return dims


def transform_lindblad_dephasing_elements_to_new_basis(
    dephasing: tp.Optional[torch.Tensor],
    transition_rates: tp.Optional[torch.Tensor],
    decay_rates: tp.Optional[torch.Tensor],
    coeffs: torch.Tensor,
    indices_i: torch.Tensor,
    indices_j: torch.Tensor,
) -> ElementPair:
    """Compute selected damping rates directly from Lindblad parameters.

    :param dephasing: Projector coefficients gamma. Shape [..., N], or None.
        Jump operators are sqrt(gamma[a]) * |a><a|.
    :param transition_rates: Rates W[a,b] for transitions b -> a.
        Shape [..., N, N], or None. Diagonal entries are ignored.
        Add thermal and driven rates before passing this argument.
    :param decay_rates: Loss rates out of the modeled space.
        Shape [..., N], or None. These contribute -{diag(decay_rates),rho}/2.
    :param coeffs: Basis transformation U. Shape [..., N, N].
    :param indices_i: First state indices. Shape [M] or [..., M].
    :param indices_j: Second state indices, broadcastable with indices_i.
    :return: (Gamma_ij, Gamma_ji), each of shape [..., M], real.

    Mathematical Formulation:
    -------------------------
    p_i[a] = |U[i,a]|^2; q[a] = sum_(b != a) W[b,a]
    h[a] = gamma[a] + q[a] + decay_rates[a]
    z[a] = U[i,a] * conj(U[j,a])
    Gamma[i,j] = sum_a h[a]*(p_i[a]+p_j[a])/2
                 - sum_a gamma[a]*p_i[a]*p_j[a]
                 - Re sum_(a != b) W[a,b]*z[a]*conj(z[b])

    Notes:
    ------
    Inputs use the same rate convention as Liouvilleator. No generator,
    dephasing matrix, or identity transformation is constructed. For these
    Hermiticity-preserving channels Gamma_ij equals Gamma_ji. Auxiliary
    storage scales as O(M*N), excluding existing inputs. Physical rates
    must be real and nonnegative; values are not clamped or normalized.
    """
    _matrix(coeffs, "coeffs")
    n = coeffs.shape[-1]
    i, j = _indices(indices_i, indices_j, coeffs.device)
    ui, uj = _rows(coeffs, i), _rows(coeffs, j)
    pi, pj = ui.abs().square(), uj.abs().square()
    forward = pi.sum(-1) * 0.0
    reverse = pj.sum(-1) * 0.0
    for name, vector in (("dephasing", dephasing), ("decay_rates", decay_rates)):
        if vector is not None and (vector.ndim < 1 or vector.shape[-1] != n):
            raise ValueError(f"{name} must have shape [..., N]")
    if dephasing is not None:
        p, q, gamma = _promote(pi, pj, dephasing)
        part = ((0.5 * (p + q) - p * q) * gamma.unsqueeze(-2)).sum(-1)
        forward, reverse = forward + part.real, reverse + part.real
    if decay_rates is not None:
        p, q, loss = _promote(pi, pj, decay_rates)
        part = (0.5 * (p + q) * loss.unsqueeze(-2)).sum(-1)
        forward, reverse = forward + part.real, reverse + part.real
    if transition_rates is not None:
        _matrix(transition_rates, "transition_rates", n)
        diagonal = transition_rates.diagonal(dim1=-2, dim2=-1)
        outgoing = transition_rates.sum(-2) - diagonal
        p, q, outgoing = _promote(pi, pj, outgoing)
        damping = (0.5 * (p + q) * outgoing.unsqueeze(-2)).sum(-1)
        z = ui * uj.conj()
        z, rates = _promote(z, transition_rates)
        included_diagonal = (z.abs().square() * diagonal.unsqueeze(-2)).sum(-1)
        forward = forward + damping.real - (
            _bilinear(z, rates, z) - included_diagonal).real
        reverse = reverse + damping.real - (
            _bilinear(z.conj(), rates, z.conj()) - included_diagonal).real
    return _dephasing_pair(forward, reverse, i, j)


def transform_kronecker_lindblad_dephasing_elements_to_new_basis(
    dephasing_list: tp.Sequence[tp.Optional[torch.Tensor]],
    rate_list: tp.Sequence[tp.Optional[torch.Tensor]],
    decay_list: tp.Sequence[tp.Optional[torch.Tensor]],
    coeffs: torch.Tensor,
    indices_i: torch.Tensor,
    indices_j: torch.Tensor,
    subsystem_dims: tp.Sequence[int],
) -> ElementPair:
    """Compute selected damping from local Lindblad channels of a product system.

    :param dephasing_list: Local projector coefficients gamma_s.
        Entry s has shape [..., d_s], or is None to omit that contribution.
    :param rate_list: Local transition matrices W_s[a,b] for b -> a.
        Entry s has shape [..., d_s, d_s], or is None. Diagonals are ignored.
    :param decay_list: Local loss vectors. Entry s has shape [..., d_s], or
        is None. Every list must contain one entry for each subsystem.
    :param coeffs: Product-to-target unitary U. Shape [..., N, N], with
        product indices in row-major order and N = product(subsystem_dims).
    :param indices_i: First target-state indices. Shape [M] or [..., M].
    :param indices_j: Second state indices, broadcastable with indices_i.
    :param subsystem_dims: Ordered local Hilbert-space dimensions [d_1,...].
    :return: (Gamma_ij, Gamma_ji), each of shape [..., M], real.

    Mathematical Formulation:
    -------------------------
    Let U_s[i,a,r] isolate subsystem s; r enumerates all other subsystems.
    Define p_i[a] = sum_r |U_s[i,a,r]|^2 and
    C_i[a,b] = sum_r U_s[i,a,r] * conj(U_s[i,b,r]). Then

    h_s[a] = gamma_s[a] + sum_(b != a) W_s[b,a] + decay_s[a]
    Gamma_s[i,j] = sum_a h_s[a]*(p_i[a]+p_j[a])/2
                   - sum_a gamma_s[a]*p_i[a]*p_j[a]
                   - Re sum_(a != b) W_s[a,b]*C_i[a,b]*conj(C_j[a,b])
    Gamma[i,j] = sum_s Gamma_s[i,j], for i != j.

    Notes:
    ------
    Local jump operators act as the identity on all other subsystems.
    The contraction includes transfer of coherences with different spectator
    indices. Do not add transform_kronecker_coherence_transfer_correction
    again. This computes the complete local Lindblad contribution directly.
    No composite rate matrix or composite Liouville superoperator is built.
    Auxiliary tensors have at most M*d_s*d_s elements per batch, in addition
    to selected rows of U. Inputs and cached coefficients are not modified.
    """
    dims = _subsystem_dims(subsystem_dims, coeffs)
    if any(len(values) != len(dims)
           for values in (dephasing_list, rate_list, decay_list)):
        raise ValueError("Each parameter list must contain one entry per subsystem")
    i, j = _indices(indices_i, indices_j, coeffs.device)
    ui, uj = _rows(coeffs, i), _rows(coeffs, j)
    forward = ui.abs().square().sum(dim=-1) * 0.0
    reverse = uj.abs().square().sum(dim=-1) * 0.0
    for s, d in enumerate(dims):
        ai, aj = _local_rows(ui, dims, s), _local_rows(uj, dims, s)
        pi, pj = ai.abs().square().sum(-1), aj.abs().square().sum(-1)
        gamma, rates, loss = dephasing_list[s], rate_list[s], decay_list[s]
        for name, vector in (("dephasing", gamma), ("decay_rates", loss)):
            if vector is not None and (vector.ndim < 1 or vector.shape[-1] != d):
                raise ValueError(f"Local {name} must have shape [..., d_s]")
        if gamma is not None:
            p, q, g = _promote(pi, pj, gamma)
            part = ((0.5 * (p + q) - p * q) * g.unsqueeze(-2)).sum(-1)
            forward, reverse = forward + part.real, reverse + part.real
        if loss is not None:
            p, q, ell = _promote(pi, pj, loss)
            part = (0.5 * (p + q) * ell.unsqueeze(-2)).sum(-1)
            forward, reverse = forward + part.real, reverse + part.real
        if rates is not None:
            _matrix(rates, "Local transition rates", d)
            # Outgoing rates ignore the supplied diagonal without changing rates.
            outgoing = rates.sum(-2) - rates.diagonal(dim1=-2, dim2=-1)
            p, q, outgoing = _promote(pi, pj, outgoing)
            damping = (0.5 * (p + q) * outgoing.unsqueeze(-2)).sum(-1)
            ci = ai @ ai.conj().transpose(-1, -2)
            cj = aj @ aj.conj().transpose(-1, -2)
            ci, cj, rates = _promote(ci, cj, rates)
            product = ci * cj.conj()
            gain_ij = (product * rates.unsqueeze(-3)).sum(dim=(-2, -1))
            gain_ji = (product.conj() * rates.unsqueeze(-3)).sum(dim=(-2, -1))
            diagonal = rates.diagonal(dim1=-2, dim2=-1).unsqueeze(-2)
            gain_diagonal = (product.diagonal(dim1=-2, dim2=-1) * diagonal).sum(-1)
            forward = forward + damping.real - (gain_ij - gain_diagonal).real
            reverse = reverse + damping.real - (gain_ji - gain_diagonal.conj()).real
    return _dephasing_pair(forward, reverse, i, j)


def extract_dephasing_elements_from_superoperator(
    superoperator: torch.Tensor,
    indices_i: torch.Tensor,
    indices_j: torch.Tensor,
) -> ElementPair:
    """Extract selected damping coefficients from an existing superoperator.

    :param superoperator: Liouville generator in the required basis.
        Shape [..., N*N, N*N], using row-major vectorization.
    :param indices_i: First Hilbert-state indices. Shape [M] or [..., M].
    :param indices_j: Second state indices, broadcastable with indices_i.
    :return: (Gamma_ij, Gamma_ji), each of shape [..., M], real.

    Mathematical Formulation:
    -------------------------
    Gamma[i,j] = -Re(L[i*N+j, i*N+j]), for i != j.

    Neither the superoperator nor its diagonal is modified.
    """
    _matrix(superoperator, "superoperator")
    n = math.isqrt(superoperator.shape[-1])
    if n * n != superoperator.shape[-1]:
        raise ValueError("The Liouville dimension must be a perfect square")
    i, j = _indices(indices_i, indices_j, superoperator.device)
    if torch.any((i < 0) | (j < 0) | (i >= n) | (j >= n)):
        raise IndexError("State indices must satisfy 0 <= index < N")
    diagonal = superoperator.diagonal(dim1=-2, dim2=-1).unsqueeze(-1)
    forward = -_rows(diagonal, i * n + j).squeeze(-1).real
    reverse = -_rows(diagonal, j * n + i).squeeze(-1).real
    return _dephasing_pair(forward, reverse, i, j)


def transform_superop_dephasing_elements_to_new_basis(
    superoperator_old: torch.Tensor,
    coeffs: torch.Tensor,
    indices_i: torch.Tensor,
    indices_j: torch.Tensor,
) -> ElementPair:
    """Transform selected diagonal damping coefficients of a dense superoperator.

    :param superoperator_old: Original generator. Shape [..., N*N, N*N].
        All couplings are retained, with row-major vectorization.
    :param coeffs: Hilbert-space basis transformation U. Shape [..., N, N].
    :param indices_i: First state indices. Shape [M] or [..., M].
    :param indices_j: Second state indices, broadcastable with indices_i.
    :return: (Gamma_ij, Gamma_ji), each of shape [..., M], real.

    Mathematical Formulation:
    -------------------------
    t_ij[a,b] = U[i,a] * conj(U[j,b])
    Gamma[i,j] = -Re(t_ij @ L_old @ t_ij.conj()), for i != j.

    Notes:
    ------
    This is exact for an arbitrary supplied generator. It constructs M
    selected Liouville rows of length N*N, rather than the complete
    Kronecker product of U with its complex conjugate.
    The dense input still requires O(N^4) storage; auxiliary storage is
    O(M*N*N). Use the local function for a sum of subsystem generators.
    """
    _matrix(coeffs, "coeffs")
    n = coeffs.shape[-1]
    _matrix(superoperator_old, "superoperator_old", n * n)
    i, j = _indices(indices_i, indices_j, coeffs.device)
    ui, uj = _rows(coeffs, i), _rows(coeffs, j)
    tij = (ui.unsqueeze(-1) * uj.conj().unsqueeze(-2)).flatten(-2)
    tji = (uj.unsqueeze(-1) * ui.conj().unsqueeze(-2)).flatten(-2)
    return _dephasing_pair(-_bilinear(tij, superoperator_old, tij).real,
                           -_bilinear(tji, superoperator_old, tji).real, i, j)


def transform_kronecker_operator_elements(
    density_list: tp.Sequence[torch.Tensor],
    coeffs: torch.Tensor,
    indices_i: torch.Tensor,
    indices_j: torch.Tensor,
) -> ElementPair:
    """Transform selected elements of a tensor product of local operators.

    :param density_list: Local operators. Entry s has shape [..., d_s, d_s].
    :param coeffs: Product-to-target unitary U. Shape [..., N, N], with
        N = product(d_s) and product indices in row-major order.
    :param indices_i: First target-state indices. Shape [M] or [..., M].
    :param indices_j: Second state indices, broadcastable with indices_i.
    :return: (density_ij, density_ji), each of shape [..., M].

    Mathematical Formulation:
    -------------------------
    rho_new[i,j] = U[i,:] @ (rho_1 tensor ... tensor rho_n) @ U[j,:].conj()

    Notes:
    ------
    Operators are applied successively along their subsystem axes. Neither
    the product density matrix nor the transformed density matrix is built.
    Auxiliary storage scales as O(M*N). Hermiticity is not assumed.
    """
    for density in density_list:
        _matrix(density, "Local density")
    dims = _subsystem_dims([density.shape[-1] for density in density_list], coeffs)
    i, j = _indices(indices_i, indices_j, coeffs.device)
    ui, uj, *densities = _promote(_rows(coeffs, i), _rows(coeffs, j), *density_list)

    def apply_product(rows: torch.Tensor) -> torch.Tensor:
        result = rows.conj().reshape(*rows.shape[:-1], *dims)
        for s, density in enumerate(densities):
            result = result.movedim(-len(dims) + s, -1)
            other_dims = [d for k, d in enumerate(dims) if k != s]
            batch_pairs = result.shape[:-len(dims)]
            flat = result.reshape(*batch_pairs, math.prod(other_dims), dims[s])
            flat = flat @ density.transpose(-1, -2).unsqueeze(-3)
            result = flat.reshape(*flat.shape[:-2], *other_dims, dims[s])
            result = result.movedim(-1, -len(dims) + s)
        return result.flatten(-len(dims))

    return ((ui * apply_product(uj)).sum(-1),
            (uj * apply_product(ui)).sum(-1))


def transform_kronecker_superop_dephasing_elements_to_new_basis(
    superoperator_list: tp.Sequence[torch.Tensor],
    coeffs: torch.Tensor,
    indices_i: torch.Tensor,
    indices_j: torch.Tensor,
) -> ElementPair:
    """Compute selected damping from a sum of local Liouville generators.

    :param superoperator_list: Local generators in row-major vectorization.
        Entry s has shape [..., d_s*d_s, d_s*d_s]. Include a zero local
        generator for a subsystem without a contribution.
    :param coeffs: Product-to-target unitary U. Shape [..., N, N], where
        N = product(d_s), with product indices in row-major order.
    :param indices_i: First target-state indices. Shape [M] or [..., M].
    :param indices_j: Second state indices, broadcastable with indices_i.
    :return: (Gamma_ij, Gamma_ji), each of shape [..., M], real.

    Mathematical Formulation:
    -------------------------
    C_i[a,c] = sum_r U_s[i,a,r] * conj(U_s[i,c,r])
    Gamma[i,j] = -Re sum_(s,a,b,c,d) C_i[a,c] * conj(C_j[b,d])
                                            * L_s[(a,b),(c,d)]

    Notes:
    ------
    This is the diagonal of the completely transformed Kronecker sum of
    local generators, with all local couplings retained. Identity maps act
    on spectator subsystems. No secular mask is applied before changing
    basis. The composite Liouville superoperator is never constructed.
    This function also avoids discarding local nonsecular couplings that
    cannot be reconstructed from population and dephasing blocks alone.
    """
    dims = []
    for local in superoperator_list:
        _matrix(local, "Local superoperator")
        d = math.isqrt(local.shape[-1])
        if d * d != local.shape[-1]:
            raise ValueError("Each local Liouville dimension must be a perfect square")
        dims.append(d)
    dims = _subsystem_dims(dims, coeffs)
    i, j = _indices(indices_i, indices_j, coeffs.device)
    ui, uj = _rows(coeffs, i), _rows(coeffs, j)
    forward = ui.abs().square().sum(-1) * 0.0
    reverse = uj.abs().square().sum(-1) * 0.0
    for s, (local, d) in enumerate(zip(superoperator_list, dims)):
        ai, aj = _local_rows(ui, dims, s), _local_rows(uj, dims, s)
        ci = ai @ ai.conj().transpose(-1, -2)
        cj = aj @ aj.conj().transpose(-1, -2)
        ci, cj, local = _promote(ci, cj, local)
        kernel = local.reshape(*local.shape[:-2], d, d, d, d).transpose(-3, -2)
        kernel = kernel.reshape(*local.shape[:-2], d * d, d * d)
        forward = forward - _bilinear(ci.flatten(-2), kernel, cj.flatten(-2)).real
        reverse = reverse - _bilinear(cj.flatten(-2), kernel, ci.flatten(-2)).real
    return _dephasing_pair(forward, reverse, i, j)
