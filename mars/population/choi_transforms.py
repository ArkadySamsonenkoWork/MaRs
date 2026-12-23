import math

import torch


def _superoperator_dim(superoperator: torch.Tensor) -> int:
    """Return the Hilbert space dimension represented by a superoperator.

    The density matrix of an N-level system has ``N^2`` matrix elements. Its
    row-major vectorized representation therefore has ``N^2`` entries, and a
    superoperator acting on it has shape ``[..., N^2, N^2]``.

    Steps:
        1. Read the last two dimensions of the input tensor.
        2. Check that they are equal and are the square of an integer N.
        3. Return N. Leading batch dimensions are not changed.

    :param superoperator: Linear map or generator, shape ``[..., N^2, N^2]``.
    :return: Hilbert space dimension N.
    :raises ValueError: If the matrix dimensions do not represent an N-level system.

    Example:
        >>> _superoperator_dim(torch.eye(9))
        3
    """
    if superoperator.ndim < 2:
        raise ValueError("A superoperator must have at least two dimensions.")

    rows, cols = superoperator.shape[-2:]
    dim = math.isqrt(cols)
    if dim == 0 or rows != cols or dim * dim != cols:
        raise ValueError(
            f"Expected shape [..., N^2, N^2], got {tuple(superoperator.shape)}."
        )
    return dim


def superoperator_to_choi(superoperator: torch.Tensor) -> torch.Tensor:
    """Rearrange a superoperator into its Choi matrix.

    A linear transformation T maps an N-by-N matrix rho to T(rho). MaRs
    stores T in a matrix S acting on row-major vectorized density matrices:
    vec(rho)[i*N + j] = rho[i,j]. The Choi matrix is defined by

        C(T) = sum_{k,l} T(|k><l|) tensor |k><l|,
        C(T)[i*N+k, j*N+l] = S[i*N+j, k*N+l].

    Steps:
        1. Determine N from the final matrix dimensions ``N^2`` by ``N^2``.
        2. Reshape S to ``[..., N, N, N, N]``, with indices (i,j,k,l).
        3. Exchange the middle indices j and k and reshape to ``[..., N^2, N^2]``.

    This function rearranges entries; it does not perform time evolution.
    A time-independent relaxation generator R has a fixed Choi matrix C(R).
    At a chosen time t, the evolution map is Phi_t = exp(t*R); passing
    Phi_t produces C(Phi_t), which generally varies with t. The two Choi
    matrices have different positivity criteria.

    :param superoperator: Map T or generator R, shape ``[..., N^2, N^2]``.
    :return: Unnormalized Choi matrix C(T), shape ``[..., N^2, N^2]``.

    Example:
        >>> identity_map = torch.eye(9, dtype=torch.complex128)
        >>> choi = superoperator_to_choi(identity_map)
        >>> choi.shape
        torch.Size([9, 9])
        >>> omega = maximally_entangled_vector(3)
        >>> torch.allclose(choi, 3 * torch.outer(omega, omega.conj()))
        True
    """
    dim = _superoperator_dim(superoperator)
    batch_shape = superoperator.shape[:-2]
    tensor = superoperator.reshape(*batch_shape, dim, dim, dim, dim)
    return tensor.transpose(-3, -2).reshape(*batch_shape, dim * dim, dim * dim)


def choi_to_superoperator(choi: torch.Tensor) -> torch.Tensor:
    """Recover a row-major superoperator from its Choi matrix.

    The Choi conversion exchanges two of the four tensor indices. Applying
    the same exchange again recovers the original superoperator:

        S[i*N+j, k*N+l] = C[i*N+k, j*N+l].

    Steps:
        1. Interpret the Choi matrix as a four-index tensor (i,k,j,l).
        2. Exchange k and j to restore the original ordering (i,j,k,l).
        3. Return the matrix acting on row-major vec(rho).

    :param choi: Choi matrix, shape ``[..., N^2, N^2]``.
    :return: Linear map or generator, shape ``[..., N^2, N^2]``.

    Example:
        >>> matrix = torch.arange(16).reshape(4, 4)
        >>> torch.equal(choi_to_superoperator(superoperator_to_choi(matrix)), matrix)
        True
    """
    return superoperator_to_choi(choi)


def maximally_entangled_vector(
    dim: int,
    dtype: torch.dtype = torch.complex128,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """Construct the normalized maximally entangled vector for an N-level system.

    The physical system has Hilbert space dimension N = dim. Introduce an
    auxiliary mathematical system with the same dimension N. Their joint
    space has dimension N*N, and the vector in that joint space is

        |omega> = (1/sqrt(N)) * sum_i |i> tensor |i>.

    The auxiliary system is used to express complete positivity. It is not
    an additional particle in the physical spin model.

    Steps:
        1. Allocate an ``N^2``-element vector of zeros.
        2. Set entries i*N+i to 1/sqrt(N), for i = 0,...,N-1.
        3. Return the unit-norm vector |omega>.

    :param dim: Hilbert space dimension N of the physical system, not ``N^2``.
    :param dtype: Tensor data type of the returned vector.
    :param device: PyTorch device of the returned vector.
    :return: Complex or real unit vector, shape ``[N^2]``.
    :raises ValueError: If dim is not positive.

    Example:
        >>> omega = maximally_entangled_vector(2)
        >>> omega.shape
        torch.Size([4])
        >>> torch.allclose(omega.real, torch.tensor([2**-0.5, 0., 0., 2**-0.5], dtype=torch.float64))
        True
    """
    if dim < 1:
        raise ValueError("The Hilbert space dimension must be positive.")

    vector = torch.zeros(dim * dim, dtype=dtype, device=device)
    vector[torch.arange(dim, device=device) * (dim + 1)] = 1.0 / math.sqrt(dim)
    return vector


def choi_state(propagator: torch.Tensor) -> torch.Tensor:
    """Construct the Choi operator of a finite-time map using a unit vector.

    For an N-level system, let |omega> be the normalized maximally
    entangled vector of the system and an N-level auxiliary copy.
    Applying a finite-time map Phi to the physical system alone gives

        (Phi tensor id)(|omega><omega|) = C(Phi)/N.

    Steps:
        1. Read N from the input map of shape ``[..., N^2, N^2]``.
        2. Convert the map to the unnormalized Choi matrix C(Phi).
        3. Divide by N, reflecting the normalization of |omega>.

    For time-independent relaxation R, construct Phi_t = exp(t*R)
    first; the Choi operator then depends on t. For a completely positive,
    trace-preserving map the result is a density matrix of trace one.
    For a completely positive trace-decreasing map it remains positive
    semidefinite but may have trace smaller than one.

    :param propagator: Finite-time map Phi, shape ``[..., N^2, N^2]``; units are
        dimensionless. This argument is a map, not a generator.
    :return: Choi operator C(Phi)/N, shape ``[..., N^2, N^2]``.

    Example:
        >>> identity_map = torch.eye(4, dtype=torch.complex128)
        >>> joint_state = choi_state(identity_map)
        >>> joint_state.shape
        torch.Size([4, 4])
        >>> torch.allclose(joint_state.trace(), torch.tensor(1.0, dtype=torch.complex128))
        True
    """
    dim = _superoperator_dim(propagator)
    return superoperator_to_choi(propagator) / dim


def project_choi_on_complement(choi: torch.Tensor) -> torch.Tensor:
    """Project a generator's Choi matrix onto the kernel of the identity-map Choi matrix.

    This function is used to test whether a time-independent relaxation
    generator R produces completely positive maps Phi_t = exp(t*R) for all
    t >= 0. The unprojected Choi matrix C(R) can have negative eigenvalues
    even when every map Phi_t is completely positive.

    At t=0, Phi_0 is the identity map and

        C(Phi_0) = N|omega><omega|.

    The identity-map Choi matrix is zero on all vectors orthogonal to
    |omega>. For small positive t,

        C(Phi_t) = N|omega><omega| + t*C(R) + O(t^2).

    Those initially zero directions cannot acquire negative eigenvalues.
    The projector onto these directions is

        P = I_(N^2) - |omega><omega|.

    This projector comes from the kernel of C(Phi_0), not from an
    adjustable numerical threshold. In finite dimensions, a constant
    Hermiticity-preserving generator produces completely positive maps
    for every t >= 0 exactly when P*C(R)*P is positive semidefinite.
    This condition is called conditional complete positivity. Trace
    preservation is a separate requirement; physical external decay is
    compatible with the projected positivity condition.

    Steps:
        1. Determine the physical Hilbert space dimension N.
        2. Construct |omega> of length ``N^2`` and P = I - |omega><omega|.
        3. Calculate P*C(R)*P and return the ``N^2``-by-``N^2`` matrix.

    This function does not check Hermiticity or eigenvalue signs. Use
    relaxation_diagnostics.is_completely_positive_generator(R) for the
    complete generator test. For a finite-time map Phi_t, use
    relaxation_diagnostics.is_completely_positive_map(Phi_t), which tests
    C(Phi_t) itself.

    :param choi: Choi matrix C(R) of the generator R, shape ``[..., N^2, N^2]``.
    :return: Projected matrix P*C(R)*P, shape ``[..., N^2, N^2]``.

    Example:
        >>> z = torch.diag(torch.tensor([1.0, -1.0], dtype=torch.complex128))
        >>> generator = torch.kron(z, z.conj()) - torch.eye(4, dtype=z.dtype)
        >>> generator_choi = superoperator_to_choi(generator)
        >>> torch.linalg.eigvalsh(generator_choi).min().item() < 0
        True
        >>> projected = project_choi_on_complement(generator_choi)
        >>> bool((torch.linalg.eigvalsh(projected) >= -1e-12).all())
        True

    The example describes pure dephasing R(rho) = Z*rho*Z - rho.
    The negative eigenvalue of C(R) does not prevent complete positivity
    of exp(t*R); positivity holds on the projected subspace.
    """
    dim = _superoperator_dim(choi)
    dtype = choi.dtype if choi.is_complex() else (
        torch.complex128 if choi.dtype == torch.float64 else torch.complex64
    )
    choi = choi.to(dtype=dtype)
    omega = maximally_entangled_vector(dim, dtype=dtype, device=choi.device)
    projector = torch.eye(dim * dim, dtype=dtype, device=choi.device)
    projector = projector - torch.outer(omega, omega.conj())
    return projector @ choi @ projector


def hermitian_part(matrix: torch.Tensor) -> torch.Tensor:
    """Calculate the Hermitian part of a square matrix.

    Here ``A^H`` denotes the conjugate transpose of ``A``.

    Steps:
        1. Compute the conjugate transpose ``A^H`` of the input A.
        2. Return ``(A + A^H)/2``, which is Hermitian.

    This operation makes a matrix Hermitian; it is not a test of whether
    the original matrix was Hermitian. The independent Hermiticity test
    for a map or generator is choi_hermiticity_deviation().

    :param matrix: Square tensor A, shape ``[..., M, M]``.
    :return: Hermitian matrix ``(A + A^H)/2``, shape ``[..., M, M]``.
    """
    return 0.5 * (matrix + matrix.conj().transpose(-2, -1))


def choi_hermiticity_deviation(superoperator: torch.Tensor) -> torch.Tensor:
    """Measure whether a map or generator preserves Hermitian matrices.

    Here ``A^H`` denotes the conjugate transpose of ``A``.
    A linear transformation T preserves Hermiticity if
    ``T(A^H) = T(A)^H`` for every matrix ``A``. This is equivalent to
    the Choi matrix of ``T`` being Hermitian: ``C(T) = C(T)^H``.

    Steps:
        1. Convert T to its Choi matrix C(T).
        2. Calculate the difference C(T) - C(T)^H.
        3. Return the maximum absolute matrix entry of that difference.

    :param superoperator: Linear map or generator T, shape ``[..., N^2, N^2]``.
    :return: Maximum absolute Hermiticity deviation, shape [...] (scalar
        for an unbatched input). Zero denotes exact Hermiticity preservation.

    Example:
        >>> identity_map = torch.eye(4, dtype=torch.complex128)
        >>> choi_hermiticity_deviation(identity_map).item()
        0.0
    """
    choi = superoperator_to_choi(superoperator)
    deviation = (choi - choi.conj().transpose(-2, -1)).abs()
    return deviation.flatten(start_dim=-2).max(dim=-1).values


def choi_eigenvalues(choi: torch.Tensor) -> torch.Tensor:
    """Return eigenvalues of a Hermitian Choi matrix in ascending order.

    The Hermiticity of the input matrix must be verified before
    calling this function.

    :param choi: Hermitian Choi matrix, shape [..., N^2, N^2].
    :return: Real eigenvalues, shape [..., N^2].
    """
    return torch.linalg.eigvalsh(choi)


def map_complete_positivity_margin(propagator: torch.Tensor) -> torch.Tensor:
    """Find the smallest Choi eigenvalue of a linear evolution map.

    A finite-time map Phi is completely positive exactly when C(Phi) is
    Hermitian and positive semidefinite. The smallest eigenvalue measures
    how close the Choi matrix is to violating positivity.

    Steps:
        1. Form the unnormalized Choi matrix C(Phi).
        2. Calculate eigenvalues of its Hermitian part.
        3. Return the smallest eigenvalue.

    This function does not check Hermiticity of C(Phi). For a full
    numerical test, use relaxation_diagnostics.is_completely_positive_map().

    :param propagator: Finite-time map Phi, shape ``[..., N^2, N^2]``.
    :return: Minimum Choi eigenvalue, shape [...]. Negative values
        indicate failure of positivity when the Choi matrix is Hermitian.

    Example:
        >>> identity_map = torch.eye(4, dtype=torch.complex128)
        >>> abs(map_complete_positivity_margin(identity_map).item()) < 1e-12
        True
    """
    return choi_eigenvalues(superoperator_to_choi(propagator))[..., 0]


def generator_complete_positivity_margin(generator: torch.Tensor) -> torch.Tensor:
    """Find the conditional complete-positivity margin of a generator.

    A constant generator R defines Phi_t = exp(t*R). Its Choi matrix C(R)
    is the derivative at t=0 of the map's Choi matrix and need not be
    positive semidefinite. Conditional complete positivity tests the part
    acting on the kernel of C(Phi_0):

        P = I - |omega><omega|,
        P*C(R)*P >= 0.

    Steps:
        1. Convert the generator R to its Choi matrix C(R).
        2. Project C(R) onto the complement of |omega>.
        3. Calculate the projected matrix's eigenvalues and return the minimum.

    Because P|omega> = 0, zero is always an eigenvalue of the projected
    matrix. For a Hermiticity-preserving generator, a nonnegative minimum
    means that exp(t*R) is completely positive for every t >= 0 in finite
    dimensions. Hermiticity is checked separately by
    relaxation_diagnostics.is_completely_positive_generator().

    :param generator: Constant relaxation generator R, shape ``[..., N^2, N^2]``,
        with rate units such as s^(-1).
    :return: Smallest projected Choi eigenvalue, shape [...], in the same
        rate units as R. Negative values indicate a violation.

    References:
        ----------
        M. M. Wolf, J. Eisert, T. S. Cubitt, and J. I. Cirac,
        Phys. Rev. Lett. 101, 150402 (2008),
        Eq. (2) and Appendix: Deciding Lindblad form.
        DOI: 10.1103/PhysRevLett.101.150402.

        M. M. Wolf, Quantum Channels & Operations: A Guided Tour
        (2012), Proposition 7.2.

    Example:
        >>> z = torch.diag(torch.tensor([1.0, -1.0], dtype=torch.complex128))
        >>> generator = torch.kron(z, z.conj()) - torch.eye(4, dtype=z.dtype)
        >>> abs(generator_complete_positivity_margin(generator).item()) < 1e-12
        True

    """
    projected = project_choi_on_complement(superoperator_to_choi(generator))
    return choi_eigenvalues(projected)[..., 0]


def choi_partial_trace_system(choi: torch.Tensor) -> torch.Tensor:
    """Take the partial trace of a Choi matrix over the physical system.

    The Choi matrix acts on two factors: the N-level physical system and
    an N-level auxiliary copy. Its row index is (i,k) and column index
    is (j,l), where i,j label the physical system and k,l the copy.
    The partial trace over the physical system is

        Tr_system[C][k,l] = sum_i C[(i,k),(i,l)].

    Steps:
        1. Reshape C into a four-index tensor with indices (i,k,j,l).
        2. Set j = i and sum over i.
        3. Return the N-by-N matrix acting on the auxiliary copy.

    For the unnormalized Choi matrix of a finite-time map, this partial
    trace equals the identity if and only if the map preserves trace.
    For a trace-preserving generator it equals zero. For a completely
    positive trace-nonincreasing map it is bounded above by the identity.

    :param choi: Choi matrix C(T), shape ``[..., N^2, N^2]``.
    :return: Partial trace over the physical system, shape ``[..., N, N]``.

    Example:
        >>> identity_map = torch.eye(4)
        >>> reduced = choi_partial_trace_system(superoperator_to_choi(identity_map))
        >>> torch.allclose(reduced, torch.eye(2))
        True
    """
    dim = _superoperator_dim(choi)
    tensor = choi.reshape(*choi.shape[:-2], dim, dim, dim, dim)
    return torch.einsum("...ikil->...kl", tensor)
