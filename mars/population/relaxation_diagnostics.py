import typing as tp

import torch
from . import choi_transforms
from .tr_utils import relaxation_map


def _default_relative_tolerance(dtype: torch.dtype) -> float:
    """Choose the relative tolerance for the tensor precision.

    Steps:
        1. Read the PyTorch dtype of the tested matrix.
        2. Return 1e-10 for float64/complex128 or 1e-5 otherwise.

    The tolerance is later multiplied by the largest absolute entry of
    the tested matrix to form a scale-dependent numerical threshold.

    :param dtype: Data type of the map or generator matrix.
    :return: Relative tolerance used by the numerical diagnostics.
    """
    if dtype in (torch.float64, torch.complex128):
        return 1e-10
    return 1e-5


def _complete_positivity_tolerance(matrix: torch.Tensor, atol: float, rtol: tp.Optional[float]) -> torch.Tensor:
    """Calculate the numerical tolerance for every matrix in a batch.

    The applied threshold is atol + rtol*max(abs(A_ij)). The maximum is
    taken separately for each matrix over its last two dimensions.

    Steps:
        1. Choose a default relative tolerance when rtol is None.
        2. Find the largest absolute entry of each input matrix.
        3. Return the sum of absolute and relative tolerances.

    :param matrix: Map or generator, shape ``[..., N^2, N^2]``.
    :param atol: Absolute numerical tolerance in units of matrix entries.
    :param rtol: Relative tolerance; None selects a dtype-based default.
    :return: Nonnegative tolerance tensor with shape [...].
    """
    if rtol is None:
        rtol = _default_relative_tolerance(matrix.dtype)
    scale = matrix.abs().flatten(start_dim=-2).max(dim=-1).values
    return atol + rtol * scale


def is_hermiticity_preserving(
        superoperator: torch.Tensor, atol: float = 0.0, rtol: tp.Optional[float] = None
) -> torch.Tensor:
    """Test whether a linear map or generator preserves Hermiticity.

    Here ``A^H`` denotes the conjugate transpose of ``A``.
    A transformation ``T`` preserves Hermiticity when
    ``T(A^H) = T(A)^H`` for every matrix ``A``. Its Choi matrix must
    satisfy ``C(T) = C(T)^H``.
    This condition applies to both finite-time maps and generators.

    Steps:
        1. Determine atol + rtol*max(abs(T_ij)) for each input matrix.
        2. Convert T to C(T) and compute max(abs(C(T) - C(T)^H)).
        3. Return True when the deviation is within the tolerance.

    :param superoperator: Linear map or generator T, shape ``[..., N^2, N^2]``.
    :param atol: Absolute tolerance for the matrix-element comparison.
    :param rtol: Relative tolerance; None selects 1e-10 for double
        precision or 1e-5 for single precision.
    :return: Boolean tensor, shape [...]; True indicates Hermiticity
        preservation within numerical tolerance.

    Example:
        >>> bool(is_hermiticity_preserving(torch.eye(4)))
        True
    """
    tolerance = _complete_positivity_tolerance(superoperator, atol, rtol)
    return choi_transforms.choi_hermiticity_deviation(superoperator) <= tolerance


def is_completely_positive_map(
        propagator: torch.Tensor, atol: float = 0.0, rtol: tp.Optional[float] = None
) -> torch.Tensor:
    """Test complete positivity of a finite-time evolution map.

    A linear map Phi is completely positive when Phi tensor id maps
    positive semidefinite joint-system operators to positive semidefinite
    operators, for an auxiliary system of arbitrary dimension. The Choi
    theorem reduces this requirement to the ``N^2``-by-``N^2`` matrix C(Phi):

        Phi is completely positive  <=>  C(Phi) = C(Phi)^H and C(Phi) >= 0.

    For time-independent relaxation R, obtain the map at time t as
    Phi_t = exp(t*R). This function tests the supplied map at that time.
    One such calculation makes no claim about other times.

    Steps:
        1. Set a tolerance using the maximum absolute matrix entry.
        2. Construct C(Phi) and test its Hermiticity.
        3. Calculate the smallest eigenvalue of the Hermitian part of C(Phi).
        4. Return True if the Hermiticity deviation and eigenvalue tests pass.

    :param propagator: Finite-time evolution map Phi, shape ``[..., N^2, N^2]``,
        acting on row-major vectorized density matrices.
    :param atol: Absolute tolerance for matrix elements and eigenvalues.
    :param rtol: Relative tolerance; None selects a dtype-based default.
    :return: Boolean tensor with shape [...]; True means complete
        positivity within the specified numerical tolerance.

    Example:
        >>> identity_map = torch.eye(4, dtype=torch.complex128)
        >>> bool(is_completely_positive_map(identity_map))
        True
    """
    tolerance = _complete_positivity_tolerance(propagator, atol, rtol)
    hermitian = choi_transforms.choi_hermiticity_deviation(propagator) <= tolerance
    positive = choi_transforms.map_complete_positivity_margin(propagator) >= -tolerance
    return hermitian & positive


def is_completely_positive_generator(
        generator: torch.Tensor, atol: float = 0.0, rtol: tp.Optional[float] = None
) -> torch.Tensor:
    """Test whether a constant generator produces completely positive evolution.

    A relaxation generator R defines the family of maps Phi_t = exp(t*R)
    for t >= 0. The generator's Choi matrix C(R) need not be positive:
    C(R) is the derivative of C(Phi_t) at t=0. To test the generator,
    consider the Choi matrix of the identity map at t=0:

        C(Phi_0) = N|omega><omega|.

    It is zero on the subspace orthogonal to |omega>. For positive t,
    complete positivity requires the derivative in that subspace to be
    nonnegative. The projector onto this subspace is

        P = I - |omega><omega|.

    For a constant generator acting on finite-dimensional matrices,
    Hermiticity preservation and P*C(R)*P >= 0 are together necessary
    and sufficient for Phi_t to be completely positive for every t >= 0.
    This test does not impose trace preservation. In particular,
    physical external decay can be completely positive while losing trace.

    Steps:
        1. Determine the numerical tolerance for the generator R.
        2. Test Hermiticity preservation through C(R) = C(R)^H.
        3. Construct P*C(R)*P and calculate its smallest eigenvalue.
        4. Return True when both conditions pass within tolerance.

    :param generator: Time-independent relaxation generator R,
        shape ``[..., N^2, N^2]``, with rate units such as s^(-1).
    :param atol: Absolute tolerance in generator units.
    :param rtol: Relative tolerance; None selects a dtype-based default.
    :return: Boolean tensor with shape [...]; True indicates that
        exp(t*R) is completely positive for all t >= 0 within the
        numerical tolerance of the generator test.

    Example:
        >>> z = torch.diag(torch.tensor([1., -1.], dtype=torch.complex128))
        >>> generator = torch.kron(z, z.conj()) - torch.eye(4, dtype=z.dtype)
        >>> bool(is_completely_positive_generator(generator))
        True
    """
    tolerance = _complete_positivity_tolerance(generator, atol, rtol)
    hermitian = choi_transforms.choi_hermiticity_deviation(generator) <= tolerance
    positive = choi_transforms.generator_complete_positivity_margin(generator) >= -tolerance
    return hermitian & positive


def extract_trace_rate_matrix(generator: torch.Tensor) -> torch.Tensor:
    """Extract the operator determining instantaneous population loss or gain.

    Let a time-independent generator R describe d rho/dt = R(rho).
    Its action on the total population is

        d Tr(rho)/dt = Tr(M rho),
        M[l,k] = sum_i R[(i,i),(k,l)].

    Steps:
        1. Select rows i*N+i of R, corresponding to output populations.
        2. Sum these rows over i to obtain coefficients of rho[k,l].
        3. Reshape to an N-by-N array and transpose to obtain M[l,k].

    For trace-preserving relaxation, M = 0. For the physical external
    loss term R_loss(rho) = -1/2 {Gamma, rho}, where Gamma is positive
    semidefinite, M = -Gamma and Tr(M rho) <= 0 for rho >= 0.
    The diagonal entries of M are the column sums of the population
    block of R; coherences can contribute through off-diagonal entries.

    :param generator: Relaxation generator R, shape ``[..., N^2, N^2]``.
    :return: Trace-rate operator M, shape ``[..., N, N]``, with rate units
        equal to those of R.

    Example:
        >>> loss = torch.tensor([0.2, 0.4], dtype=torch.float64)
        >>> generator = -0.5 * (loss.repeat_interleave(2)[:, None] + loss.repeat(2)[None, :])
        >>> generator = torch.diag(generator.diagonal())
        >>> torch.allclose(extract_trace_rate_matrix(generator), -torch.diag(loss))
        True
    """
    dim = choi_transforms._superoperator_dim(generator)
    population_rows = generator[..., torch.arange(dim, device=generator.device) * (dim + 1), :]
    traced = population_rows.sum(dim=-2)
    return traced.reshape(*generator.shape[:-2], dim, dim).transpose(-2, -1)


def map_trace_preservation_deviation(propagator: torch.Tensor) -> torch.Tensor:
    """Measure how closely a finite-time map preserves total population.

    For a linear map Phi, trace preservation means Tr(Phi(rho)) = Tr(rho)
    for every rho. With the unnormalized Choi matrix C(Phi), this is

        Tr_system[C(Phi)] = I_N.

    Steps:
        1. Convert Phi to its Choi matrix and trace out the physical system.
        2. Subtract the N-by-N identity matrix.
        3. Return the maximum absolute matrix entry of the difference.

    A zero result means exact trace preservation. A map with physical
    external decay can have a nonzero result while remaining completely
    positive and trace-nonincreasing. This diagnostic measures trace
    preservation and does not test trace nonincrease.

    :param propagator: Finite-time map Phi, shape ``[..., N^2, N^2]``.
    :return: Maximum trace-preservation deviation, shape [...].

    Example:
        >>> map_trace_preservation_deviation(torch.eye(4)).item()
        0.0
    """
    dim = choi_transforms._superoperator_dim(propagator)
    reduced = choi_transforms.choi_partial_trace_system(choi_transforms.superoperator_to_choi(propagator))
    identity = torch.eye(dim, dtype=reduced.dtype, device=reduced.device)
    return (reduced - identity).abs().flatten(start_dim=-2).max(dim=-1).values


def generator_trace_preservation_deviation(generator: torch.Tensor) -> torch.Tensor:
    """Measure whether a generator preserves total population.

    A generator R preserves trace when d Tr(rho)/dt = 0 for every rho.
    The trace-rate operator M returned by extract_trace_rate_matrix(R)
    must therefore vanish identically.

    Steps:
        1. Extract M from the rows representing output populations.
        2. Return the largest absolute entry of M.

    A zero result means exact trace preservation. This diagnostic does
    not test whether trace is nonincreasing under physical external decay;
    that requires the trace-rate operator M to be negative semidefinite
    for Hermitian, completely positive relaxation.

    :param generator: Relaxation generator R, shape ``[..., N^2, N^2]``.
    :return: Maximum absolute entry of the trace-rate operator, shape [...].

    Example:
        >>> generator_trace_preservation_deviation(torch.zeros(4, 4)).item()
        0.0
    """
    return extract_trace_rate_matrix(generator).abs().flatten(start_dim=-2).max(dim=-1).values


def evaluate_relaxation_properties(
    relaxation_superoperator: torch.Tensor,
    initial_density: torch.Tensor,
    time: tp.Union[float, torch.Tensor],
) -> tp.Dict[str, torch.Tensor]:
    """Evaluate the evolution of trace, Hermiticity, and Choi eigenvalues.

    The generator R has units s^(-1). Complete positivity concerns the
    finite-time map ``Phi_t = exp(t*R)``, not the unprojected Choi matrix
    of R. The normalized Choi matrix of Phi_t is obtained with the existing
    MaRs function ``choi_transforms.choi_state(Phi_t)``.

    Steps:
        1. Compute Phi_t using ``relaxation_map`` at the requested times.
        2. Propagate the row-major vectorization of ``initial_density``.
        3. Calculate ``Tr(rho(t))`` and the largest absolute entry of
           ``rho(t)-rho(t)^H``, where ``H`` means conjugate transpose.
        4. Construct the normalized Choi matrix ``C(Phi_t)/N`` and calculate
           the smallest eigenvalue of its Hermitian part.

    A nonnegative smallest Choi eigenvalue is a complete-positivity
    diagnostic only if the Choi matrix is Hermitian. The eigenvalues
    sampled at the supplied times do not prove complete positivity at
    every time. Use the separate generator criterion for that purpose.

    :param relaxation_superoperator: Constant generator R with shape
        ``[..., N^2, N^2]``, in s^(-1), using row-major vectorization.
    :param initial_density: Initial density matrix, shape ``[N, N]``.
        For physical trace interpretation, it is positive semidefinite
        and has unit trace. The same state is used across input batches.
    :param time: Nonnegative elapsed time in seconds, scalar or tensor
        with shape ``[T]``.
    :return: Dictionary with three tensor entries. ``trace`` is the real
        part of Tr(rho(t)); ``hermiticity`` is the maximum absolute entry
        of rho(t)-rho(t)^H; ``min_choi`` is the minimum eigenvalue of the
        Hermitian part of C(Phi_t)/N. Each entry has shape ``[...]`` for a
        scalar time or ``[T, ...]`` for a time vector, where ... denotes
        the generator's batch dimensions.

    Example:
        >>> generator = torch.zeros((4, 4), dtype=torch.float64)
        >>> initial = torch.eye(2, dtype=torch.float64) / 2
        >>> result = evaluate_relaxation_properties(generator, initial, 0.0)
        >>> bool(torch.allclose(result["trace"], torch.ones_like(result["trace"])))
        True
    """
    evolution_map = relaxation_map(relaxation_superoperator, time)
    dimension = initial_density.shape[-1]
    dtype = torch.promote_types(evolution_map.dtype, initial_density.dtype)
    evolved = torch.matmul(
        evolution_map.to(dtype),
        initial_density.reshape(dimension * dimension).to(dtype),
    ).reshape(evolution_map.shape[:-2] + (dimension, dimension))
    choi = choi_transforms.choi_state(evolution_map)
    return {
        "trace": torch.diagonal(evolved, dim1=-2, dim2=-1).sum(dim=-1).real,
        "hermiticity": (evolved - evolved.conj().transpose(-2, -1)).abs().amax(dim=(-2, -1)),
        "min_choi": choi_transforms.choi_eigenvalues(choi)[..., 0],
    }


def evaluate_generator_properties(
        generator: torch.Tensor, atol: float = 0.0, rtol: tp.Optional[float] = None
) -> tp.Dict[str, torch.Tensor]:
    """Evaluate the physical properties of a time-independent generator.

    A generator R defines the evolution Phi(t) = exp(t * R).
    In a finite-dimensional Hilbert space, Phi(t) is completely positive
    for all t >= 0 if and only if

        C(R) = C(R)^H,
        P C(R) P >= 0,

    where C(R) is the Choi matrix of R, H denotes the conjugate
    transpose, and P is the orthogonal projector onto the complement
    of the normalized maximally entangled vector.

    Trace preservation and trace nonincrease are assessed independently
    using the partial trace B of C(R) over the physical system.
    Trace preservation requires B = 0, whereas trace nonincrease
    requires B <= 0 in the positive semidefinite ordering.

    References:
        M. M. Wolf et al., Phys. Rev. Lett. 101, 150402 (2008),
        Eq. (2). DOI: 10.1103/PhysRevLett.101.150402.

        M. M. Wolf, Quantum Channels & Operations:
        A Guided Tour (2012), Proposition 7.2.

    :param generator: Time-independent generator, shape [..., N^2, N^2].
    :param atol: Absolute numerical tolerance in generator units.
    :param rtol: Relative numerical tolerance.
    :return: Dictionary of quantitative diagnostics and Boolean
        tensors describing Hermiticity preservation, complete positivity
        of the generated evolution, trace preservation, and trace
        nonincrease. Each tensor has shape [...].
        Spectral diagnostics are NaN if Hermiticity is not preserved.
    """
    choi = choi_transforms.superoperator_to_choi(generator)
    tolerance = _complete_positivity_tolerance(generator, atol, rtol)

    hermiticity_deviation = (choi - choi.mH).abs().amax(dim=(-2, -1))
    hermiticity_preserving = torch.isfinite(choi).all(dim=(-2, -1)) & (hermiticity_deviation <= tolerance)

    projected_choi = choi_transforms.project_choi_on_complement(choi)
    partial_trace = choi_transforms.choi_partial_trace_system(choi)

    min_eigenvalue = torch.full_like(tolerance, float("nan"))
    max_trace_eigenvalue = torch.full_like(tolerance, float("nan"))

    if hermiticity_preserving.any():
        min_eigenvalue[hermiticity_preserving] =\
            torch.linalg.eigvalsh(projected_choi[hermiticity_preserving])[..., 0]
        max_trace_eigenvalue[hermiticity_preserving] =\
            torch.linalg.eigvalsh(partial_trace[hermiticity_preserving])[..., -1]

    trace_deviation = partial_trace.abs().amax(dim=(-2, -1))
    trace_tolerance = partial_trace.shape[-1] * tolerance

    return {
        "hermiticity_deviation": hermiticity_deviation,
        "min_projected_choi_eigenvalue": min_eigenvalue,
        "trace_preservation_deviation": trace_deviation,
        "max_trace_rate_eigenvalue": max_trace_eigenvalue,
        "hermiticity_preserving": hermiticity_preserving,
        "completely_positive": hermiticity_preserving & (min_eigenvalue >= -tolerance),
        "trace_preserving": torch.isfinite(trace_deviation) & (trace_deviation <= trace_tolerance),
        "trace_nonincreasing": hermiticity_preserving & (max_trace_eigenvalue <= trace_tolerance),
    }


def evaluate_map_properties(
        propagator: torch.Tensor, atol: float = 0.0, rtol: tp.Optional[float] = None
) -> tp.Dict[str, torch.Tensor]:
    """Evaluate the physical properties of a linear quantum map.

    A linear map Phi transforms a density matrix according to
    rho_out = Phi(rho_in).

    According to the Choi theorem, Phi is completely positive if
    and only if its Choi matrix C(Phi) is Hermitian and positive
    semidefinite.

    Trace preservation and trace nonincrease are assessed independently
    using the partial trace B of C(Phi) over the physical system.
    Trace preservation requires B = I, whereas trace nonincrease
    requires B <= I in the positive semidefinite ordering.

    The map need not be obtained from a generator. If Phi = exp(t * R),
    the results characterize the evolution at the specified time t.

    References:
        M. D. Choi, Completely positive linear maps on complex matrices,
        Linear Algebra and its Applications 10, 285-290 (1975).
        DOI: 10.1016/0024-3795(75)90075-0.

    :param propagator: Linear map, shape [..., N^2, N^2].
    :param atol: Absolute numerical tolerance.
    :param rtol: Relative numerical tolerance.
    :return: Dictionary of quantitative diagnostics and Boolean
        tensors describing Hermiticity preservation, complete positivity,
        trace preservation, and trace nonincrease.
        Each tensor has shape [...].
        Spectral diagnostics are NaN if Hermiticity is not preserved.
    """
    choi = choi_transforms.superoperator_to_choi(propagator)
    tolerance = _complete_positivity_tolerance(propagator, atol, rtol)

    hermiticity_deviation = (choi - choi.mH).abs().amax(dim=(-2, -1))
    hermiticity_preserving = torch.isfinite(choi).all(dim=(-2, -1)) & (hermiticity_deviation <= tolerance)

    partial_trace = choi_transforms.choi_partial_trace_system(choi)
    dimension = partial_trace.shape[-1]
    trace_difference = partial_trace - torch.eye(dimension, dtype=choi.dtype, device=choi.device)

    min_eigenvalue = torch.full_like(tolerance, float("nan"))
    max_trace_eigenvalue = torch.full_like(tolerance, float("nan"))

    if hermiticity_preserving.any():
        min_eigenvalue[hermiticity_preserving] =\
            torch.linalg.eigvalsh(choi[hermiticity_preserving])[..., 0]
        max_trace_eigenvalue[hermiticity_preserving] =\
            torch.linalg.eigvalsh(trace_difference[hermiticity_preserving])[..., -1]

    trace_deviation = trace_difference.abs().amax(dim=(-2, -1))
    rtol = _default_relative_tolerance(propagator.dtype) if rtol is None else rtol
    trace_tolerance = (dimension * tolerance).clamp_min(atol + rtol)

    return {
        "hermiticity_deviation": hermiticity_deviation,
        "min_choi_eigenvalue": min_eigenvalue,
        "trace_preservation_deviation": trace_deviation,
        "max_trace_excess_eigenvalue": max_trace_eigenvalue,
        "hermiticity_preserving": hermiticity_preserving,
        "completely_positive": hermiticity_preserving & (min_eigenvalue >= -tolerance),
        "trace_preserving": torch.isfinite(trace_deviation) & (trace_deviation <= trace_tolerance),
        "trace_nonincreasing": hermiticity_preserving & (max_trace_eigenvalue <= trace_tolerance),
    }