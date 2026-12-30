import typing as tp
import torch

from .. import transform
from .base_coupling_channels import BaseRelaxationChannel

from ..thermal_corrections import ThermalBalanceMode, KMSThermalBalanceCorrector


class LindbladRelaxationChannel(BaseRelaxationChannel):
    """
    Lindblad relaxation channel using jump operators without spectral density.

    The master equation is: dρ/dt = Σ_k [ L_k ρ L_k† - 1/2 {L_k† L_k, ρ} ]
    Jump operators are expected to already include rate scaling (i.e., L_k = √γ_k A_k).
    """
    def __init__(self,
                 operator_components: tp.List[tp.Tuple[tp.Optional[torch.Tensor],
                 tp.Optional[torch.Tensor]]],
                 thermal_balance_mode: tp.Optional[tp.Union[str, ThermalBalanceMode]] = None):
        """
        Initialize the Lindblad relaxation channel with thermal balance settings.

        :param operator_components:
            list of tuples, where each tuple contains two base operator tensors
            used to construct a coupling channel.

            The coupling Hamiltonian is constructed as a sum over channels k:
            H_coupling = sum_k (O_static_k + field * O_dependent_k).

            For each tuple (O_static, O_dependent):
            1. The first operator (field-independent)
            is not multiplied by the external field.
            2. The second operator (field-dependent)
            is multiplied by the external field
               (e.g., Magnetic Field in Tesla).

            If a specific term is not necessary for the system, the corresponding tensor
            should be None. These tensors are constructed from fundamental operators
            (e.g., spin components Sx, Sy, Sz) and should be defined in the same basis
            as the context managing them.

            The final units of O_static we ask to be dimensionless,
            O_dependent must be 1 / Tesla.

            The Lindblad tensor scales as |A|^2 so the total
            dimension of the |A|^2 should be rad/s

        :param thermal_balance_mode: Strategy for enforcing thermal detailed balance.
            Accepts either a string or a `ThermalBalanceMode` enum value:

            - "skip" (or `ThermalBalanceMode.SKIP`): No modification. Use for
              high-temperature limits or when the spectral function is already balanced*
            - "symmetric" (or `ThermalBalanceMode.SYMMETRIC`): Symmetrizes the
              population rates and enforces detailed balance on all transitions.
              Both upward and downward rates are adjusted to preserve the average
              coupling strength while satisfying
            - "complement" (or `ThermalBalanceMode.COMPLEMENT`):
              Preserves nonzero downward transition rates and recalculates
              the corresponding upward transition rates using the Boltzmann
              factor. If only one of two reverse transition rates is nonzero,
              the missing rate is calculated from the existing rate using
              detailed balance.

            Default is "skip"

        :raises ValueError: If `thermal_balance_mode` is a string that does not
            match one of the valid options ("skip", "symmetric", "complement").
        :raises TypeError: If `thermal_balance_mode` is neither a string,
            `ThermalBalanceMode` enum, nor `None`.
        """
        super().__init__(operator_components, thermal_balance_mode)
        self.liouvilleator = transform.Liouvilleator

    def _rates_and_spectral_weights(
            self, operators: tp.List[torch.Tensor],
            energies: torch.Tensor, temperature: torch.Tensor
    ) -> tp.Tuple[torch.Tensor, None]:
        """
        Compute population transfer rates from jump operators.

            W[a, c] = sum_k |(L_k)[a, c]|^2,   a != c

        The thermal balance correction is then applied to W.

        :param operators: Uncorrected jump operators L_k in the eigenbasis,
            with the rate scaling included. Each shape: [..., N, N].
        :param energies: System eigenenergies in Hz. Shape: [..., N].
        :param temperature: Temperature in Kelvin.
        :return: (W, None). W has shape [..., N, N]; there is no spectral density.
        """
        W = self._golden_rule_rates(operators)
        corrector = self.thermal_corrector_partial(energies)
        return corrector.apply_matrix_transform(temperature, W), None

    def compute_relaxation_superoperator(
            self, transformation_unitary: tp.Optional[torch.Tensor],
            fields: tp.Optional[torch.Tensor],
            energies: torch.Tensor, temperature: torch.Tensor) -> torch.Tensor:
        """
        Compute the 2D Liouvillian relaxation superoperator.

        Mathematical formulation

        The density matrix rho is vectorized in row-major order:
        |rho>> = [rho_00, rho_01, ..., rho_0N, rho_10, ...]^T
        The superoperator R acts as:
        d/dt |rho>> = R |rho>>
        where R_(ab),(cd) = R_abcd.

        The row-major index for element (i, j) is i * N + j.
        The superoperator maps index (c, d) to (a, b).

        :param transformation_unitary: Transformation matrix from one basis to another
            Shape: (..., N, N): V_new = U * V * U^dagger, where U is transformation matrix, V is coupling operator.
        :param fields: External magnetic fields in T. The shape [..., N, N]
        :param energies: System eigenenergies in Hz. The shape [..., N]
        :param temperature: The system temperature in K.
        The shape is [] or [t], where t is number of time-steps
        :return: Superoperator matrix. Shape: (..., N^2, N^2).
        """
        operators = self.get_coupling_operators(transformation_unitary, fields, energies, temperature)
        R_raw = sum(self.liouvilleator.lindblad_dissipator_from_operator(operator) for operator in operators)
        R_raw = self.thermal_corrector_partial(energies).apply_superoperator_transform(temperature, R_raw)
        if self.secular:
            return transform.apply_secular_mask(R_raw)
        else:
            return R_raw

    def __repr__(self):
        return (
            f"LindbladRelaxationChannel(\n"
            f"  secular={self.secular}, \n"
            f"  eigen_basis={self.eigen_basis_flag}, \n"
            f"  num_jump_operators={len(self.operator_components)}) \n"
        )


class KMSLindbladRelaxationChannel(LindbladRelaxationChannel):
    """
    Lindblad relaxation channel with Kubo–Martin–Schwinger
    (KMS) detailed balance.

    Constructs a relaxation superoperator in the general
    Gorini–Kossakowski–Sudarshan–Lindblad (GKSL) form using
    thermally corrected jump operators and an additional
    coherent correction operator.

    When thermal correction is enabled, the original jump
    operators must be Hermitian. The coherent correction
    ensures KMS detailed balance with respect to the Gibbs
    density matrix of the static spin Hamiltonian.

    Unlike thermal correction applied directly to the
    relaxation superoperator, this construction preserves
    the GKSL form and therefore guarantees complete positivity
    and trace preservation of the generated dynamics before
    any additional secular projection.

    Jump operators are expected to include relaxation rate
    scaling:

        L_k = sqrt(gamma_k) * A_k,

    where gamma_k is the relaxation rate associated with
    the dimensionless operator A_k.

    References
    ----------
    Z. Ding, B. Li, and L. Lin,
    Efficient Quantum Gibbs Samplers with
    Kubo–Martin–Schwinger Detailed Balance Condition,
    Communications in Mathematical Physics 406, 67 (2025).
    https://doi.org/10.1007/s00220-025-05235-3
    """

    thermal_corrector_class = KMSThermalBalanceCorrector

    def get_coupling_operators(
            self, transformation_unitary: tp.Optional[torch.Tensor],
            fields: tp.Optional[torch.Tensor],
            energies: torch.Tensor,
            temperature: torch.Tensor
    ) -> tp.List[torch.Tensor]:
        """
        Construct thermally corrected jump operators in the eigenbasis.

        Steps:

        1. Build the jump operators L_k and transform them to the eigenbasis
           with the base method.

        2. Compute for each pair of levels:

               x[i, j] = (E_j - E_i) / (k_B * T)

           x > 0 corresponds to the downward transition j -> i,
           x < 0 to the upward one.

        3. Scale the matrix elements:

               B_k[i, j] = sqrt(gamma(x[i, j])) * L_k[i, j]

           where gamma(x) depends on the thermal balance mode:

               "skip":       gamma(x) = 1
               "symmetric":  gamma(x) = 2 / (1 + exp(-x))
               "complement": gamma(x) = exp(min(x, 0))

        In "symmetric" and "complement" modes the operators L_k must be
        Hermitian.

        :param transformation_unitary: Transformation matrix U to the eigenbasis.
            Shape: [..., N, N]. Can be None if `eigen_basis_flag` is True.
        :param fields: External magnetic fields in T. Shape: [..., K].
            If None, only the field-independent components are used.
        :param energies: System eigenenergies in Hz. Shape: [..., N].
        :param temperature: Temperature in Kelvin.
        :return: List of corrected jump operators B_k.
            Each shape: [..., K, N, N].
        """
        operators = super().get_coupling_operators(transformation_unitary, fields, energies, temperature)
        thermal = self.thermal_corrector_partial(energies)
        return thermal.apply_operator_transform(temperature, operators)

    def _rates_and_spectral_weights(
            self, operators: tp.List[torch.Tensor],
            energies: torch.Tensor, temperature: torch.Tensor
    ) -> tp.Tuple[torch.Tensor, None]:
        """
        Compute population transfer rates from corrected jump operators.

            W[a, c] = sum_k |(B_k)[a, c]|^2,   a != c

        No correction is applied here: the operators B_k are already
        thermally corrected by `get_coupling_operators`.

        :param operators: Corrected jump operators B_k. Each shape: [..., N, N].
        :param energies: Unused, kept for the common interface.
        :param temperature: Unused, kept for the common interface.
        :return: (W, None). W has shape [..., N, N]; there is no spectral density.
        """
        return self._golden_rule_rates(operators), None

    def compute_relaxation_superoperator(
            self, transformation_unitary: tp.Optional[torch.Tensor],
            fields: tp.Optional[torch.Tensor],
            energies: torch.Tensor,
            temperature: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute the relaxation superoperator using thermally
        corrected jump operators and the coherent correction.

        The relaxation superoperator is defined as:

            R(rho) = sum_k [
                B_k @ rho @ B_k^dagger
                - 0.5 * {B_k^dagger @ B_k, rho}
            ] - i[G, rho],

        where B_k are the thermally corrected jump operators
        and G is the coherent correction operator.

        The density matrix is vectorized in row-major order.

        If thermal correction is skipped, the relaxation
        superoperator is constructed from the original jump
        operators without the coherent correction.

        If self.secular is True, the secular mask is applied
        to the resulting relaxation superoperator.

        :param transformation_unitary: Unitary transformation
            defining the energy eigenbasis.
            Shape: [..., N, N].
        :param fields: External magnetic fields in Tesla.
        :param energies: System eigenenergies in Hz.
            Shape: [..., N].
        :param temperature: Absolute temperature in Kelvin.
        :return: Relaxation superoperator in Liouville space.
            Shape: [..., N**2, N**2].
        """
        operators = self.get_coupling_operators(transformation_unitary, fields, energies, temperature)
        thermal = self.thermal_corrector_partial(energies)

        G = thermal.compute_coherent_correction(temperature, operators)
        R = sum(self.liouvilleator.lindblad_dissipator_from_operator(op) for op in operators)

        if G is not None:
            R = R - 1j * self.liouvilleator.commutator_superop(G)

        if self.secular:
            R = transform.apply_secular_mask(R)

        return R

    def __repr__(self):
        return f"{self.__class__.__name__}()"