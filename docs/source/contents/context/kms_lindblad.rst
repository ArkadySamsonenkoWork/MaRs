.. _kms_lindblad:

KMS Lindblad Relaxation Channel
==============================

The :class:`~mars.population.relaxation_channels.lindblad.KMSLindbladRelaxationChannel`
uses the same operator specification as the conventional Lindblad relaxation
channel (see :ref:`relaxation_channels`) but employs an alternative thermal
correction based on the Kubo–Martin–Schwinger (KMS) detailed balance condition.
Unlike the conventional thermal correction described in :ref:`detailed_balance`,
this procedure preserves complete positivity of the relaxation dynamics
without requiring the secular approximation.

Thermal Correction
------------------

For Hermitian input jump operators :math:`L_k`, the thermally corrected
jump operators :math:`B_k` are constructed in the energy eigenbasis as

.. math::

   (B_k)_{ij} = \sqrt{f(x_{ij})}(L_k)_{ij},
   \qquad
   x_{ij} = \frac{E_j-E_i}{k_B T},

where :math:`E_i` and :math:`E_j` are the energy eigenvalues,
:math:`k_B` is the Boltzmann constant, :math:`T` is the absolute
temperature, and :math:`f(x)` is the thermal correction factor.

The following thermal correction modes are supported:

.. math::

   f(x) =
   \begin{cases}
       1, & \text{skip},\\
       \dfrac{2}{1+\exp(-x)}, & \text{symmetric},\\
       \exp(\min(x,0)), & \text{complement}.
   \end{cases}

The symmetric and complement modes satisfy the detailed balance
condition

.. math::

   f(-x) = \exp(-x)f(x).

In addition to the correction of the jump operators, the relaxation
generator includes a coherent correction operator :math:`G`, defined as

.. math::

   G_{ij} =
   -\frac{i}{2}\tanh\left(\frac{x_{ij}}{4}\right)
   \left(\sum_k B_k^\dagger B_k\right)_{ij}.

The resulting relaxation generator acting on the density matrix
:math:`\rho` is

.. math::

   \mathcal{R}(\rho) =
   -i[G,\rho]
   + \sum_k
   \left(
       B_k\rho B_k^\dagger
       - \frac{1}{2}\{B_k^\dagger B_k,\rho\}
   \right).

In the skip mode, the original jump operators are retained and
:math:`G=0`. In the symmetric and complement modes, the resulting
generator satisfies KMS detailed balance with respect to the Gibbs
density matrix. The generator retains the
Gorini–Kossakowski–Sudarshan–Lindblad (GKSL) form, ensuring complete
positivity and trace preservation of the relaxation dynamics.

Comparison with Conventional Lindblad Relaxation
------------------------------------------------

For identical Hermitian input jump operators and symmetric thermal
correction, both Lindblad relaxation channels yield identical kinetic
matrices and diagonal coherence decay coefficients. Consequently, both
channels yield identical relaxation superoperators when only population
transfer and diagonal coherence decay terms are retained.

Without this approximation, the relaxation superoperators generally
differ in the population-coherence coupling and off-diagonal coherence
transfer terms. The KMS thermal correction modifies these terms
consistently with the correction of the population transfer rates,
thereby preserving complete positivity.

Implementation in MaRs
----------------------

The thermal correction is implemented in
:class:`~mars.population.thermal_corrections.KMSThermalBalanceCorrector`
and used by
:class:`~mars.population.relaxation_channels.lindblad.KMSLindbladRelaxationChannel`.

The specification of relaxation operators and relaxation parameters
is identical to that of the conventional Lindblad relaxation channel
(see :ref:`relaxation_channels`).

Reference
---------

Z. Ding, B. Li, and L. Lin,
*Efficient Quantum Gibbs Samplers with Kubo–Martin–Schwinger
Detailed Balance Condition*,
`arXiv:2404.05998 <https://arxiv.org/abs/2404.05998>`_.
