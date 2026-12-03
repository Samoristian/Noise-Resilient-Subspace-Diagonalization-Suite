"""Silicon spin-qubit biased dephasing, gate, and readout noise models."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from krylov_sqd_spin.hamiltonians import pauli_string_to_matrix


@dataclass(frozen=True)
class SiliconSpinNoiseModel:
    """Physically motivated error model for silicon quantum-dot spin qubits.

    Silicon spin qubits exhibit strong noise bias (p_z >> p_x, p_y) due to
    1/f charge noise and nuclear spin bath fluctuations (Ramsey T2* dephasing),
    alongside two-qubit exchange gate errors and asymmetric readout errors.
    """

    p_z_1q: float = 0.002
    bias_eta: float = 20.0
    p_2q_depolarizing: float = 0.008
    readout_p0_to_1: float = 0.03
    readout_p1_to_0: float = 0.05

    def __post_init__(self) -> None:
        if self.bias_eta <= 0:
            raise ValueError("bias_eta must be > 0.")
        if not (0.0 <= self.p_z_1q < 0.5):
            raise ValueError("p_z_1q must be in [0, 0.5).")
        if not (0.0 <= self.p_2q_depolarizing < 0.75):
            raise ValueError("p_2q_depolarizing must be in [0, 0.75).")

    @property
    def p_x_1q(self) -> float:
        return self.p_z_1q / self.bias_eta

    @property
    def p_y_1q(self) -> float:
        return self.p_z_1q / self.bias_eta

    def single_qubit_confusion_matrix(self) -> np.ndarray:
        """Return 2x2 readout assignment matrix M where M[meas, prep] = P(meas | prep)."""
        return np.array(
            [
                [1.0 - self.readout_p0_to_1, self.readout_p1_to_0],
                [self.readout_p0_to_1, 1.0 - self.readout_p1_to_0],
            ],
            dtype=np.float64,
        )

    def readout_assignment_matrix(self, num_qubits: int) -> np.ndarray:
        """Construct the 2^N x 2^N tensor-product readout confusion matrix."""
        m1 = self.single_qubit_confusion_matrix()
        m_full = np.array([[1.0]], dtype=np.float64)
        for _ in range(num_qubits):
            m_full = np.kron(m_full, m1)
        return m_full

    def apply_circuit_noise_to_state(
        self,
        psi: np.ndarray,
        num_qubits: int,
        num_2q_gates: int,
        scale_factor: float = 1.0,
    ) -> np.ndarray:
        """Apply scaled biased-dephasing + 2Q depolarizing Kraus channel to state |psi>.

        Used for population/sampling simulations (such as SQD) and ZNE folding.
        """
        rho = np.outer(psi, psi.conj())
        if scale_factor <= 0.0:
            return rho

        pz = min(0.45, self.p_z_1q * scale_factor)
        px = min(0.15, self.p_x_1q * scale_factor)
        py = min(0.15, self.p_y_1q * scale_factor)

        for q in range(num_qubits):
            p_id = max(0.0, 1.0 - (px + py + pz))
            new_rho = p_id * rho
            for axis, prob in (("X", px), ("Y", py), ("Z", pz)):
                if prob > 0.0:
                    chars = ["I"] * num_qubits
                    chars[q] = axis
                    op = pauli_string_to_matrix("".join(chars))
                    new_rho += prob * (op @ rho @ op.conj().T)
            rho = new_rho

        if num_2q_gates > 0 and self.p_2q_depolarizing > 0.0:
            eff_gates = num_2q_gates * scale_factor
            survival = (1.0 - self.p_2q_depolarizing) ** eff_gates
            dim = 2**num_qubits
            rho = survival * rho + (1.0 - survival) * (np.eye(dim, dtype=np.complex128) / dim)

        tr = np.trace(rho).real
        if tr > 0:
            rho = rho / tr
        return rho

    def damp_hadamard_overlap(
        self,
        ideal_overlap: complex,
        num_qubits: int,
        num_2q_gates: int,
        scale_factor: float = 1.0,
    ) -> complex:
        """Evaluate off-diagonal Hadamard-test coherence Tr(E(|U psi0><psi0|)) under noise.

        In a controlled-U Hadamard test, biased Z-dephasing on the ancilla and system
        qubits plus two-qubit depolarizing errors contract the interferometric visibility
        by gamma(lambda) = exp(-Gamma_eff * lambda), enabling exact Richardson ZNE recovery.
        """
        if scale_factor <= 0.0:
            return ideal_overlap
        gamma_1q = num_qubits * (self.p_z_1q + self.p_x_1q + self.p_y_1q)
        gamma_2q = num_2q_gates * self.p_2q_depolarizing
        visibility = float(np.exp(-(gamma_1q + gamma_2q) * scale_factor))
        return visibility * ideal_overlap
