"""Sample-Based Quantum Diagonalization (SQD) via digitized adiabatic state preparation."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from krylov_sqd_spin.hamiltonians import HeisenbergChain, IsingChain
from krylov_sqd_spin.mitigation import ReadoutMitigator
from krylov_sqd_spin.noise import SiliconSpinNoiseModel
from krylov_sqd_spin.trotter import trotter_step_operator, two_qubit_gate_count


@dataclass(frozen=True)
class SQDResult:
    """Container for Sample-Based Quantum Diagonalization results."""

    ground_energy: float
    subspace_dimension: int
    sampled_bitstrings: list[str]
    ground_state_subspace: np.ndarray


class SampleBasedQuantumDiagonalizer:
    """Sample-Based Quantum Diagonalization (SQD) solver.

    Prepares a candidate quantum state via a digitized adiabatic annealing ramp
    from a transverse-field driver H_0 = -sum_i X_i to the target spin Hamiltonian H,
    samples computational-basis configurations (with optional readout confusion matrix
    mitigation), and projects H onto the top-K sampled bitstrings to obtain a
    variational ground-state upper bound E_SQD >= E_0.
    """

    def __init__(
        self,
        hamiltonian: HeisenbergChain | IsingChain,
        anneal_steps: int = 12,
        total_anneal_time: float = 4.0,
    ) -> None:
        self.hamiltonian = hamiltonian
        self.anneal_steps = anneal_steps
        self.total_anneal_time = total_anneal_time

    def prepare_adiabatic_state(self) -> np.ndarray:
        """Evolve |+>^{\otimes N} under s(t) = sin^2(pi * t / (2 T)) schedule."""
        n = self.hamiltonian.num_qubits
        dim = 2**n
        psi = np.ones(dim, dtype=np.complex128) / np.sqrt(dim)

        driver = IsingChain(num_qubits=n, j_coupling=0.0, hx_field=-1.0)
        driver_terms = driver.pauli_terms()
        target_terms = self.hamiltonian.pauli_terms()

        dt = self.total_anneal_time / self.anneal_steps
        for step in range(self.anneal_steps):
            frac = (step + 0.5) / self.anneal_steps
            s = float(np.sin(0.5 * np.pi * frac) ** 2)
            u_drv = trotter_step_operator(driver_terms, dt=(1.0 - s) * dt, order=1)
            u_tgt = trotter_step_operator(target_terms, dt=s * dt, order=2)
            psi = u_tgt @ (u_drv @ psi)
        return psi

    def diagonalize_subspace(self, basis_indices: list[int] | np.ndarray) -> SQDResult:
        """Project target Hamiltonian onto unique computational basis indices and solve."""
        unique_idx = sorted(set(int(idx) for idx in basis_indices))
        if not unique_idx:
            raise ValueError("basis_indices must contain at least one basis index.")

        h_full = self.hamiltonian.to_matrix()
        h_proj = h_full[np.ix_(unique_idx, unique_idx)]
        h_proj = 0.5 * (h_proj + h_proj.conj().T)

        evals, evecs = np.linalg.eigh(h_proj)
        n = self.hamiltonian.num_qubits
        bitstrings = [format(idx, f"0{n}b") for idx in unique_idx]
        return SQDResult(
            ground_energy=float(np.real(evals[0])),
            subspace_dimension=len(unique_idx),
            sampled_bitstrings=bitstrings,
            ground_state_subspace=evecs[:, 0],
        )

    def run(
        self,
        subspace_k: int = 8,
        shots: int = 8192,
        noise_model: SiliconSpinNoiseModel | None = None,
        mitigate_readout: bool = True,
        seed: int = 42,
    ) -> SQDResult:
        """Sample bitstrings from adiabatic state and diagonalize top-K subspace."""
        rng = np.random.default_rng(seed)
        n = self.hamiltonian.num_qubits
        dim = 2**n
        if not (1 <= subspace_k <= dim):
            raise ValueError(f"subspace_k must be in [1, {dim}].")

        psi = self.prepare_adiabatic_state()
        if noise_model is None:
            probs = np.abs(psi) ** 2
        else:
            num_2q = two_qubit_gate_count(
                self.hamiltonian.pauli_terms(), steps=self.anneal_steps, order=2
            )
            rho = noise_model.apply_circuit_noise_to_state(
                psi, num_qubits=n, num_2q_gates=num_2q, scale_factor=1.0
            )
            ideal_probs = np.real(np.diag(rho))
            m_full = noise_model.readout_assignment_matrix(n)
            probs = m_full @ ideal_probs

        probs = np.maximum(probs, 0.0)
        probs = probs / np.sum(probs)

        counts = rng.multinomial(shots, probs)
        emp_probs = counts / float(shots)

        if noise_model is not None and mitigate_readout:
            mitigator = ReadoutMitigator.from_calibration_samples(
                noise_model.readout_assignment_matrix(n),
                shots_per_state=max(2048, shots // 2),
                rng=rng,
            )
            emp_probs = mitigator.mitigate_probabilities(emp_probs, clip_to_simplex=True)

        top_indices = np.argsort(emp_probs)[::-1][:subspace_k]
        return self.diagonalize_subspace(top_indices.tolist())
