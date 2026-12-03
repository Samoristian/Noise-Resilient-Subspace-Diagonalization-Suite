"""Quantum Krylov Diagonalization (QKD) with Hadamard overlap tests and SVD thresholding."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.linalg import eigh, expm

from krylov_sqd_spin.hamiltonians import HeisenbergChain, IsingChain, pauli_string_to_matrix
from krylov_sqd_spin.mitigation import ReadoutMitigator, ZeroNoiseExtrapolator
from krylov_sqd_spin.noise import SiliconSpinNoiseModel
from krylov_sqd_spin.trotter import trotter_evolution_operator, two_qubit_gate_count


@dataclass(frozen=True)
class QKDResult:
    """Container for Quantum Krylov Diagonalization results and diagnostics."""

    ground_energy: float
    eigenvalues: np.ndarray
    subspace_h: np.ndarray
    subspace_s: np.ndarray
    retained_rank: int
    condition_number_s: float


class QuantumKrylovSolver:
    """Noise-resilient Quantum Krylov Subspace Diagonalization solver.

    Builds Krylov basis states |psi_k> = U(t_k) |psi_0>, estimates overlap
    S_{ij} = <psi_i | psi_j> and projected Hamiltonian H_{ij} = <psi_i | H | psi_j>
    via Hadamard tests (with optional Trotterization, spin noise, readout mitigation,
    and ZNE), and stabilizes the generalized eigenvalue problem H c = E S c via
    singular-value thresholding of the overlap matrix S.
    """

    def __init__(
        self,
        hamiltonian: HeisenbergChain | IsingChain,
        trotter_steps: int = 8,
        trotter_order: int = 2,
        svd_threshold: float = 1e-2,
    ) -> None:
        self.hamiltonian = hamiltonian
        self.trotter_steps = trotter_steps
        self.trotter_order = trotter_order
        self.svd_threshold = svd_threshold
        self._terms = hamiltonian.pauli_terms()

    @staticmethod
    def solve_generalized_eigenproblem(
        h_sub: np.ndarray,
        s_sub: np.ndarray,
        svd_threshold: float = 1e-2,
    ) -> tuple[float, np.ndarray, int, float]:
        """Solve H c = E S c with Hermitian symmetrization and SVD mode truncation.

        Under shot noise or decoherence, small eigenvalues of S blow up E = (c^H H c)/(c^H S c).
        Projecting onto eigenmodes of S with sigma_k > svd_threshold * max(sigma) eliminates
        spurious unphysical ground states.
        """
        h_herm = 0.5 * (h_sub + h_sub.conj().T)
        s_herm = 0.5 * (s_sub + s_sub.conj().T)

        s_evals, s_evecs = np.linalg.eigh(s_herm)
        max_s = float(np.max(s_evals))
        if max_s <= 0.0:
            raise RuntimeError("Overlap matrix S has no positive eigenvalues.")

        cutoff = svd_threshold * max_s
        keep_mask = s_evals > cutoff
        if not np.any(keep_mask):
            keep_mask[-1] = True

        v_keep = s_evecs[:, keep_mask]
        s_proj = v_keep.conj().T @ s_herm @ v_keep
        h_proj = v_keep.conj().T @ h_herm @ v_keep

        s_proj = 0.5 * (s_proj + s_proj.conj().T)
        h_proj = 0.5 * (h_proj + h_proj.conj().T)

        evals, _ = eigh(h_proj, s_proj)
        kept_s_evals = s_evals[keep_mask]
        cond_s = float(np.max(kept_s_evals) / np.min(kept_s_evals))
        return float(np.real(evals[0])), np.real(evals), int(np.sum(keep_mask)), cond_s

    def run_exact_classical(self, psi0: np.ndarray, times: np.ndarray) -> QKDResult:
        """Exact noiseless Krylov reference using matrix exponentiation."""
        h_mat = self.hamiltonian.to_matrix()
        k_size = len(times)
        states = [expm(-1.0j * h_mat * t) @ psi0 for t in times]

        s_mat = np.zeros((k_size, k_size), dtype=np.complex128)
        h_sub = np.zeros((k_size, k_size), dtype=np.complex128)
        for i in range(k_size):
            for j in range(k_size):
                s_mat[i, j] = np.vdot(states[i], states[j])
                h_sub[i, j] = np.vdot(states[i], h_mat @ states[j])

        e0, evals, rank, cond_s = self.solve_generalized_eigenproblem(
            h_sub, s_mat, svd_threshold=1e-10
        )
        return QKDResult(
            ground_energy=e0,
            eigenvalues=evals,
            subspace_h=h_sub,
            subspace_s=s_mat,
            retained_rank=rank,
            condition_number_s=cond_s,
        )

    def _hadamard_test_expectation(
        self,
        psi0: np.ndarray,
        unitary_op: np.ndarray,
        num_2q_gates: int,
        shots: int | None,
        noise_model: SiliconSpinNoiseModel | None,
        readout_mitigator: ReadoutMitigator | None,
        zne: ZeroNoiseExtrapolator | None,
        rng: np.random.Generator,
    ) -> complex:
        """Estimate <psi0 | unitary_op | psi0> via Real & Imag Hadamard tests."""
        n_qubits = self.hamiltonian.num_qubits
        ideal_overlap = complex(np.vdot(psi0, unitary_op @ psi0))

        scale_factors = zne.scale_factors if (zne is not None and noise_model is not None) else (1.0,)
        re_estimates: list[float] = []
        im_estimates: list[float] = []

        for scale in scale_factors:
            if noise_model is None:
                overlap = ideal_overlap
            else:
                overlap = noise_model.damp_hadamard_overlap(
                    ideal_overlap=ideal_overlap,
                    num_qubits=n_qubits,
                    num_2q_gates=num_2q_gates,
                    scale_factor=scale,
                )

            re_val = float(np.clip(np.real(overlap), -1.0, 1.0))
            im_val = float(np.clip(np.imag(overlap), -1.0, 1.0))

            for raw_val, target_list in ((re_val, re_estimates), (im_val, im_estimates)):
                p0 = 0.5 * (1.0 + raw_val)
                probs = np.array([p0, 1.0 - p0], dtype=np.float64)

                if noise_model is not None:
                    m_1q = noise_model.single_qubit_confusion_matrix()
                    probs = m_1q @ probs

                if shots is not None:
                    counts = rng.multinomial(shots, probs)
                    probs = counts / float(shots)

                if readout_mitigator is not None:
                    probs = readout_mitigator.mitigate_probabilities(probs, clip_to_simplex=True)

                est = 2.0 * float(probs[0]) - 1.0
                target_list.append(est)

        if zne is not None and len(scale_factors) > 1:
            final_re = zne.extrapolate(re_estimates)
            final_im = zne.extrapolate(im_estimates)
        else:
            final_re = re_estimates[0]
            final_im = im_estimates[0]

        return complex(final_re, final_im)

    def run_quantum_krylov(
        self,
        psi0: np.ndarray,
        times: np.ndarray,
        shots: int | None = 8192,
        noise_model: SiliconSpinNoiseModel | None = None,
        mitigate_readout: bool = True,
        zne: ZeroNoiseExtrapolator | None = None,
        seed: int = 42,
    ) -> QKDResult:
        """Execute Trotterized Quantum Krylov Diagonalization with optional noise & mitigation."""
        rng = np.random.default_rng(seed)
        k_size = len(times)
        s_mat = np.eye(k_size, dtype=np.complex128)
        h_sub = np.zeros((k_size, k_size), dtype=np.complex128)

        readout_mitigator: ReadoutMitigator | None = None
        if noise_model is not None and mitigate_readout:
            readout_mitigator = ReadoutMitigator.from_calibration_samples(
                noise_model.single_qubit_confusion_matrix(),
                shots_per_state=shots or 16384,
                rng=rng,
            )

        num_2q = two_qubit_gate_count(
            self._terms, steps=self.trotter_steps, order=self.trotter_order
        )
        pauli_mats = [(term.coeff, pauli_string_to_matrix(term.pauli_str)) for term in self._terms]

        for i in range(k_size):
            for j in range(i, k_size):
                dt = float(times[j] - times[i])
                u_dt = trotter_evolution_operator(
                    self._terms,
                    total_time=dt,
                    steps=self.trotter_steps,
                    order=self.trotter_order,
                )

                if i != j:
                    s_ij = self._hadamard_test_expectation(
                        psi0=psi0,
                        unitary_op=u_dt,
                        num_2q_gates=num_2q,
                        shots=shots,
                        noise_model=noise_model,
                        readout_mitigator=readout_mitigator,
                        zne=zne,
                        rng=rng,
                    )
                    s_mat[i, j] = s_ij
                    s_mat[j, i] = np.conj(s_ij)

                h_ij = 0.0j
                for coeff, p_mat in pauli_mats:
                    term_est = self._hadamard_test_expectation(
                        psi0=psi0,
                        unitary_op=p_mat @ u_dt,
                        num_2q_gates=num_2q,
                        shots=shots,
                        noise_model=noise_model,
                        readout_mitigator=readout_mitigator,
                        zne=zne,
                        rng=rng,
                    )
                    h_ij += coeff * term_est

                h_sub[i, j] = h_ij
                h_sub[j, i] = np.conj(h_ij)

        e0, evals, rank, cond_s = self.solve_generalized_eigenproblem(
            h_sub, s_mat, svd_threshold=self.svd_threshold
        )
        return QKDResult(
            ground_energy=e0,
            eigenvalues=evals,
            subspace_h=h_sub,
            subspace_s=s_mat,
            retained_rank=rank,
            condition_number_s=cond_s,
        )
