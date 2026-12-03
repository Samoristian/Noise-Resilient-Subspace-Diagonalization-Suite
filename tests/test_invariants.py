"""Unit tests and doctest runner for physical and algorithmic invariants."""

from __future__ import annotations

import doctest
import unittest
import numpy as np
from scipy.linalg import expm

import krylov_sqd_spin.hamiltonians as ham_mod
import krylov_sqd_spin.mitigation as mit_mod
from krylov_sqd_spin.benchmarks import build_staggered_reference_state
from krylov_sqd_spin.hamiltonians import HeisenbergChain, IsingChain
from krylov_sqd_spin.mitigation import ReadoutMitigator, ZeroNoiseExtrapolator
from krylov_sqd_spin.noise import SiliconSpinNoiseModel
from krylov_sqd_spin.qkd import QuantumKrylovSolver
from krylov_sqd_spin.sqd import SampleBasedQuantumDiagonalizer
from krylov_sqd_spin.trotter import trotter_evolution_operator


class TestQuantumInvariants(unittest.TestCase):
    """Verify mathematical and physical invariants across all solver layers."""

    def test_hamiltonian_hermiticity_and_spectrum(self) -> None:
        chain = HeisenbergChain(num_qubits=4, jx=1.0, jy=1.0, jz=1.0, b_field=0.5)
        h_mat = chain.to_matrix()
        self.assertTrue(np.allclose(h_mat, h_mat.conj().T, atol=1e-12))
        e0, psi0 = chain.exact_ground_state()
        residual = np.linalg.norm(h_mat @ psi0 - e0 * psi0)
        self.assertLess(residual, 1e-12)

    def test_trotter_unitarity_and_second_order_convergence(self) -> None:
        chain = HeisenbergChain(num_qubits=3, jx=0.8, jy=1.1, jz=0.5, b_field=0.3)
        terms = chain.pauli_terms()
        h_mat = chain.to_matrix()
        u_exact = expm(-1.0j * h_mat * 0.5)

        u_coarse = trotter_evolution_operator(terms, total_time=0.5, steps=2, order=2)
        u_fine = trotter_evolution_operator(terms, total_time=0.5, steps=16, order=2)

        # Unitarity invariant: U^dagger U = I
        self.assertTrue(np.allclose(u_fine.conj().T @ u_fine, np.eye(8), atol=1e-12))

        err_coarse = np.linalg.norm(u_coarse - u_exact)
        err_fine = np.linalg.norm(u_fine - u_exact)
        self.assertLess(err_fine, err_coarse / 10.0)

    def test_readout_assignment_matrix_inversion(self) -> None:
        noise = SiliconSpinNoiseModel(readout_p0_to_1=0.10, readout_p1_to_0=0.05)
        m_ideal = noise.readout_assignment_matrix(num_qubits=2)
        mitigator = ReadoutMitigator(m_ideal)

        true_probs = np.array([0.5, 0.0, 0.0, 0.5])
        noisy_probs = m_ideal @ true_probs
        recovered = mitigator.mitigate_probabilities(noisy_probs)
        self.assertTrue(np.allclose(recovered, true_probs, atol=1e-10))

    def test_zne_reduces_biased_spin_noise_error(self) -> None:
        chain = HeisenbergChain(num_qubits=3, jx=1.0, jy=1.0, jz=1.0, b_field=0.5)
        psi0 = build_staggered_reference_state(num_qubits=3)
        times = np.linspace(0.0, 2.8, 10)
        exact_e0, _ = chain.exact_ground_state()

        noise = SiliconSpinNoiseModel(
            p_z_1q=0.003,
            bias_eta=25.0,
            p_2q_depolarizing=0.005,
            readout_p0_to_1=0.03,
            readout_p1_to_0=0.04,
        )

        # Noiseless Trotterized QKD with SVD regularization
        res_clean = QuantumKrylovSolver(chain, trotter_steps=12, svd_threshold=1e-3).run_quantum_krylov(
            psi0, times, shots=None, noise_model=None
        )
        self.assertAlmostEqual(res_clean.ground_energy, exact_e0, delta=0.05)

        # Unmitigated vs ZNE + Readout + SVD mitigated QKD
        res_noisy = QuantumKrylovSolver(chain, trotter_steps=6, svd_threshold=1e-4).run_quantum_krylov(
            psi0, times, shots=None, noise_model=noise, mitigate_readout=False, zne=None
        )
        res_mit = QuantumKrylovSolver(chain, trotter_steps=6, svd_threshold=2e-2).run_quantum_krylov(
            psi0,
            times,
            shots=None,
            noise_model=noise,
            mitigate_readout=True,
            zne=ZeroNoiseExtrapolator((1.0, 3.0)),
        )
        self.assertLess(abs(res_mit.ground_energy - exact_e0), abs(res_noisy.ground_energy - exact_e0))

    def test_sqd_variational_upper_bound_and_monotonicity(self) -> None:
        ising = IsingChain(num_qubits=4, j_coupling=1.0, hx_field=0.6)
        exact_e0, _ = ising.exact_ground_state()
        sqd = SampleBasedQuantumDiagonalizer(ising, anneal_steps=10, total_anneal_time=3.5)

        res_small = sqd.diagonalize_subspace([0, 3, 5, 10])
        res_large = sqd.diagonalize_subspace([0, 3, 5, 6, 9, 10, 12, 15])

        # Variational principle: projected ground energy >= exact ground energy
        self.assertGreaterEqual(res_small.ground_energy, exact_e0 - 1e-12)
        self.assertGreaterEqual(res_large.ground_energy, exact_e0 - 1e-12)
        # Nested subspace monotonicity
        self.assertLessEqual(res_large.ground_energy, res_small.ground_energy + 1e-12)


def load_tests(loader: unittest.TestLoader, tests: unittest.TestSuite, ignore: str) -> unittest.TestSuite:
    """Integrate doctests into standard unittest/pytest discovery."""
    tests.addTests(doctest.DocTestSuite(ham_mod))
    tests.addTests(doctest.DocTestSuite(mit_mod))
    return tests


if __name__ == "__main__":
    unittest.main(verbosity=2)
