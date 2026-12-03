"""
krylov-sqd-spin: Noise-Resilient Subspace Diagonalization Suite.

Combines Trotterized Quantum Krylov Diagonalization (QKD) with SVD eigenvalue
thresholding, Sample-Based Quantum Diagonalization (SQD), Readout Assignment
Matrix Inversion, and Zero-Noise Extrapolation (ZNE) tailored for biased-noise
silicon spin-qubit processors.
"""

from krylov_sqd_spin.hamiltonians import HeisenbergChain, IsingChain, pauli_string_to_matrix
from krylov_sqd_spin.mitigation import ReadoutMitigator, ZeroNoiseExtrapolator
from krylov_sqd_spin.noise import SiliconSpinNoiseModel
from krylov_sqd_spin.qkd import QKDResult, QuantumKrylovSolver
from krylov_sqd_spin.sqd import SampleBasedQuantumDiagonalizer, SQDResult
from krylov_sqd_spin.trotter import trotter_evolution_operator

__all__ = [
    "HeisenbergChain",
    "IsingChain",
    "pauli_string_to_matrix",
    "SiliconSpinNoiseModel",
    "ReadoutMitigator",
    "ZeroNoiseExtrapolator",
    "QuantumKrylovSolver",
    "QKDResult",
    "SampleBasedQuantumDiagonalizer",
    "SQDResult",
    "trotter_evolution_operator",
]
__version__ = "0.1.0"
