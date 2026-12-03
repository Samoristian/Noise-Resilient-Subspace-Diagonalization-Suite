"""Lie-Trotter-Suzuki product formula operators and ZNE unitary folding."""

from __future__ import annotations

import numpy as np
from krylov_sqd_spin.hamiltonians import PauliTerm, pauli_string_to_matrix


def _pauli_rotation_matrix(term: PauliTerm, angle: float) -> np.ndarray:
    """Compute exact matrix exp(-i * angle * P) = cos(angle)*I - i*sin(angle)*P."""
    p_mat = pauli_string_to_matrix(term.pauli_str)
    eye = np.eye(p_mat.shape[0], dtype=np.complex128)
    return np.cos(angle) * eye - 1.0j * np.sin(angle) * p_mat


def trotter_step_operator(
    terms: list[PauliTerm],
    dt: float,
    order: int = 2,
) -> np.ndarray:
    """Construct a single Trotter-Suzuki time-evolution slice exp(-i H dt).

    Parameters
    ----------
    terms : list[PauliTerm]
        Hamiltonian terms.
    dt : float
        Step duration.
    order : int, default=2
        1 for first-order Lie-Trotter, 2 for symmetric second-order Suzuki-Trotter.
    """
    if not terms:
        raise ValueError("terms must be non-empty.")
    dim = 2 ** terms[0].num_qubits
    u_step = np.eye(dim, dtype=np.complex128)

    if order == 1:
        for term in terms:
            u_step = _pauli_rotation_matrix(term, term.coeff * dt) @ u_step
    elif order == 2:
        # Forward half-step
        for term in terms:
            u_step = _pauli_rotation_matrix(term, 0.5 * term.coeff * dt) @ u_step
        # Reverse half-step
        for term in reversed(terms):
            u_step = _pauli_rotation_matrix(term, 0.5 * term.coeff * dt) @ u_step
    else:
        raise ValueError("Supported Trotter orders are 1 and 2.")
    return u_step


def trotter_evolution_operator(
    terms: list[PauliTerm],
    total_time: float,
    steps: int = 8,
    order: int = 2,
) -> np.ndarray:
    """Approximate U(t) = exp(-i H t) via `steps` Trotter-Suzuki slices."""
    if steps < 1:
        raise ValueError("steps must be >= 1.")
    if np.isclose(total_time, 0.0):
        dim = 2 ** terms[0].num_qubits
        return np.eye(dim, dtype=np.complex128)

    dt = total_time / steps
    u_slice = trotter_step_operator(terms, dt=dt, order=order)
    return np.linalg.matrix_power(u_slice, steps)


def two_qubit_gate_count(terms: list[PauliTerm], steps: int, order: int = 2) -> int:
    """Count native two-qubit entangling rotations in a Trotterized evolution circuit."""
    two_q_terms = sum(1 for t in terms if sum(1 for ch in t.pauli_str if ch != "I") >= 2)
    multiplier = 1 if order == 1 else 2
    return two_q_terms * multiplier * steps
