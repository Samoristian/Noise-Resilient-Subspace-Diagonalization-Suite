"""Spin-chain and Pauli Hamiltonian builders for subspace diagonalization."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

_PAULIS: dict[str, np.ndarray] = {
    "I": np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.complex128),
    "X": np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
    "Y": np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128),
    "Z": np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
}


def pauli_string_to_matrix(pauli_str: str) -> np.ndarray:
    """Convert a Pauli string (left-to-right qubit order q_0 ... q_{n-1}) to a matrix.

    Examples
    --------
    >>> mat = pauli_string_to_matrix("XZ")
    >>> mat.shape
    (4, 4)
    >>> bool(np.allclose(mat @ mat.conj().T, np.eye(4)))
    True
    """
    if not pauli_str:
        raise ValueError("pauli_str must be non-empty.")
    op = np.array([[1.0]], dtype=np.complex128)
    for ch in pauli_str:
        if ch not in _PAULIS:
            raise ValueError(f"Unsupported Pauli character '{ch}'. Expected I, X, Y, or Z.")
        op = np.kron(op, _PAULIS[ch])
    return op


@dataclass(frozen=True)
class PauliTerm:
    """Weighted multi-qubit Pauli string term."""

    pauli_str: str
    coeff: float

    @property
    def num_qubits(self) -> int:
        return len(self.pauli_str)


@dataclass(frozen=True)
class HeisenbergChain:
    """1D anisotropic XXZ Heisenberg spin chain with transverse/longitudinal field.

    H = sum_{i=0}^{N-2} (Jx X_i X_{i+1} + Jy Y_i Y_{i+1} + Jz Z_i Z_{i+1})
        + B * sum_{i=0}^{N-1} Z_i
    """

    num_qubits: int
    jx: float = 1.0
    jy: float = 1.0
    jz: float = 1.0
    b_field: float = 0.5
    periodic: bool = False

    def __post_init__(self) -> None:
        if self.num_qubits < 2:
            raise ValueError("num_qubits must be >= 2.")

    def pauli_terms(self) -> list[PauliTerm]:
        """Return the Hamiltonian decomposed into weighted Pauli strings."""
        terms: list[PauliTerm] = []
        num_bonds = self.num_qubits if self.periodic else self.num_qubits - 1
        for i in range(num_bonds):
            j = (i + 1) % self.num_qubits
            for axis, coupling in (("X", self.jx), ("Y", self.jy), ("Z", self.jz)):
                if abs(coupling) > 0.0:
                    chars = ["I"] * self.num_qubits
                    chars[i] = axis
                    chars[j] = axis
                    terms.append(PauliTerm("".join(chars), float(coupling)))

        if abs(self.b_field) > 0.0:
            for i in range(self.num_qubits):
                chars = ["I"] * self.num_qubits
                chars[i] = "Z"
                terms.append(PauliTerm("".join(chars), float(self.b_field)))
        return terms

    def to_matrix(self) -> np.ndarray:
        """Assemble the dense 2^N x 2^N Hermitian Hamiltonian matrix."""
        dim = 2**self.num_qubits
        h_mat = np.zeros((dim, dim), dtype=np.complex128)
        for term in self.pauli_terms():
            h_mat += term.coeff * pauli_string_to_matrix(term.pauli_str)
        return h_mat

    def exact_ground_state(self) -> tuple[float, np.ndarray]:
        """Compute exact ground-state energy and eigenvector via eigvalsh/eigh."""
        evals, evecs = np.linalg.eigh(self.to_matrix())
        return float(evals[0]), evecs[:, 0]


@dataclass(frozen=True)
class IsingChain:
    """1D Transverse-Field Ising Model (TFIM) used in SQD & digitized annealing.

    H = sum_{i=0}^{N-2} J * Z_i Z_{i+1} + hx * sum_{i=0}^{N-1} X_i
    """

    num_qubits: int
    j_coupling: float = 1.0
    hx_field: float = 0.5

    def __post_init__(self) -> None:
        if self.num_qubits < 2:
            raise ValueError("num_qubits must be >= 2.")

    def pauli_terms(self) -> list[PauliTerm]:
        terms: list[PauliTerm] = []
        if abs(self.j_coupling) > 0.0:
            for i in range(self.num_qubits - 1):
                chars = ["I"] * self.num_qubits
                chars[i] = "Z"
                chars[i + 1] = "Z"
                terms.append(PauliTerm("".join(chars), float(self.j_coupling)))
        if abs(self.hx_field) > 0.0:
            for i in range(self.num_qubits):
                chars = ["I"] * self.num_qubits
                chars[i] = "X"
                terms.append(PauliTerm("".join(chars), float(self.hx_field)))
        return terms

    def to_matrix(self) -> np.ndarray:
        dim = 2**self.num_qubits
        h_mat = np.zeros((dim, dim), dtype=np.complex128)
        for term in self.pauli_terms():
            h_mat += term.coeff * pauli_string_to_matrix(term.pauli_str)
        return h_mat

    def exact_ground_state(self) -> tuple[float, np.ndarray]:
        evals, evecs = np.linalg.eigh(self.to_matrix())
        return float(evals[0]), evecs[:, 0]
