"""Optional Qiskit & Qiskit-Aer bridge for hardware circuit export and transpilation."""

from __future__ import annotations

from typing import Any
from krylov_sqd_spin.hamiltonians import HeisenbergChain, IsingChain
from krylov_sqd_spin.noise import SiliconSpinNoiseModel


def _require_qiskit() -> tuple[Any, Any, Any]:
    try:
        from qiskit import QuantumCircuit
        from qiskit.quantum_info import SparsePauliOp
        from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error, pauli_error
    except ImportError as exc:
        raise ImportError(
            "Qiskit dependencies are not installed. Install with: "
            "pip install 'krylov-sqd-spin[qiskit]'"
        ) from exc
    return QuantumCircuit, SparsePauliOp, (NoiseModel, ReadoutError, depolarizing_error, pauli_error)


def to_sparse_pauli_op(hamiltonian: HeisenbergChain | IsingChain) -> Any:
    """Convert a spin chain Hamiltonian into a Qiskit SparsePauliOp (little-endian)."""
    _, SparsePauliOp, _ = _require_qiskit()
    # Reverse bit order to match Qiskit's little-endian convention q_{n-1}...q_0
    pauli_list = [(term.pauli_str[::-1], term.coeff) for term in hamiltonian.pauli_terms()]
    return SparsePauliOp.from_list(pauli_list)


def build_trotter_hadamard_circuit(
    hamiltonian: HeisenbergChain | IsingChain,
    dt: float,
    steps: int = 4,
    fold_factor: int = 1,
    measure_imaginary: bool = False,
) -> Any:
    """Build a Qiskit QuantumCircuit for the Trotterized Hadamard overlap test.

    Supports odd unitary gate folding `fold_factor` in {1, 3, 5, ...} for ZNE.
    """
    if fold_factor < 1 or fold_factor % 2 == 0:
        raise ValueError("fold_factor must be an odd integer >= 1.")

    QuantumCircuit, _, _ = _require_qiskit()
    n = hamiltonian.num_qubits
    qc = QuantumCircuit(n + 1, 1)
    qc.h(0)

    def append_trotter_block(circuit: Any, sign: float) -> None:
        slice_dt = sign * dt / steps
        for _ in range(steps):
            for term in hamiltonian.pauli_terms():
                active = [(idx, ch) for idx, ch in enumerate(term.pauli_str) if ch != "I"]
                angle = 2.0 * term.coeff * slice_dt
                if len(active) == 1:
                    q, axis = active[0]
                    if axis == "Z":
                        circuit.crz(angle, 0, q + 1)
                    elif axis == "X":
                        circuit.crx(angle, 0, q + 1)
                elif len(active) == 2:
                    (q1, axis1), (q2, _) = active
                    if axis1 == "X":
                        circuit.h([q1 + 1, q2 + 1])
                    elif axis1 == "Y":
                        circuit.rx(1.5707963267948966, [q1 + 1, q2 + 1])
                    circuit.cx(q1 + 1, q2 + 1)
                    circuit.crz(angle, 0, q2 + 1)
                    circuit.cx(q1 + 1, q2 + 1)
                    if axis1 == "X":
                        circuit.h([q1 + 1, q2 + 1])
                    elif axis1 == "Y":
                        circuit.rx(-1.5707963267948966, [q1 + 1, q2 + 1])

    # Unitary folding: U (U^dagger U)^k where fold_factor = 2k + 1
    append_trotter_block(qc, sign=1.0)
    for _ in range((fold_factor - 1) // 2):
        append_trotter_block(qc, sign=-1.0)
        append_trotter_block(qc, sign=1.0)

    if measure_imaginary:
        qc.sdg(0)
    qc.h(0)
    qc.measure(0, 0)
    return qc


def to_aer_noise_model(spin_noise: SiliconSpinNoiseModel) -> Any:
    """Export SiliconSpinNoiseModel to a Qiskit Aer NoiseModel."""
    _, _, (NoiseModel, ReadoutError, depolarizing_error, pauli_error) = _require_qiskit()
    nm = NoiseModel()
    p_id = max(0.0, 1.0 - (spin_noise.p_x_1q + spin_noise.p_y_1q + spin_noise.p_z_1q))
    err_1q = pauli_error(
        [
            ("I", p_id),
            ("X", spin_noise.p_x_1q),
            ("Y", spin_noise.p_y_1q),
            ("Z", spin_noise.p_z_1q),
        ]
    )
    err_2q = depolarizing_error(spin_noise.p_2q_depolarizing, 2)
    ro_err = ReadoutError(spin_noise.single_qubit_confusion_matrix().T.tolist())

    nm.add_all_qubit_quantum_error(err_1q, ["rx", "ry", "rz", "h", "s", "sdg"])
    nm.add_all_qubit_quantum_error(err_2q, ["cx", "crz", "crx"])
    nm.add_all_qubit_readout_error(ro_err)
    return nm
