"""Reproducible benchmark suite comparing QKD, ZNE+SVD QKD, and SQD on spin chains."""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from krylov_sqd_spin.hamiltonians import HeisenbergChain
from krylov_sqd_spin.mitigation import ZeroNoiseExtrapolator
from krylov_sqd_spin.noise import SiliconSpinNoiseModel
from krylov_sqd_spin.qkd import QuantumKrylovSolver
from krylov_sqd_spin.sqd import SampleBasedQuantumDiagonalizer


def build_staggered_reference_state(num_qubits: int) -> np.ndarray:
    """Prepare staggered Neel-tilted state breaking reflection symmetry and spanning S_z sectors."""
    state = np.array([1.0], dtype=np.complex128)
    for idx in range(num_qubits):
        theta = (np.pi / 3.0) if (idx % 2 == 0) else (2.0 * np.pi / 3.0)
        single = np.array([np.cos(theta / 2.0), np.sin(theta / 2.0)], dtype=np.complex128)
        state = np.kron(state, single)
    return state


def run_benchmark(output_plot: str | Path = "benchmarks/qkd_sqd_zne_benchmark.png") -> dict[str, float]:
    """Run end-to-end 4-qubit Heisenberg spin-chain benchmark and save comparison plot."""
    chain = HeisenbergChain(num_qubits=4, jx=1.0, jy=1.0, jz=1.0, b_field=0.5)
    exact_e0, _ = chain.exact_ground_state()

    psi0 = build_staggered_reference_state(num_qubits=4)
    krylov_times = np.linspace(0.0, 2.0, 8)

    noise = SiliconSpinNoiseModel(
        p_z_1q=0.002,
        bias_eta=25.0,
        p_2q_depolarizing=0.003,
        readout_p0_to_1=0.03,
        readout_p1_to_0=0.05,
    )

    # 1. Exact Classical Krylov
    qkd_exact = QuantumKrylovSolver(chain, trotter_steps=10, svd_threshold=1e-8).run_exact_classical(
        psi0, krylov_times
    )

    # 2. Unmitigated Noisy QKD (loose SVD threshold, no readout/ZNE mitigation)
    qkd_raw = QuantumKrylovSolver(chain, trotter_steps=6, svd_threshold=1e-4).run_quantum_krylov(
        psi0,
        krylov_times,
        shots=8192,
        noise_model=noise,
        mitigate_readout=False,
        zne=None,
        seed=42,
    )

    # 3. Noise-Resilient QKD (Readout Inversion + Richardson ZNE + SVD Thresholding)
    qkd_mitigated = QuantumKrylovSolver(chain, trotter_steps=6, svd_threshold=3e-2).run_quantum_krylov(
        psi0,
        krylov_times,
        shots=8192,
        noise_model=noise,
        mitigate_readout=True,
        zne=ZeroNoiseExtrapolator(scale_factors=(1.0, 3.0)),
        seed=42,
    )

    # 4. Sample-Based Quantum Diagonalization (SQD) across subspace dimensions K
    sqd_solver = SampleBasedQuantumDiagonalizer(chain, anneal_steps=14, total_anneal_time=4.5)
    k_values = [2, 4, 6, 8, 12, 16]
    sqd_energies = [
        sqd_solver.run(
            subspace_k=k,
            shots=8192,
            noise_model=noise,
            mitigate_readout=True,
            seed=42,
        ).ground_energy
        for k in k_values
    ]

    # Plot benchmark comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.5), dpi=150)

    methods = [
        "Exact Diag.",
        "Classical QKD",
        "Raw Noisy QKD",
        "Mitigated QKD\n(ZNE+RO+SVD)",
        "SQD (K=8)",
    ]
    energies = [
        exact_e0,
        qkd_exact.ground_energy,
        qkd_raw.ground_energy,
        qkd_mitigated.ground_energy,
        sqd_energies[3],
    ]
    colors = ["#1f2937", "#2563eb", "#dc2626", "#059669", "#d97706"]
    bars = ax1.bar(methods, energies, color=colors, width=0.56)
    ax1.axhline(exact_e0, color="#1f2937", linestyle="--", linewidth=1.1, label="Exact E0")
    ax1.set_ylabel("Ground State Energy (J)")
    ax1.set_title("4-Qubit Heisenberg Ground Energy Estimation")
    ax1.tick_params(axis="x", labelsize=8.5)
    ax1.grid(axis="y", alpha=0.3)
    for bar, val in zip(bars, energies):
        y_pos = val + 0.12 if val >= 0 else val - 0.15
        va = "bottom" if val >= 0 else "top"
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            y_pos,
            f"{val:.3f}",
            ha="center",
            va=va,
            fontsize=8,
            fontweight="bold",
            color="#111827",
        )
    y_min = min(energies) - 1.2
    y_max = max(0.5, max(energies) + 0.8)
    ax1.set_ylim(y_min, y_max)

    ax2.plot(k_values, sqd_energies, marker="o", color="#d97706", linewidth=2.0, label="Noisy SQD + RO Mitig.")
    ax2.axhline(exact_e0, color="#1f2937", linestyle="--", linewidth=1.2, label=f"Exact E0 ({exact_e0:.4f})")
    ax2.axhline(
        qkd_mitigated.ground_energy,
        color="#059669",
        linestyle="-.",
        linewidth=1.4,
        label=f"Mitigated QKD ({qkd_mitigated.ground_energy:.4f})",
    )
    ax2.set_xlabel("Sampled Subspace Dimension K")
    ax2.set_ylabel("Ground State Energy (J)")
    ax2.set_title("SQD Variational Convergence vs. Subspace Size K")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8.5)

    plt.tight_layout()
    out_path = Path(output_plot)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path)
    plt.close(fig)

    summary = {
        "exact_e0": exact_e0,
        "classical_qkd_e0": qkd_exact.ground_energy,
        "raw_noisy_qkd_e0": qkd_raw.ground_energy,
        "mitigated_qkd_e0": qkd_mitigated.ground_energy,
        "sqd_k8_e0": sqd_energies[3],
        "raw_qkd_abs_err": abs(qkd_raw.ground_energy - exact_e0),
        "mitigated_qkd_abs_err": abs(qkd_mitigated.ground_energy - exact_e0),
        "sqd_k8_abs_err": abs(sqd_energies[3] - exact_e0),
    }
    return summary


if __name__ == "__main__":
    results = run_benchmark()
    for k, v in results.items():
        print(f"{k}: {v:.6f}")
