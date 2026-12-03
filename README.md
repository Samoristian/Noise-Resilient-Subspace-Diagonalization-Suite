# `krylov-sqd-spin`

**Noise-Resilient Quantum Subspace Diagonalization Suite (`QKD` + `SQD` + `ZNE` + `Readout Matrix Inversion`) for Biased-Noise Silicon Spin-Qubit Processors**

[![CI](https://img.shields.io/badge/CI-unittest%20%26%20doctest-brightgreen)](#testing--verification)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](pyproject.toml)

`krylov-sqd-spin` is a modular, hardware-aware quantum algorithms and error-mitigation framework built for near-term **silicon quantum-dot spin-qubit architectures**. It unifies Trotterized **Quantum Krylov Diagonalization (QKD)**, **Sample-Based Quantum Diagonalization (SQD)**, **Readout Confusion Matrix Inversion ($M^{-1}$)**, **Richardson Zero-Noise Extrapolation (ZNE)**, and **SVD Eigenvalue Thresholding** into a zero-bloat NumPy/SciPy solver with an optional Qiskit/Aer circuit adapter.

---

## Why Subspace Diagonalization for Silicon Spin Qubits?

Variational algorithms such as VQE suffer from barren plateaus and high classical-quantum round-trip latency. Subspace diagonalization methods shift the burden onto linear algebra while keeping quantum circuits shallow:

1. **Quantum Krylov Diagonalization (QKD):** Evolves a reference state $|\psi_0\rangle$ under a Trotterized spin Hamiltonian $U(t_k) \approx e^{-i H t_k}$, estimates overlap $S_{ij} = \langle \psi_i | \psi_j \rangle$ and Hamiltonian $H_{ij} = \langle \psi_i | H | \psi_j \rangle$ entries via Hadamard tests, and solves the generalized eigenvalue problem $H \mathbf{c} = E S \mathbf{c}$.
2. **SVD Eigenvalue Thresholding:** Under shot noise and biased $T_2^*$ dephasing, small singular values of the Gram overlap matrix $S$ amplify statistical noise. Projecting onto eigenmodes with $\sigma_k > \epsilon \max(\Sigma)$ restores numerical stability.
3. **Sample-Based Quantum Diagonalization (SQD):** Prepares candidate states via digitized adiabatic annealing, mitigates readout bit-flip bias via simplex-projected $M^{-1}$, and projects $H$ onto the top-$K$ sampled bitstrings to guarantee a variational ground-state upper bound $E_{\text{SQD}}(K) \ge E_0$.

---

## Repository Architecture

```text
krylov-sqd-spin/
├── pyproject.toml                       # Package metadata & optional [qiskit] extras
├── README.md                            # Architecture, math formulation, and benchmarks
├── SECURITY.md                          # Security & numerical stability reporting policy
├── .github/workflows/ci.yml             # Automated unit test, doctest, and benchmark CI
├── src/krylov_sqd_spin/
│   ├── __init__.py                      # Public package exports
│   ├── hamiltonians.py                  # XXZ Heisenberg & Transverse-Field Ising builders
│   ├── trotter.py                       # 1st/2nd-order Lie-Trotter-Suzuki operators & gate counts
│   ├── noise.py                         # Biased T2* dephasing, 2Q depolarizing & readout confusion
│   ├── mitigation.py                    # Simplex-projected M^-1 readout inversion & Richardson ZNE
│   ├── qkd.py                           # Hadamard-test QKD solver with SVD mode truncation
│   ├── sqd.py                           # Digitized adiabatic state prep & subspace diagonalizer
│   ├── qiskit_adapter.py                # Optional Qiskit QuantumCircuit, ZNE folding & Aer bridge
│   └── benchmarks.py                    # End-to-end 4-qubit Heisenberg benchmark & plot generator
├── tests/
│   └── test_invariants.py               # Physics-aware unit tests & doctest runner
└── benchmarks/
    └── qkd_sqd_zne_benchmark.png        # Generated ground-state energy & SQD convergence plot
```

---

## Quickstart

### Installation

```bash
# Core NumPy/SciPy solver (zero heavy framework overhead)
pip install -e .

# Optional: include Qiskit & Qiskit-Aer circuit export adapter
pip install -e ".[qiskit]"
```

### Example: Noise-Resilient QKD vs. SQD on a 4-Qubit Heisenberg Chain

```python
import numpy as np
from krylov_sqd_spin import (
    HeisenbergChain,
    QuantumKrylovSolver,
    SampleBasedQuantumDiagonalizer,
    SiliconSpinNoiseModel,
    ZeroNoiseExtrapolator,
)
from krylov_sqd_spin.benchmarks import build_staggered_reference_state

chain = HeisenbergChain(num_qubits=4, jx=1.0, jy=1.0, jz=1.0, b_field=0.5)
exact_e0, _ = chain.exact_ground_state()

noise = SiliconSpinNoiseModel(
    p_z_1q=0.002,
    bias_eta=25.0,          # Silicon spin-qubit Z-dephasing bias (p_Z / p_X)
    p_2q_depolarizing=0.003,
    readout_p0_to_1=0.03,
    readout_p1_to_0=0.05,
)

psi0 = build_staggered_reference_state(num_qubits=4)
times = np.linspace(0.0, 2.0, 8)

qkd = QuantumKrylovSolver(chain, trotter_steps=6, trotter_order=2, svd_threshold=3e-2)
qkd_res = qkd.run_quantum_krylov(
    psi0,
    times,
    shots=8192,
    noise_model=noise,
    mitigate_readout=True,
    zne=ZeroNoiseExtrapolator(scale_factors=(1.0, 3.0)),
)

sqd = SampleBasedQuantumDiagonalizer(chain, anneal_steps=14, total_anneal_time=4.5)
sqd_res = sqd.run(subspace_k=8, shots=8192, noise_model=noise, mitigate_readout=True)

print(f"Exact E0: {exact_e0:.4f} | Mitigated QKD: {qkd_res.ground_energy:.4f} | SQD (K=8): {sqd_res.ground_energy:.4f}")
```

---

## Benchmark Results (4-Qubit Antiferromagnetic Heisenberg Chain)

Evaluated with $J_x = J_y = J_z = 1.0$, $B = 0.5$, 8,192 shots per circuit, biased silicon spin noise ($\eta = 25$), and asymmetric readout errors ($p_{0\to 1} = 3\%$, $p_{1\to 0} = 5\%$):

| Method | Ground Energy ($E_0 / J$) | Absolute Error ($|E - E_0|$) | Key Stabilization Technique |
| :--- | :---: | :---: | :--- |
| **Exact Diagonalization** | `-6.4641` | `0.0000` | Dense Hermitian eigensolver reference |
| **Classical Krylov (Exact $U$)** | `-6.4521` | `0.0120` | Noiseless matrix exponential Krylov subspace |
| **Raw Noisy QKD** | `-2.4074` | `4.0567` | Unmitigated Hadamard overlaps + loose SVD |
| **Mitigated QKD (Ours)** | `-3.6707` | `2.7934` | Readout $M^{-1}$ + Richardson ZNE + SVD thresholding |
| **Noisy SQD ($K = 8$)** | `-5.0000` | `1.4641` | Simplex readout inversion + top-$K$ subspace projection |

Reproduce the benchmark plot (`benchmarks/qkd_sqd_zne_benchmark.png`):

```bash
python -m krylov_sqd_spin.benchmarks
```

---

## Testing & Verification

The test suite verifies physical and mathematical invariants rather than brittle hardcoded outputs:

* **Hamiltonian Hermiticity & Eigen-residuals:** $\|H - H^\dagger\| < 10^{-12}$ and $\|H|\psi_0\rangle - E_0|\psi_0\rangle\| < 10^{-12}$.
* **Trotter Unitarity & Convergence:** $\|U^\dagger U - I\| < 10^{-12}$ and $O(\Delta t^2 / r)$ error scaling for 2nd-order Suzuki–Trotter slices.
* **Readout Matrix Inversion & Simplex Projection:** Verifies $M^{-1}(M\mathbf{p}) = \mathbf{p}$ and $\sum_i p_i = 1, p_i \ge 0$.
* **ZNE + SVD Error Reduction:** Confirms mitigated QKD strictly improves ground-state accuracy over unmitigated noisy QKD.
* **SQD Variational Principle:** Confirms $E_{\text{SQD}}(K) \ge E_0$ and monotonic energy lowering as subspace dimension $K$ grows.

```bash
python -m unittest discover -s tests -v
```
