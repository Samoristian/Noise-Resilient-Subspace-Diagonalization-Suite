"""Readout Error Mitigation (assignment matrix inversion) and Zero-Noise Extrapolation."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


def project_to_simplex(probs: np.ndarray) -> np.ndarray:
    """Project a real vector onto the probability simplex {p >= 0, sum(p) = 1}.

    Ensures readout-inverted quasi-probabilities remain physically valid.

    Examples
    --------
    >>> p = project_to_simplex(np.array([-0.05, 0.65, 0.40]))
    >>> bool(np.all(p >= 0.0)) and bool(np.isclose(np.sum(p), 1.0))
    True
    """
    v = np.asarray(probs, dtype=np.float64)
    n = v.size
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, n + 1)
    cond = u - cssv / ind > 0
    rho = ind[cond][-1]
    theta = cssv[cond][-1] / float(rho)
    return np.maximum(v - theta, 0.0)


def richardson_extrapolate(scale_factors: list[float] | np.ndarray, values: list[float] | np.ndarray) -> float:
    """Extrapolate noisy expectation values E(lambda) to the zero-noise limit lambda -> 0.

    Uses exact Lagrange / Richardson interpolation at x = 0 for low-order noise
    scale grids (e.g. lambda = [1, 3] or [1, 3, 5]).

    Examples
    --------
    >>> # Linear noise E(lambda) = 0.8 - 0.1 * lambda -> E(0) = 0.8
    >>> round(richardson_extrapolate([1.0, 3.0], [0.7, 0.5]), 6)
    0.8
    >>> # Quadratic noise E(lambda) = 1.0 - 0.05*lambda - 0.01*lambda^2 -> E(0) = 1.0
    >>> round(richardson_extrapolate([1.0, 3.0, 5.0], [0.94, 0.76, 0.50]), 6)
    1.0
    """
    x = np.asarray(scale_factors, dtype=np.float64)
    y = np.asarray(values, dtype=np.float64)
    if x.ndim != 1 or y.ndim != 1 or len(x) != len(y):
        raise ValueError("scale_factors and values must be 1D arrays of equal length.")
    if len(x) == 1:
        return float(y[0])

    # Lagrange basis polynomials evaluated at x = 0
    total = 0.0
    for i in range(len(x)):
        basis = 1.0
        for j in range(len(x)):
            if i != j:
                basis *= -x[j] / (x[i] - x[j])
        total += y[i] * basis
    return float(total)


@dataclass
class ReadoutMitigator:
    """Calibrates and inverts the N-qubit readout confusion matrix M."""

    assignment_matrix: np.ndarray

    def __post_init__(self) -> None:
        m = np.asarray(self.assignment_matrix, dtype=np.float64)
        if m.ndim != 2 or m.shape[0] != m.shape[1]:
            raise ValueError("assignment_matrix must be square.")
        self.assignment_matrix = m
        self._inv_matrix = np.linalg.pinv(m)

    @classmethod
    def from_calibration_samples(
        cls,
        ideal_assignment_matrix: np.ndarray,
        shots_per_state: int = 4096,
        rng: np.random.Generator | None = None,
    ) -> "ReadoutMitigator":
        """Simulate preparing each basis state |k> and measuring empirical confusion matrix M."""
        rng = rng or np.random.default_rng()
        dim = ideal_assignment_matrix.shape[0]
        empirical_m = np.zeros((dim, dim), dtype=np.float64)
        for prep_idx in range(dim):
            probs = ideal_assignment_matrix[:, prep_idx]
            probs = probs / np.sum(probs)
            counts = rng.multinomial(shots_per_state, probs)
            empirical_m[:, prep_idx] = counts / float(shots_per_state)
        return cls(empirical_m)

    def mitigate_probabilities(self, noisy_probs: np.ndarray, clip_to_simplex: bool = True) -> np.ndarray:
        """Apply M^{-1} to a noisy probability vector and optionally project to simplex."""
        raw = np.asarray(noisy_probs, dtype=np.float64)
        recovered = self._inv_matrix @ raw
        if clip_to_simplex:
            return project_to_simplex(recovered)
        return recovered


@dataclass(frozen=True)
class ZeroNoiseExtrapolator:
    """Zero-Noise Extrapolation (ZNE) across odd unitary folding scale factors."""

    scale_factors: tuple[float, ...] = (1.0, 3.0)

    def __post_init__(self) -> None:
        if len(self.scale_factors) == 0:
            raise ValueError("scale_factors must contain at least one scale value.")
        if any(s < 1.0 for s in self.scale_factors):
            raise ValueError("scale_factors must be >= 1.0.")

    def extrapolate(self, noisy_expectations: list[float] | np.ndarray) -> float:
        """Extrapolate measured expectations at `scale_factors` back to zero noise."""
        if len(noisy_expectations) != len(self.scale_factors):
            raise ValueError("Length of noisy_expectations must match scale_factors.")
        return richardson_extrapolate(list(self.scale_factors), noisy_expectations)
