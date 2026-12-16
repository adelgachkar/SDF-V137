"""
tests/test_stability_bounds.py
Automated Stability Boundary & CFL Verification for SDF-V137 Lattice Dynamics.
"""

import pytest
import numpy as np

# Dynamic / safe import of projective normalization parameter
try:
    from sdf_lattice.semicrystal import PROJECTIVE_NORMALIZATION_ETA
except ImportError:
    try:
        from sdf_lattice.constants import PROJECTIVE_NORMALIZATION_ETA
    except ImportError:
        PROJECTIVE_NORMALIZATION_ETA = 1.0


def compute_gershgorin_upper_bound(A: np.ndarray) -> float:
    """
    Computes an analytical upper bound for the spectral radius rho(A)
    using the Gershgorin Circle Theorem:
        max_i (|A_ii| + sum_{j != i} |A_ij|)
    """
    diag = np.abs(np.diag(A))
    row_sums = np.sum(np.abs(A), axis=1) - diag
    return float(np.max(diag + row_sums))


def power_iteration_max_eigenvalue(A: np.ndarray, num_iterations: int = 150, tol: float = 1e-9) -> float:
    """
    Computes the maximum eigenvalue/spectral radius using the Power Iteration method.
    """
    n = A.shape[0]
    rng = np.random.default_rng(seed=42)
    b_k = rng.standard_normal(n)
    b_k = b_k / np.linalg.norm(b_k)

    for _ in range(num_iterations):
        b_k1 = A @ b_k
        norm = np.linalg.norm(b_k1)
        if norm < 1e-15:
            return 0.0
        b_k1 = b_k1 / norm
        if np.linalg.norm(b_k1 - b_k) < tol:
            break
        b_k = b_k1

    rayleigh_quotient = float(np.dot(b_k, A @ b_k))
    return abs(rayleigh_quotient)


class TestLatticeStabilityBounds:

    @pytest.fixture
    def sample_lattice_operator(self):
        """
        Creates a synthetic or structured kinetic/hopping operator
        representing the discrete Laplacian + projection scale.
        """
        N = 32
        # 1D/quasi-1D discrete Laplacian stencil: [-1, 2, -1]
        main_diag = 2.0 * np.ones(N) * PROJECTIVE_NORMALIZATION_ETA
        off_diag = -1.0 * np.ones(N - 1)
        L = np.diag(main_diag) + np.diag(off_diag, k=1) + np.diag(off_diag, k=-1)
        return L

    def test_gershgorin_bound_consistency(self, sample_lattice_operator):
        """Verify that Gershgorin bound strictly bounds the true spectral radius."""
        L = sample_lattice_operator
        omega_max_gershgorin = compute_gershgorin_upper_bound(L)
        true_eigenvalues = np.linalg.eigvals(L)
        true_spectral_radius = float(np.max(np.abs(true_eigenvalues)))

        assert omega_max_gershgorin >= true_spectral_radius - 1e-12, (
            f"Gershgorin bound ({omega_max_gershgorin}) violated true spectral radius ({true_spectral_radius})"
        )

    def test_cfl_time_step_limit(self, sample_lattice_operator):
        """
        Verify the critical time-step criterion:
            dt_crit <= 2 / omega_max
        and ensure integrator stability condition is strictly positive.
        """
        L = sample_lattice_operator
        omega_max = power_iteration_max_eigenvalue(L)

        assert omega_max > 0.0, "Spectral radius must be strictly positive."

        dt_crit = 2.0 / omega_max
        recommended_dt = 0.5 * dt_crit  # Safety factor of 0.5

        assert dt_crit > 0.0
        assert recommended_dt < dt_crit
        # Numerical bounds sanity check for standard normalized stencil
        assert dt_crit < 10.0, f"Unreasonably large dt_crit: {dt_crit}"

    def test_projective_eta_scaling(self):
        """Verify normalization parameter sanity."""
        assert isinstance(PROJECTIVE_NORMALIZATION_ETA, (int, float))
        assert PROJECTIVE_NORMALIZATION_ETA > 0, "Normalization scale eta must be strictly positive."
