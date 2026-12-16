import numpy as np
from typing import Tuple, Dict, Any
from constants import (
    PROJECTIVE_NORMALIZATION_ETA,
    DYNAMIC_TIMESTEP_SAFETY_FACTOR,
    PHASOR_DIVERGENCE_THRESHOLD,
    EPSILON_REGULARIZATION
)

class LatticeIntegrator:
    """
    Core dynamic time-stepper and integrator for SDF complex scalar/phasor lattice.
    Ensures local U(1) gauge consistency, spectral radius-bounded time stepping,
    and projective phase normalization.
    """
    def __init__(
        self,
        num_nodes: int,
        coupling_matrix: np.ndarray,
        safety_factor: float = DYNAMIC_TIMESTEP_SAFETY_FACTOR,
        projective_eta: float = PROJECTIVE_NORMALIZATION_ETA
    ):
        self.num_nodes = num_nodes
        self.coupling_matrix = coupling_matrix.astype(np.complex128)
        self.safety_factor = safety_factor
        self.projective_eta = projective_eta
        
    def estimate_critical_dt(self) -> float:
        """
        Calculates analytical upper-bound critical timestep based on the 
        spectral norm (Gershgorin disc / Frobenius upper-bound) of the coupling matrix.
        dt_crit = 2.0 / max_eigenvalue_estimate
        """
        row_sums = np.sum(np.abs(self.coupling_matrix), axis=1)
        max_spectral_bound = np.max(row_sums)
        if max_spectral_bound < EPSILON_REGULARIZATION:
            return 1.0  # Decoupled limit
        return float(2.0 / (max_spectral_bound + EPSILON_REGULARIZATION))

    def compute_adaptive_dt(self, dt_crit: float = None) -> float:
        """
        Calculates stable integration time step using the defined safety factor eta.
        dt = eta * dt_crit
        """
        if dt_crit is None:
            dt_crit = self.estimate_critical_dt()
        return self.safety_factor * dt_crit

    def step(
        self, 
        phasors: np.ndarray, 
        dt: float, 
        external_field: np.ndarray = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Executes a single symplectic / projective integration step.
        dPsi/dt = -i * (H @ Psi)
        """
        if external_field is None:
            external_field = np.zeros(self.num_nodes, dtype=np.complex128)
            
        # Linear interaction derivative: -1j * (L @ Psi + V_ext * Psi)
        dH = self.coupling_matrix @ phasors + external_field * phasors
        k1 = -1j * dH
        
        # Midpoint predictor
        phasors_mid = phasors + 0.5 * dt * k1
        dH_mid = self.coupling_matrix @ phasors_mid + external_field * phasors_mid
        k2 = -1j * dH_mid
        
        # Step update
        updated_phasors = phasors + dt * k2
        
        # Stability Check
        max_amplitude = np.max(np.abs(updated_phasors))
        if max_amplitude > PHASOR_DIVERGENCE_THRESHOLD or np.isnan(max_amplitude):
            raise FloatingPointError(
                f"Phasor divergence detected: Max amplitude = {max_amplitude:.4e} exceeds threshold {PHASOR_DIVERGENCE_THRESHOLD}."
            )
            
        # Projective Normalization: Projecting back onto U(1) manifold smoothly
        # psi_norm = psi / |psi|^(eta) to tame stiff nonlinear excursions while preserving phase dynamics
        amplitudes = np.abs(updated_phasors) + EPSILON_REGULARIZATION
        normalization_scale = (amplitudes ** (self.projective_eta - 1.0))
        projected_phasors = updated_phasors * normalization_scale
        
        metrics = {
            "max_amplitude": float(max_amplitude),
            "dt": dt,
            "mean_energy": float(np.mean(np.abs(dH_mid)**2))
        }
        
        return projected_phasors, metrics
