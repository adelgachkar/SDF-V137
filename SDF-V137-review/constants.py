# ==============================================================================
# SDF-V137 Physical & Numerical Constants
# ==============================================================================

# Projective Normalization & Adaptive Safety Margins
PROJECTIVE_NORMALIZATION_ETA: float = 0.85
DYNAMIC_TIMESTEP_SAFETY_FACTOR: float = 0.85
PHASOR_DIVERGENCE_THRESHOLD: float = 1e6

# Base Numerical Tolerances
DEFAULT_SPATIAL_RESOLUTION: float = 1e-3
DEFAULT_CRITICAL_DT_BASE: float = 1e-4
MAX_INTEGRATION_STEPS: int = 100000
EPSILON_REGULARIZATION: float = 1e-12
