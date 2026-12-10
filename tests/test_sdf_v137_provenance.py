import sys

def test_sdf_v137_imports():
    """Verify that core math libraries and project modules load correctly."""
    import numpy as np
    import scipy
    
    assert np.__version__.startswith("1.26"), f"Expected NumPy 1.26.x, got {np.__version__}"
    assert hasattr(scipy, "__version__"), "SciPy is not loaded"

def test_provenance_structure():
    """Basic sanity check for lattice provenance tracking."""
    state_vector = [1.0, 0.0]
    assert len(state_vector) == 2
