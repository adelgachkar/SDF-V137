import pytest
import numpy as np
from constants import (
    PROJECTIVE_NORMALIZATION_ETA,
    DYNAMIC_TIMESTEP_SAFETY_FACTOR,
    PHASOR_DIVERGENCE_THRESHOLD
)
from lattice_integrator import LatticeIntegrator

@pytest.fixture
def ring_lattice_fixture():
    num_nodes = 32
    # Construct a 1D ring periodic coupling Laplacian
    coupling = np.zeros((num_nodes, num_nodes), dtype=np.complex128)
    for i in range(num_nodes):
        coupling[i, i] = -2.0
        coupling[i, (i + 1) % num_nodes] = 1.0
        coupling[i, (i - 1) % num_nodes] = 1.0
    
    integrator = LatticeIntegrator(
        num_nodes=num_nodes,
        coupling_matrix=coupling,
        safety_factor=DYNAMIC_TIMESTEP_SAFETY_FACTOR,
        projective_eta=PROJECTIVE_NORMALIZATION_ETA
    )
    return integrator, num_nodes

def test_constants_definitions():
    assert PROJECTIVE_NORMALIZATION_ETA == 0.85
    assert DYNAMIC_TIMESTEP_SAFETY_FACTOR == 0.85
    assert PHASOR_DIVERGENCE_THRESHOLD == 1e6

def test_gaussian_stochastic_perturbation_near_critical_dt(ring_lattice_fixture):
    integrator, num_nodes = ring_lattice_fixture
    dt_crit = integrator.estimate_critical_dt()
    
    # Subcritical regime (dt = 0.95 * dt_crit)
    dt_test = 0.95 * dt_crit
    
    # Initial ground state with Gaussian perturbation
    np.random.seed(42)
    noise_sigma = 0.15
    phasors = np.ones(num_nodes, dtype=np.complex128)
    phasors += np.random.normal(0, noise_sigma, num_nodes) + 1j * np.random.normal(0, noise_sigma, num_nodes)
    
    # Run integration loop for 100 steps
    for _ in range(100):
        phasors, metrics = integrator.step(phasors, dt=dt_test)
        assert not np.isnan(metrics["max_amplitude"])
        assert metrics["max_amplitude"] < PHASOR_DIVERGENCE_THRESHOLD

def test_topological_singularity_pi_phase_shift(ring_lattice_fixture):
    integrator, num_nodes = ring_lattice_fixture
    dt = integrator.compute_adaptive_dt()
    
    # Uniform coherent state
    phasors = np.ones(num_nodes, dtype=np.complex128)
    
    # Introduce localized topological defect (pi phase shift at node 16)
    defect_node = num_nodes // 2
    phasors[defect_node] *= np.exp(1j * np.pi)  # Phase inversion -> -1.0
    
    # Step forward and verify boundary relaxation & no unphysical blowup
    for step_idx in range(50):
        phasors, metrics = integrator.step(phasors, dt=dt)
        assert metrics["max_amplitude"] < PHASOR_DIVERGENCE_THRESHOLD
        
    # Check that defect spreads smoothly without divergence
    assert np.all(np.isfinite(phasors))
