"""
Test Suite for Advanced Gauge Dynamics, Vortex Tracking & Lattice Benchmarks
===========================================================================
"""

import pytest
import numpy as np
from src.gauge_dynamics import GaugeLattice2D
from src.vortex_tracker import track_vortices, total_topological_charge
from src.lattice_benchmark import run_lattice_benchmark

def test_pure_gauge_flat_plaquette():
    r"""Gauge field is pure gradient A_mu = \partial_mu \alpha -> Plaquette must be zero mod 2pi."""
    Nx, Ny = 32, 32
    lattice = GaugeLattice2D(size=(Nx, Ny), lattice_spacing=1.0, coupling_g=1.0)
    
    alpha = np.random.uniform(0, 2 * np.pi, size=(Nx, Ny))
    # A_x = alpha(x+1, y) - alpha(x, y)
    A_x = np.roll(alpha, -1, axis=0) - alpha
    A_y = np.roll(alpha, -1, axis=1) - alpha
    
    lattice.set_gauge_field(A_x, A_y)
    flux = lattice.compute_plaquettes()
    np.testing.assert_allclose(flux, 0.0, atol=1e-12)

def test_vortex_pair_detection():
    """Generates synthetic vortex-antivortex dipole and validates tracker identification."""
    Nx, Ny = 64, 64
    x, y = np.meshgrid(np.arange(Nx), np.arange(Ny), indexing="ij")
    
    # Placed at (20, 32) charge +1 and (44, 32) charge -1
    v1_x, v1_y = 20, 32
    v2_x, v2_y = 44, 32
    
    phase_v1 = np.arctan2(y - v1_y, x - v1_x)
    phase_v2 = -np.arctan2(y - v2_y, x - v2_x)
    
    psi = np.exp(1j * (phase_v1 + phase_v2))
    vortices = track_vortices(psi)
    
    assert len(vortices) >= 2
    charges = [v["charge"] for v in vortices]
    assert 1 in charges
    assert -1 in charges
    # Boundary neutrality on periodic torus
    assert total_topological_charge(psi) == 0

def test_current_continuity_stationary_state():
    """For stationary psi, divergence of Noether current should vanish up to numerical precision."""
    Nx, Ny = 32, 32
    lattice = GaugeLattice2D(size=(Nx, Ny), lattice_spacing=1.0, coupling_g=0.5)
    
    # Uniform constant field with pure link
    psi = np.ones((Nx, Ny), dtype=np.complex128)
    A_x = np.full((Nx, Ny), 0.2)
    A_y = np.full((Nx, Ny), 0.1)
    lattice.set_gauge_field(A_x, A_y)
    
    Jx, Jy = lattice.compute_noether_current(psi)
    div_J = lattice.compute_current_divergence(Jx, Jy)
    
    np.testing.assert_allclose(div_J, 0.0, atol=1e-12)

def test_benchmark_throughput():
    """Ensures large lattice vectorization completes within reasonable bounds (> 1 MSPS)."""
    results = run_lattice_benchmark(grid_size=128, steps=5)
    assert results["plaquette_msps"] > 1.0
    assert results["current_div_msps"] > 1.0
    assert results["vortex_tracker_msps"] > 1.0

def test_set_gauge_field_calling_conventions_equivalent():
    """Stacked (2, Nx, Ny) and component (A_x, A_y) inputs must be identical."""
    Nx, Ny = 16, 16
    rng = np.random.default_rng(137)
    A_x = rng.uniform(-0.3, 0.3, size=(Nx, Ny))
    A_y = rng.uniform(-0.3, 0.3, size=(Nx, Ny))

    stacked = GaugeLattice2D(
        size=(Nx, Ny), lattice_spacing=1.0, coupling_g=0.7
    )
    components = GaugeLattice2D(
        size=(Nx, Ny), lattice_spacing=1.0, coupling_g=0.7
    )

    stacked.set_gauge_field(np.stack([A_x, A_y], axis=0))
    components.set_gauge_field(A_x, A_y)

    np.testing.assert_allclose(stacked.A, components.A, atol=1e-14)
    np.testing.assert_allclose(stacked.links, components.links, atol=1e-14)
    np.testing.assert_allclose(
        stacked.compute_plaquettes(), components.compute_plaquettes(), atol=1e-14
    )

def test_nonzero_flux_matches_uniform_field_strength():
    """A uniform field B gives a constant plaquette flux a*e*B via both conventions."""
    Nx, Ny = 16, 16
    a = 1.0
    e = 0.8
    B = 0.05

    x, y = np.meshgrid(np.arange(Nx), np.arange(Ny), indexing="ij")
    # Curl A = d_x A_y - d_y A_x = B when A_x = -B * y, A_y = 0.
    A_x = -B * y
    A_y = np.zeros((Nx, Ny), dtype=np.float64)

    expected_flux = np.angle(np.exp(1j * a * e * B))
    expected_field_strength = expected_flux / (e * a ** 2)
    assert expected_flux > 0.0

    for convention in ("components", "stacked"):
        lattice = GaugeLattice2D(grid_size=(Nx, Ny), lattice_spacing=a, gauge_coupling=e)
        if convention == "components":
            lattice.set_gauge_field(A_x, A_y)
        else:
            lattice.set_gauge_field(np.stack([A_x, A_y], axis=0))

        flux = lattice.compute_plaquettes()
        # The linear gauge A_x = -B*y is not periodic across the y-seam, so
        # the uniform field holds on every interior plaquette.
        np.testing.assert_allclose(flux[:, :-1], expected_flux, atol=1e-12)
        np.testing.assert_allclose(
            lattice.field_strength_tensor()[:, :-1], expected_field_strength, atol=1e-12
        )
        assert lattice.wilson_action() > 0.0

def test_package_root_exports_canonical_gauge_lattice():
    """Package-root and module imports must expose the same tested class."""
    import src
    from src.gauge_dynamics import GaugeLattice2D as Canonical

    assert src.GaugeLattice2D is Canonical

    lattice = src.GaugeLattice2D(grid_size=(8, 8))
    lattice.set_gauge_field(np.zeros((8, 8)), np.zeros((8, 8)))
    np.testing.assert_allclose(lattice.compute_plaquettes(), 0.0, atol=1e-14)
