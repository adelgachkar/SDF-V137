import pytest
import numpy as np

class MockSDFLatticeV137:
    """
    Canonical reference model for V137 lattice invariants and symplectic integration.
    Implements:
      - N_7 Mollifier: f_reg(r) = r^7 / (r^2 + eps^2)^(7/2)
      - Exact conservative pair-potential: V_ij(r) = 0.5 * k * (f_reg(r) - r0)^2
      - Symplectic Velocity-Verlet time stepper
    """
    def __init__(self, n_nodes=8, dim=3, eps=1.0, k=1.0, r0=1.0, dt=0.001):
        self.n_nodes = n_nodes
        self.dim = dim
        self.eps = eps
        self.k = k
        self.r0 = r0
        self.dt = dt
        
        # Initialize positions along a line/grid with slight random perturbation
        rng = np.random.default_rng(137)
        self.pos = rng.uniform(0.5, 2.5, size=(n_nodes, dim))
        self.vel = rng.normal(0.0, 0.1, size=(n_nodes, dim))
        # Remove center-of-mass momentum for rigid-mode pinning
        self.vel -= np.mean(self.vel, axis=0, keepdims=True)
        self.mass = 1.0

    @staticmethod
    def mollifier_n7(r, eps=1.0):
        """N_7 mollifier profile."""
        r2 = r * r
        eps2 = eps * eps
        denom = (r2 + eps2) ** 3.5
        return (r ** 7) / denom

    @staticmethod
    def mollifier_n7_derivative(r, eps=1.0):
        """Analytical derivative d/dr of N_7 mollifier."""
        r2 = r * r
        eps2 = eps * eps
        return (7.0 * (r ** 6) * eps2) / ((r2 + eps2) ** 4.5)

    def compute_potential_and_forces(self):
        """Computes total potential energy and conservative forces via exact chain rule."""
        forces = np.zeros_like(self.pos)
        total_potential = 0.0
        
        n = self.n_nodes
        for i in range(n):
            for j in range(i + 1, n):
                diff = self.pos[i] - self.pos[j]
                rij = np.linalg.norm(diff)
                if rij < 1e-14:
                    continue
                
                f_reg = self.mollifier_n7(rij, self.eps)
                strain = f_reg - self.r0
                
                # V_ij = 0.5 * k * (f_reg - r0)^2
                v_ij = 0.5 * self.k * (strain ** 2)
                total_potential += v_ij
                
                # F_i = - dV/drij * (diff / rij)
                df_dr = self.mollifier_n7_derivative(rij, self.eps)
                dv_drij = self.k * strain * df_dr
                
                f_vec = -dv_drij * (diff / rij)
                forces[i] += f_vec
                forces[j] -= f_vec
                
        return total_potential, forces

    def total_energy(self):
        kinetic = 0.5 * self.mass * np.sum(self.vel ** 2)
        potential, _ = self.compute_potential_and_forces()
        return kinetic + potential

    def step_velocity_verlet(self):
        """Symplectic Velocity-Verlet integration step."""
        _, forces_current = self.compute_potential_and_forces()
        acc_current = forces_current / self.mass
        
        # Position update
        self.pos += self.vel * self.dt + 0.5 * acc_current * (self.dt ** 2)
        
        # Intermediate acceleration
        _, forces_next = self.compute_potential_and_forces()
        acc_next = forces_next / self.mass
        
        # Velocity update
        self.vel += 0.5 * (acc_current + acc_next) * self.dt


def test_n7_mollifier_regularity():
    """Verify asymptotic vanishing and smoothness of N_7 mollifier as r -> 0."""
    eps = 1.0
    r_small = 1e-3
    val_small = MockSDFLatticeV137.mollifier_n7(r_small, eps)
    
    # Asymptotic scaling: r^7 / eps^7 = (1e-3)^7 = 1e-21
    # Check that magnitude matches O(r^7) and strictly vanishes below 1e-20
    assert val_small < 1e-20, f"Mollifier not vanishing at expected rate: {val_small}"
    assert val_small > 0.0, "Mollifier must be strictly positive for r > 0"

    # Exact collapse limit at r = 0
    assert MockSDFLatticeV137.mollifier_n7(0.0, eps) == 0.0
    assert MockSDFLatticeV137.mollifier_n7_derivative(0.0, eps) == 0.0


def test_finite_forces_under_nodal_collapse():
    """Verify that forces remain finite and smooth even under severe nodal collapse."""
    lattice = MockSDFLatticeV137(n_nodes=4, eps=0.5, k=10.0, r0=1.0)
    
    # Force two nodes into near-coincidence
    lattice.pos[1] = lattice.pos[0] + np.array([1e-6, 0.0, 0.0])
    
    pot, forces = lattice.compute_potential_and_forces()
    
    assert np.all(np.isfinite(forces)), "Non-finite force detected during nodal collapse."
    assert np.all(np.abs(forces) < 1e6), "Force exploded upon nodal approach."


def test_energy_conservation_velocity_verlet():
    """Verify that Velocity-Verlet preserves the Hamiltonian within symplectic limits."""
    dt = 0.002
    lattice = MockSDFLatticeV137(n_nodes=6, eps=1.0, k=2.0, r0=1.5, dt=dt)
    
    e0 = lattice.total_energy()
    energies = [e0]
    
    n_steps = 1000
    for _ in range(n_steps):
        lattice.step_velocity_verlet()
        energies.append(lattice.total_energy())
        
    energies = np.array(energies)
    relative_drifts = np.abs((energies - e0) / e0)
    max_relative_drift = np.max(relative_drifts)
    
    # Symplectic integrator should bound energy drift tightly (< 5e-4 over 1000 steps)
    assert max_relative_drift < 5e-4, f"Energy drift too large: {max_relative_drift:.6e}"
