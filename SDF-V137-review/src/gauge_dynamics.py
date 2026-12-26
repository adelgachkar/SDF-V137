"""
SDF-V137: Advanced Gauge Dynamics on 2D Discrete Lattice
Implements U(1) compact lattice gauge theory, covariant transport,
Wilson plaquette action, and conserved Noether current dynamics.
"""

from typing import Tuple, Optional, Union
import numpy as np


class GaugeLattice2D:
    """
    2D Compact U(1) Gauge Lattice representation.
    
    Supports flexible dimension configuration, covariant difference operators,
    plaquette loop calculations, and conserved Noether currents for coupled scalar fields.
    """

    def __init__(
        self,
        grid_size: Optional[Union[int, Tuple[int, int]]] = None,
        size: Optional[Union[int, Tuple[int, int]]] = None,
        lattice_spacing: Optional[float] = None,
        a: Optional[float] = None,
        gauge_coupling: Optional[float] = None,
        coupling_g: Optional[float] = None,
        e: Optional[float] = None,
        dim: int = 2,
    ):
        # Resolve dimension aliases
        target_size = grid_size if grid_size is not None else size
        if target_size is None:
            target_size = (32, 32)
        elif isinstance(target_size, int):
            target_size = (target_size, target_size)
        self.shape: Tuple[int, int] = (int(target_size[0]), int(target_size[1]))
        self.Nx, self.Ny = self.shape
        self.dim = dim

        # Resolve lattice spacing aliases
        spacing = lattice_spacing if lattice_spacing is not None else a
        self.a: float = float(spacing) if spacing is not None else 1.0
        self.lattice_spacing: float = self.a

        # Resolve gauge coupling aliases
        if gauge_coupling is not None:
            coupling = gauge_coupling
        elif coupling_g is not None:
            coupling = coupling_g
        else:
            coupling = e
        self.e: float = float(coupling) if coupling is not None else 1.0
        self.gauge_coupling: float = self.e
        self.coupling_g: float = self.e

        # Gauge link variables: shape (2, Nx, Ny) representing U_x and U_y links
        # Stored as complex unit phases: U_mu(x) = exp(i * a * e * A_mu(x))
        # Component 0: x-link, Component 1: y-link
        self.links: np.ndarray = np.ones((2, self.Nx, self.Ny), dtype=np.complex128)

        # Gauge potential A_mu(x)
        self.A: np.ndarray = np.zeros((2, self.Nx, self.Ny), dtype=np.float64)

        # Cache for plaquette field
        self.plaquettes: np.ndarray = np.ones(self.shape, dtype=np.complex128)
        self.update_plaquettes()

    def set_gauge_field(self, A_x: np.ndarray, A_y: Optional[np.ndarray] = None) -> None:
        """Sets gauge potential A_mu and updates link variables.

        Accepts either a single ``(2, Nx, Ny)`` array or two ``(Nx, Ny)``
        component arrays ``(A_x, A_y)``.
        """
        if A_y is None:
            A = np.asarray(A_x, dtype=np.float64)
            if A.shape != (2, self.Nx, self.Ny):
                raise ValueError(
                    f"Shape mismatch: expected (2, {self.Nx}, {self.Ny}), got {A.shape}"
                )
        else:
            ax = np.asarray(A_x, dtype=np.float64)
            ay = np.asarray(A_y, dtype=np.float64)
            if ax.shape != self.shape or ay.shape != self.shape:
                raise ValueError(
                    f"Shape mismatch: expected two arrays of shape {self.shape}, "
                    f"got {ax.shape} and {ay.shape}"
                )
            A = np.stack([ax, ay], axis=0)
        self.A = A.copy()
        self.links = np.exp(1j * self.a * self.e * self.A)
        self.update_plaquettes()

    def set_link_variables(self, links: np.ndarray) -> None:
        """Directly sets link variables U_mu and recalculates plaquettes."""
        if links.shape != (2, self.Nx, self.Ny):
            raise ValueError(f"Shape mismatch: expected (2, {self.Nx}, {self.Ny}), got {links.shape}")
        # Project to U(1) manifold
        self.links = links / (np.abs(links) + 1e-15)
        self.A = np.angle(self.links) / (self.a * self.e)
        self.update_plaquettes()

    def _plaquette_loops(self) -> np.ndarray:
        """Complex Wilson plaquette loops under periodic boundary conditions.

        U_P(x) = U_0(x) * U_1(x + e_0) * U_0*(x + e_1) * U_1*(x)
        """
        u0 = self.links[0]  # U_x(x, y)
        u1 = self.links[1]  # U_y(x, y)

        # U_1(x + hat{0}, y)
        u1_shift_x = np.roll(u1, shift=-1, axis=0)
        # U_0(x, y + hat{1})
        u0_shift_y = np.roll(u0, shift=-1, axis=1)

        # Plaquette: U_x(x) * U_y(x + x_hat) * U_x_conj(x + y_hat) * U_y_conj(x)
        return u0 * u1_shift_x * np.conj(u0_shift_y) * np.conj(u1)

    def compute_plaquettes(self) -> np.ndarray:
        """
        Computes the gauge-invariant plaquette flux phase Arg(U_P), which is
        zero (mod 2*pi) for a pure gradient field.

        Returns:
            np.ndarray: Real flux phase array of shape (Nx, Ny).
        """
        return np.angle(self._plaquette_loops())

    def update_plaquettes(self) -> np.ndarray:
        """Recalculates and caches complex plaquette loop fields."""
        self.plaquettes = self._plaquette_loops()
        return self.plaquettes

    def wilson_action(self) -> float:
        """
        Computes the discrete Wilson gauge action S_G = beta * sum(1 - Re(U_P)).
        beta = 1 / e^2 in natural units.
        """
        beta = 1.0 / (self.e ** 2) if self.e != 0 else 1.0
        return float(beta * np.sum(1.0 - np.real(self.plaquettes)))

    def covariant_derivative(self, phi: np.ndarray, mu: int) -> np.ndarray:
        """
        Forward covariant derivative: D_mu phi(x) = (U_mu(x) * phi(x + hat{mu}) - phi(x)) / a
        
        Args:
            phi: Complex scalar field on lattice, shape (Nx, Ny)
            mu: Direction index (0 for x, 1 for y)
        """
        if phi.shape != self.shape:
            raise ValueError(f"Scalar field shape {phi.shape} does not match lattice {self.shape}")
        
        phi_forward = np.roll(phi, shift=-1, axis=mu)
        u_mu = self.links[mu]
        return (u_mu * phi_forward - phi) / self.a

    def compute_noether_current(self, phi: np.ndarray) -> np.ndarray:
        """
        Computes the gauge-invariant conserved U(1) Noether current:
        J_mu(x) = Im [ phi*(x) * U_mu(x) * phi(x + hat{mu}) ] / a
        
        Returns:
            np.ndarray: Vector current array of shape (2, Nx, Ny)
        """
        if phi.shape != self.shape:
            raise ValueError(f"Scalar field shape {phi.shape} does not match lattice {self.shape}")

        j = np.zeros((2, self.Nx, self.Ny), dtype=np.float64)
        for mu in range(2):
            phi_forward = np.roll(phi, shift=-1, axis=mu)
            transported = self.links[mu] * phi_forward
            # Noether current on discrete lattice
            j[mu] = np.imag(np.conj(phi) * transported) / self.a
        return j

    def compute_current_divergence(
        self,
        current: np.ndarray,
        Jy: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Computes backward lattice divergence: sum_mu (J_mu(x) - J_mu(x - hat{mu})) / a
        Ensures exact continuity test div(J) == 0.

        Accepts either a single current vector array of shape ``(2, Nx, Ny)``
        or two component arrays ``(Jx, Jy)`` of shape ``(Nx, Ny)``.

        Returns:
            np.ndarray: Divergence field of shape (Nx, Ny)
        """
        if Jy is None:
            arr = np.asarray(current, dtype=np.float64)
            if arr.shape != (2, self.Nx, self.Ny):
                raise ValueError(
                    f"Current shape {arr.shape} must be (2, {self.Nx}, {self.Ny})"
                )
        else:
            jx = np.asarray(current, dtype=np.float64)
            jy = np.asarray(Jy, dtype=np.float64)
            if jx.shape != self.shape or jy.shape != self.shape:
                raise ValueError(
                    f"Current component shapes must be {self.shape}, got {jx.shape} and {jy.shape}"
                )
            arr = np.stack([jx, jy], axis=0)

        div = np.zeros(self.shape, dtype=np.float64)
        for mu in range(2):
            j_backward = np.roll(arr[mu], shift=1, axis=mu)
            div += (arr[mu] - j_backward) / self.a
        return div

    def field_strength_tensor(self) -> np.ndarray:
        """
        Returns gauge-invariant field strength F_01 derived from plaquette phase:
        F_01 = Arg(U_P) / (e * a^2)
        """
        return np.angle(self.plaquettes) / (self.e * (self.a ** 2))
