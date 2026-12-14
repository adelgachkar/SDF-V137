"""SDF-V137: Four-pillar hydrostatic vacuum equilibrium and trapped time metric.

Formal companion module to
``docs/SDF_V137_Trapped_Spacetime_Metric_Equilibrium.md``.

Design rules (kept identical to the rest of the SDF-V137 code base):

* Pure standard library, pure functions, no hidden state.
* Every quantity that is a *geometric invariant* is derived, never typed in.
* Every quantity that is a *model hypothesis* is exposed as an explicit
  parameter with a documented default, so a reader can see which number is
  physics and which number is a modelling choice.
* SI units everywhere; pressures in Pa, energies in J, times in s.

Sign convention
---------------
``P_net = P_Casimir + P_Curvature + P_Schwinger + P_Flux``

Compression (inward) is negative, expansion (outward) is positive, so the
stationary cavity is the root of ``P_net = 0``.  This matches the external
terms being *compressive* and the internal terms being *struts*.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# --------------------------------------------------------------------------
# 1. Exact geometric invariants of the 5-tetrahedral frustrated cavity
# --------------------------------------------------------------------------

def tetrahedral_dihedral_angle() -> float:
    """Dihedral angle of a regular tetrahedron, theta = arccos(1/3)."""
    return math.acos(1.0 / 3.0)


def deficit_angle() -> float:
    """Fivefold closure deficit, delta_0 = 2*pi - 5*theta (rad)."""
    return 2.0 * math.pi - 5.0 * tetrahedral_dihedral_angle()


def strain_fraction() -> float:
    """Strain deficit fraction, xi = delta_0 / (2*pi)."""
    return deficit_angle() / (2.0 * math.pi)


#: Full phase turns accumulated before the 6*pi purge.  This is a *premise*
#: of the theory, not a derived constant, and it mirrors
#: ``NCOParameters.threshold_turns``; ``tests/test_sdf_v137_trapped_metric.py``
#: asserts the two stay equal so the premise cannot drift between modules.
THRESHOLD_TURNS: float = 3.0


def bare_phase_capacity() -> float:
    """Bare phase capacity, Phi_0 = 2*pi*THRESHOLD_TURNS / delta_0 (rad)."""
    return 2.0 * math.pi * THRESHOLD_TURNS / deficit_angle()


def structural_alpha_inverse() -> float:
    """Structural base inverse coupling, alpha_0 = (14/15) * Phi_0."""
    return (14.0 / 15.0) * bare_phase_capacity()


def winding_parameter() -> float:
    """Winding incommensurability, w = 5*theta/(2*pi);  xi + w = 1 exactly."""
    return 5.0 * tetrahedral_dihedral_angle() / (2.0 * math.pi)


def regge_hinge_curvature() -> float:
    """Regge curvature concentrated on the hinge edge: R_hinge = 2 * delta_0."""
    return 2.0 * deficit_angle()


# --------------------------------------------------------------------------
# 2. Physical constants (CODATA 2018, SI)
# --------------------------------------------------------------------------

C_LIGHT = 299_792_458.0            # m / s
HBAR = 1.054_571_817e-34           # J s
E_CHARGE = 1.602_176_634e-19       # C
M_ELECTRON = 9.109_383_7015e-31    # kg
EPSILON_0 = 8.854_187_8128e-12     # F / m
MU_0 = 1.256_637_062_12e-6         # H / m
K_BOLTZMANN = 1.380_649e-23        # J / K


def vacuum_impedance() -> float:
    """Characteristic impedance of free space, Z_vac = sqrt(mu_0/eps_0)."""
    return math.sqrt(MU_0 / EPSILON_0)


def schwinger_field() -> float:
    """Critical QED field, E_c = m_e^2 c^3 / (e hbar)."""
    return M_ELECTRON ** 2 * C_LIGHT ** 3 / (E_CHARGE * HBAR)


def schwinger_energy_density() -> float:
    """Electromagnetic energy density at the critical field, u_c = eps_0 E_c^2 / 2."""
    return 0.5 * EPSILON_0 * schwinger_field() ** 2


# --------------------------------------------------------------------------
# 3. The four pressure pillars
# --------------------------------------------------------------------------

def casimir_pressure(gap: float, *, xi: float | None = None) -> float:
    """External Casimir compression at a plate gap ``gap`` (m).

    P = -(pi^2 hbar c / (240 d^4)) * xi,  with xi = delta_0/(2*pi).
    """
    if gap <= 0.0:
        raise ValueError("gap must be positive")
    if xi is None:
        xi = strain_fraction()
    return -(math.pi ** 2 * HBAR * C_LIGHT / (240.0 * gap ** 4)) * xi


def curvature_pressure(
    *,
    delta_eff: float | None = None,
    stiffness: float = 1.0,
) -> float:
    """Curvature polarization stress acting as external compression.

    The Regge curvature is localized on the hinge, so the pressure it exerts on
    the cavity scales with the *relative* deficit excess:

        P_curv = -stiffness * (hbar c / L_p^4) * (delta_eff - delta_0)/delta_0

    ``stiffness`` is dimensionless and carries the (unproven) substrate
    polarization response in units of the Planck stress, hbar c / L_p^4; the
    earlier docstring wrote ``delta_0 / L_p^2``, which is not what the code
    computes and is dimensionally inconsistent with the returned pascals.
    With ``delta_eff = delta_0`` the hinge is unstrained and the term vanishes.
    """
    if delta_eff is None:
        delta_eff = deficit_angle()
    if stiffness < 0.0:
        raise ValueError("stiffness must be non-negative")
    l_planck = math.sqrt(HBAR * 6.674_30e-11 / C_LIGHT ** 3)
    p_planck = HBAR * C_LIGHT / l_planck ** 4
    excess = (delta_eff - deficit_angle()) / deficit_angle()
    return -stiffness * p_planck * excess


def schwinger_pressure(*, field_ratio: float = 1.0, efficiency: float = 1.0) -> float:
    """Internal repulsive counter-pressure from pair creation.

    Equation of state of a polarized pair plasma is p = u/3, so

        P_Schw = + efficiency * (1/3) * eps_0 (field_ratio * E_c)^2 / 2
    """
    if field_ratio < 0.0 or efficiency < 0.0:
        raise ValueError("field_ratio and efficiency must be non-negative")
    return efficiency * schwinger_energy_density() * field_ratio ** 2 / 3.0


#: Hinge-scale cavity length used by the SDF-V137 trapped-mass figures (m).
CAVITY_LENGTH = 1.0e-15


def harmonic_flux_pressure(
    *,
    amplitude: float = 1.0,
    mode: int = 137,
    cavity_length: float = CAVITY_LENGTH,
) -> float:
    """Internal harmonic flux strut pressure, in pascals.

    A trapped standing mode of ``mode`` quanta fills the cavity volume
    ``V = L**3`` and carries ``mode * hbar * omega_0`` of energy, with the
    fundamental half-wave angular frequency of that cavity

        omega_0 = pi * c / L        [rad / s]

    so that

        P_flux = + amplitude * mode * hbar * omega_0 / V        [Pa].

    ``amplitude`` is the (hypothesis) coupling of the circulating flux to the
    wall; the mode number defaults to the documented N ~ 137.  ``cavity_length``
    is an explicit geometric input with units of metres - without a length the
    expression is not a pressure, which is why it is a parameter rather than an
    implicitly assumed cell.
    """
    if amplitude < 0.0 or mode < 0:
        raise ValueError("amplitude and mode must be non-negative")
    if cavity_length <= 0.0:
        raise ValueError("cavity_length must be positive")
    omega_0 = math.pi * C_LIGHT / cavity_length  # rad / s
    volume = cavity_length ** 3  # m**3
    return amplitude * mode * HBAR * omega_0 / volume


# --------------------------------------------------------------------------
# 4. Equilibrium solver
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class PillarBalance:
    casimir: float
    curvature: float
    schwinger: float
    flux: float

    @property
    def net(self) -> float:
        return self.casimir + self.curvature + self.schwinger + self.flux

    @property
    def compression(self) -> float:
        return -(self.casimir + self.curvature)

    @property
    def expansion(self) -> float:
        return self.schwinger + self.flux


def equilibrium_gap(
    *,
    field_ratio: float = 1.0,
    flux_pressure: float | None = None,
    xi: float | None = None,
    tol: float = 1e-30,
    max_iter: int = 400,
) -> float:
    """Solve P_net = 0 for the plate gap, holding the other pillars fixed.

    Because the Casimir term is the only gap-dependent pillar and is strictly
    monotonic in ``d``, the root is unique and a bracketed bisection is exact
    to machine precision.  Returns the gap in metres.
    """
    if flux_pressure is None:
        flux_pressure = harmonic_flux_pressure()
    target = schwinger_pressure(field_ratio=field_ratio) + flux_pressure
    if target <= 0.0:
        raise ValueError("net expansion must be positive to balance compression")

    lo, hi = 1e-20, 1e-3
    f = lambda d: casimir_pressure(d, xi=xi) + target
    if f(lo) * f(hi) > 0.0:
        raise ValueError("no bracket: expansion and compression do not cross")
    # f increases monotonically with the gap (Casimir compression weakens as
    # 1/d**4), so a positive f(mid) places the root *below* mid.
    for _ in range(max_iter):
        mid = math.sqrt(lo * hi)
        if f(mid) > 0.0:
            hi = mid
        else:
            lo = mid
        if abs(hi - lo) <= tol * hi:
            break
    gap = math.sqrt(lo * hi)
    if f(gap) * f(gap) > (target * 1e-12) ** 2:
        raise ValueError("bisection did not converge to a root")
    return gap


# --------------------------------------------------------------------------
# 5. Trapped invariant time metric
# --------------------------------------------------------------------------

def round_trip_time(omega_0: float = 1.0) -> float:
    """tau_0 = (Phi_0 / omega_0) * sqrt(1 - xi)."""
    if omega_0 <= 0.0:
        raise ValueError("omega_0 must be positive")
    return bare_phase_capacity() / omega_0 * math.sqrt(1.0 - strain_fraction())


def proper_time_factor(closure: float = 0.0) -> float:
    """sqrt(-g_00) for the trapped cell.

    The lapse is fixed by the strain deficit and the closure parameter c:
    sqrt(-g_00) = sqrt(1 - xi * (1 - c)).  c = 0 is the nominal frustrated
    cavity, c = 1 is a fully closed (flat) cell where the lapse is exactly 1.
    """
    if not 0.0 <= closure <= 1.0:
        raise ValueError("closure must be in [0, 1]")
    return math.sqrt(1.0 - strain_fraction() * (1.0 - closure))


def proper_time_factor_derivative(closure: float = 0.0) -> float:
    """d(sqrt(-g_00))/dc = xi / (2 sqrt(1 - xi(1-c))) > 0."""
    return strain_fraction() / (2.0 * proper_time_factor(closure))


def fractional_frequency(closure: float = 0.0) -> float:
    """f = 1/tau; fractional shift relative to the nominal cavity."""
    return proper_time_factor(closure) / proper_time_factor(0.0) - 1.0


def thermal_drift_bound(*, temperature: float = 300.0, quality_factor: float = 1e6) -> float:
    """Allan-type bound on fractional frequency drift from thermal phonons.

    A cavity whose mode is locked by vacuum pressure rather than by lattice
    stiffness still exchanges energy with a bath; the minimum fractional
    wander is set by the thermal occupation of the mode,

        sigma_y(T) ~ sqrt(k_B T / (Q * E_mode)).

    E_mode is taken as the trapped flux energy, N * hbar * omega_0.
    """
    if temperature < 0.0 or quality_factor <= 0.0:
        raise ValueError("temperature must be >= 0 and Q > 0")
    mode_energy = 137.0290732 * HBAR * (1.0 / round_trip_time())
    return math.sqrt(K_BOLTZMANN * temperature / (quality_factor * mode_energy))


def heisenberg_phase_uncertainty(*, mode: int = 137) -> float:
    """Minimum phase uncertainty of the trapped mode, dphi = 1/(2 sqrt(N))."""
    if mode <= 0:
        raise ValueError("mode must be positive")
    return 1.0 / (2.0 * math.sqrt(mode))


# --------------------------------------------------------------------------
# 6. Self-report
# --------------------------------------------------------------------------

def report() -> dict:
    bal = PillarBalance(
        casimir=casimir_pressure(1e-10),
        curvature=curvature_pressure(),
        schwinger=schwinger_pressure(),
        flux=harmonic_flux_pressure(),
    )
    return {
        "theta_rad": tetrahedral_dihedral_angle(),
        "delta_0_rad": deficit_angle(),
        "xi": strain_fraction(),
        "Phi_0": bare_phase_capacity(),
        "alpha_0_inv": structural_alpha_inverse(),
        "w": winding_parameter(),
        "E_c_V_per_m": schwinger_field(),
        "Z_vac_ohm": vacuum_impedance(),
        "tau_0_omega1": round_trip_time(),
        "lapse_nominal": proper_time_factor(0.0),
        "pillars_at_100pm": bal,
        "equilibrium_gap_m": equilibrium_gap(),
    }


if __name__ == "__main__":
    for key, value in report().items():
        print(f"{key:>20}: {value}")

