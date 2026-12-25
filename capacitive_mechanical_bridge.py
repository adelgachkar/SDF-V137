"""Standalone capacitive/mechanical mathematical fixtures (standard library only).

Electrical and mechanical energies are returned as separate quantities; this module
never treats them as a combined energy or asserts a shared Lagrangian.
"""
import math

EPSILON_0 = 8.8541878128e-12  # F/m


class PhysicsInputError(ValueError):
    """Invalid, incomplete, non-finite, or dimensionally inappropriate input."""


def _finite_number(name, value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise PhysicsInputError(f"{name} must be a finite number; got {value!r}")
    return float(value)


def calculate_capacitance(area, distance, epsilon_r):
    """Parallel-plate C = epsilon_0 * epsilon_r * A / d (SI inputs, result F)."""
    area = _finite_number("area (m^2)", area)
    distance = _finite_number("distance (m)", distance)
    epsilon_r = _finite_number("epsilon_r (dimensionless)", epsilon_r)
    if area <= 0 or distance <= 0 or epsilon_r <= 0:
        raise PhysicsInputError("area, distance, and epsilon_r must be positive")
    return EPSILON_0 * epsilon_r * area / distance


def calculate_electrostatic_energy(capacitance, delta_v):
    """U = 0.5*C*(Delta V)^2 (F, V -> J)."""
    capacitance = _finite_number("capacitance (F)", capacitance)
    delta_v = _finite_number("delta_v (V)", delta_v)
    if capacitance < 0:
        raise PhysicsInputError("capacitance must not be negative")
    return 0.5 * capacitance * delta_v ** 2


def calculate_mechanical_response(t, x_inf, tau):
    """Step response x(t)=x_inf*(1-exp(-t/tau)); tau=0 denotes the tau->0 limit.

    For tau>0, x(0)=0 and t>=0. For the limiting zero-time response, this
    API uses x(0)=x_inf, representing the right-hand limit x(0+)=x_inf.
    """
    t = _finite_number("t (s)", t)
    x_inf = _finite_number("x_inf (m)", x_inf)
    tau = _finite_number("tau (s)", tau)
    if t < 0 or tau < 0:
        raise PhysicsInputError("t and tau must be non-negative")
    if tau == 0:
        return 0.0 if t < 0 else x_inf
    # expm1 avoids cancellation when t/tau is very small.
    return -x_inf * math.expm1(-t / tau)


def calculate_mechanical_energy_fixture(k, x):
    """Conservative spring potential fixture E_p=0.5*k*x^2 (N/m, m -> J)."""
    k = _finite_number("k (N/m)", k)
    x = _finite_number("x (m)", x)
    if k < 0:
        raise PhysicsInputError("k must not be negative")
    return 0.5 * k * x ** 2


def calculate_mechanical_state_energy(k, x, mass, velocity):
    """Undamped oscillator fixture E=0.5*k*x^2+0.5*m*v^2 (J)."""
    mass = _finite_number("mass (kg)", mass)
    velocity = _finite_number("velocity (m/s)", velocity)
    if mass < 0:
        raise PhysicsInputError("mass must not be negative")
    return calculate_mechanical_energy_fixture(k, x) + 0.5 * mass * velocity ** 2


def calculate_energy_components(capacitance, delta_v, k, x):
    """Return separately named electrical/mechanical energies; deliberately no total."""
    return {
        "electrostatic_j": calculate_electrostatic_energy(capacitance, delta_v),
        "mechanical_spring_j": calculate_mechanical_energy_fixture(k, x),
    }


def verify_current_distribution_invariance(num_nodes, currents):
    """Formal fixture: verify N entries sum to zero; not a physical circuit model."""
    if isinstance(num_nodes, bool) or num_nodes not in (8, 16, 32):
        raise PhysicsInputError("num_nodes must be one of 8, 16, 32")
    try:
        values = [_finite_number("current (A)", value) for value in currents]
    except TypeError as exc:
        raise PhysicsInputError("currents must be a complete iterable") from exc
    if len(values) != num_nodes:
        raise PhysicsInputError(f"expected {num_nodes} currents, got {len(values)}")
    # Formal zero-sum fixture only; tolerance is numerical, not a physical assertion.
    return math.isclose(math.fsum(values), 0.0, rel_tol=0.0, abs_tol=1e-12)
