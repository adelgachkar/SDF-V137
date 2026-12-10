import math

theta = math.acos(1.0 / 3.0)
delta_0 = 2.0 * math.pi - 5.0 * theta

step_gap_deg = 72.0 - math.degrees(theta)
total_from_steps_deg = 245.0 * step_gap_deg
total_from_delta_deg = 49.0 * math.degrees(delta_0)

print(f"step gap              = {step_gap_deg:.12f} deg")
print(f"245-step accumulation = {total_from_steps_deg:.12f} deg")
print(f"49 * delta_0          = {total_from_delta_deg:.12f} deg")

assert math.isclose(
    total_from_steps_deg,
    total_from_delta_deg,
    rel_tol=0.0,
    abs_tol=1e-10,
)
