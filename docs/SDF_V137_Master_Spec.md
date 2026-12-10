# SDF-V137 Master Specification: Geometric Valve Coupling & Audit

## 1. System Overview & Scope

This specification documents the discrete geometric closure relations, phenomenological valve/strain response models, and baseline calibration audits for the SDF-V137 node, synthesized directly from project documentation (`SDF-V137.pdf` and `calculation137.docx`).

The implementation enforces strict separation between:

1. **Definitive Geometric Constants**: Exact mathematical values derived directly from Euclidean tetrahedral geometry and 5-fold planar step projection.
2. **Phenomenological / Model Hypotheses**: Dynamic valve conductances, forward peristaltic driving forces, strain-coupling coefficients, and unproven documentation fits.

---

## 2. Authoritative Geometric Constants

An ideal regular tetrahedron has a dihedral angle $\theta$:
$$\theta = \arccos\left(\frac{1}{3}\right) \approx 1.2309594173407747\text{ rad} \approx 70.528779^\circ$$

When five regular tetrahedra share a common edge in flat Euclidean 3-space, a planar deficit (angular mismatch gap $\delta_0$) emerges:
$$\delta_0 = 2\pi - 5\theta \approx 0.128388220476\text{ rad} \approx 7.356103^\circ$$

The normalized geometric sensitivity parameter $\xi$ is:
$$\xi = \frac{\delta_0}{2\pi} \approx 0.020433619923$$

The winding incommensurability parameter $w$ is:
$$w = \frac{5\theta}{2\pi} \approx 0.979566$$

---

## 3. Effective Leakage & Sign Convention

The nominal geometric leakage coefficient is fixed at:
$$\eta_0 = \frac{2}{30} = \frac{1}{15} \approx 0.06666667$$
*(Note: The derivation of denominator 30 remains explicitly open in PDF section 19).*

Let $\delta_{\text{eff}}$ be the instantaneous effective angular gap. The dimensionless closure parameter $c$ is defined as:
$$c = \frac{\delta_0 - \delta_{\text{eff}}}{\delta_0}$$

### Sign Convention

- **Gap Closure ($c > 0 \iff \delta_{\text{eff}} < \delta_0$)**: Compression/flattening narrows the gap, suppressing outward leakage:
  $$\eta_{\text{eff}} = \eta_0 (1 - \xi c) < \eta_0$$
- **Gap Nominal ($c = 0 \iff \delta_{\text{eff}} = \delta_0$)**: $\eta_{\text{eff}} = \eta_0$.
- **Gap Opening ($c < 0 \iff \delta_{\text{eff}} > \delta_0$)**: Internal expansion/discharge widens the gap, enhancing effective leakage.

---

## 4. Peristaltic Drive & Valve Coupling (Model Hypotheses)

The dynamic response of internal nodes is formulated as a push-pull (anti-correlated) mechanism modulated by strain gradients:

### 4.1 Forward Driving Force

Transfer pressure fractional relief $\Delta P_{\text{tr}}$ combines with ambient external pressure $P_{\text{ext}}$:
$$F_{\text{drive}} = P_{\text{ext}} + \kappa_{\text{tr}} \Delta P_{\text{tr}}$$
where $\kappa_{\text{tr}} \in [0, 1]$ is the pressure transfer efficiency coefficient.

### 4.2 Push-Pull Valve Conductance

Inlet conductance $g_{\text{in}}$ and outlet conductance $g_{\text{out}}$ respond anti-correlatedly to dynamic driving deviations:
$$\Delta F = \frac{F_{\text{drive}} - F_{\text{th}}}{F_{\text{scale}}}$$
$$g_{\text{in}} = \text{clamp}\left(g_{\text{in,0}} + \gamma_{\text{in}} \Delta F,\; 0,\; 1\right)$$
$$g_{\text{out}} = \text{clamp}\left(g_{\text{out,0}} - \gamma_{\text{out}} \Delta F,\; 0,\; 1\right)$$

- An increasing forward drive opens the inlet ($g_{\text{in}} \uparrow$) while driving the outlet toward closure ($g_{\text{out}} \downarrow$).

### 4.3 Flexoelectric / Strain-Gradient Impedance Facilitation

Strain gradients ($\nabla \varepsilon$) and Berry torque contributions generate effective screening lowering port acoustic/fluidic impedance:
$$g_{\text{eff}} = g (1 + \beta \, |\nabla \varepsilon|)$$
$$Z_{\text{eff}} = \frac{1}{g_{\text{eff}}}$$
where $\beta \ge 0$ parameterizes the coupling strength.

---

## 5. Audit of Documentation Baselines & Arithmetic Discrepancies

Project documentation contains two distinct, incompatible baseline calibrations for $\alpha^{-1}$ and documented empirical fits rather than purely derived proofs:

| Document / Target | Value ($\alpha^{-1}$) | Discrepancy to CODATA ($\approx 137.035999$) | Status |
| :--- | :--- | :--- | :--- |
| `SDF-V137.pdf` (Closed-form) | $137.029073$ | $+0.006926$ | Documented fit (PDF §4-5) |
| `calculation137.docx` (v0.3.4) | $137.032000$ | $+0.003999$ | Empirical reference (docx p.3-4) |
| CODATA 2018 Target | $137.035999$ | $0.000000$ | Authoritative reference |

### 5.1 Angular Synchronous Vernier Accumulation (Corrected)

- 5-fold planar step: $\phi_{\text{step}} = \frac{360^\circ}{5} = 72^\circ$
- Angular gap per 5-fold block: $\Delta \phi = 72^\circ - \theta_{\text{deg}} \approx 1.471221^\circ$
- Over 49 five-fold blocks (245 elementary steps):
  $$\sum \Delta \phi = 245 \times \left(72^\circ - \theta_{\text{deg}}\right) = 49 \times \left(360^\circ - 5\theta_{\text{deg}}\right) = 49 \delta_0 \approx 360.449055^\circ$$
  This near-$360^\circ$ accumulation ($\approx 360.449^\circ$) defines the exact vernier recurrence cycle observed in the synchronous phase profile.
  *(erratum 2026-12-08: the sum is `360.449055°`, i.e. it overshoots, not undershoots — see §7)*

---

## 6. Verification & Test Suite

All assertions are validated via standard library tests in:

- `tests/test_sdf_v137_valve_node.py` (Core geometry, leakage, and valve behavior)
- `tests/test_sdf_v137_audit.py` (Documented baselines and corrected Vernier accumulation)

---

## 7. Erratum — 2026-12-08 (vernier accumulation in §5.1)

§5.1 printed `49 δ₀ ≈ 360.449055°` and called it a near-360° accumulation. The arithmetic is wrong: `49 × 360° / (2π) × δ₀` is computed by `verify_audit_math.py` as

```
step gap              = 1.471220634…deg
245-step accumulation = 360.449055450…deg
49 * delta_0          = 360.449055450…deg
```

So the recurrence **overshoots** 360° by 0.449055° rather than falling short of it by 0.5514°. The identity `245 × (72° − θ_deg) = 49 × (360° − 5θ_deg)` holds exactly; only the quoted decimal was wrong. Any argument that depends on the sign of the residual must be re-checked.

`python verify_audit_math.py` → `exit=0` (its `assert isclose(..., abs_tol=1e-10)` passes).
