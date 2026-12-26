# SDF-V137 — Negative Results Register

**Date:** 2026-12-26
**Purpose:** Record outcomes that contradict earlier claims instead of leaving them
unexplained. A registered negative result is a valid outcome; an unexplained
number in a living document is not.

---

## NR-1 — Trapped mass is negative over the whole simulated range

**Source:** `simulate_asymmetric_trapped_mass.py` (default run, 100 cycles).

- The series `mass_asym` covers `-4.9707e-33` to `-1.8775e-31 kg`.
- Every one of the 100 values is negative and the series decreases monotonically.
- Cause: after the 2026-12-08 sign correction the cyclic flux is not one-sided,
  and the valve rectifies in the weak direction:
  `rectification_ratio ≈ 0.977`, because `sin(theta_d) = 0.943 > cos(theta_d) = 0.333`.
- Consequence: the "trapped mass" and fixed-point attractor claims in
  `SDF_V137_Trapped_Mass_and_Topological_Invariance.md` are **not supported** by
  the simulator. This is not a rounding or unit bug; it requires a physical
  redesign of the rectifying valve (orthogonal flow or phase-selective
  rectification) or withdrawal of the claim.

## NR-2 — PRED-001 second-order alpha^-1 test: FAIL

**Source:** `docs/predictions/PRED-001.md` (pre-registered and hashed),
`docs/predictions/PRED-001-results.md`, `results/alpha_second_order.json`.

- Target: close the `0.0069259` gap between the structural base
  `alpha_0^-1 = (1 - eta_0) * 6*pi / delta_0 ≈ 137.0290732` and CODATA 2022
  `137.035999084`, with no new free coefficient and tolerance `1e-6`.
- Six pre-registered mechanisms were evaluated (C1–C6). None passed; the
  closest candidate C5 was off by `5.69e-4` and is algebraically the
  already-excluded first-order term `(14/15)/Phi_0`.
- Verdict: **FAIL**. The gap remains unexplained and `M4` is not reached.
- Additional methodological limitation (R5): the documented mode order
  `ALPHA_MODE = round(ALPHA_INV_MODEL) = 137` is derived from the same
  structural scale, so `alpha^-1` is a **structural identity, not an
  independent prediction** (`ALPHA_INV_PREDICTION_STATUS` in
  `src/sdf_v137_constants.py`).

## NR-3 — Chi feedback is uncalibrated after the sign correction

**Source:** `SDF_V137_Spectral_Curvature_Coupling.md` §5,
`src/sdf_v137_constants.py`.

- `chi = 0.03` was tuned to the pre-correction flux scale.
- After the 2026-12-08 sign fix, no `K_local` / `delta_eff` value is citable
  until `chi` is rederived from a stated physical condition.
- The code now uses the neutral placeholder `CHI_DEFAULT = 0.0` and keeps the
  admissible interval `CHI_INTERVAL = (0.0, 0.2)` explicit.

## NR-4 — Continuum limit (R6) is not attained

**Source:** `scripts/continuum_limit_r6.py`, `results/continuum_limit_r6.json`,
`docs/SDF_V137_Continuum_Limit_R6.md`, `tests/test_sdf_v137_continuum_limit.py`.

- **`delta_0 -> 0` is not a physical limit of the model.** `delta_0 = 2*pi - N*theta_D`
  is zero only at `N = 2*pi/theta_D ~= 5.104299` (non-integer); for integer `N=5`
  the deficit is `0.128388 rad` and `N=6` overcloses (`delta_0 < 0`). No sequence of
  regular tetrahedra gives `delta_0 -> 0`.
- **The formal `delta_0 -> 0` limit does not recover known physics.**
  `alpha^-1 = (14/15)*6*pi/delta_0` diverges, the model Casimir pillar carries an
  extra factor `xi = delta_0/(2*pi)` (so it vanishes relative to the standard
  parallel-plate law instead of matching it), and the curvature pillar is either
  identically zero (`delta_eff = delta_0`) or diverges as `1/delta_0`.
- **`N -> infinity` is not a parameterized limit.** No core formula has a lattice
  spacing or system-size parameter; the conditional elastic homogenizer
  (`hinge_cell_homogenization.py`) is a declared non-SDF reference disconnected from
  `delta_0`.
- Verdict: **NOT_ATTAINED**; M6 remains open. This records absence of a defined
  continuum limit in the current model, not a proof that a future reformulation
  cannot have one.

## NR-5 — No internal gravity mechanism; only an external placeholder

**Source:** `scripts/gravity_placeholder_audit.py`, `results/gravity_placeholder_audit.json`,
`docs/SDF_V137_Gravity_Placeholder_Audit.md`, `tests/test_sdf_v137_gravity_placeholder.py`.

- Verdict: `PLACEHOLDER_ONLY`. The model can host a declared **external** background
  field (the existing `affine_gravity_wrench(g0, T)` helper), but it has no
  self-consistent or emergent gravity mechanism.
- The trapped-metric lapse `sqrt(-g00) = sqrt(1 - xi*(1-closure))` is a geometric
  clock factor: it takes no mass/energy argument, does not import `G_NEWTON`, and
  has no `1/r` field or Poisson/Einstein equation. Values: `0.989730458` at
  `closure=0`, `1.0` at `closure=1`.
- The spectral `g_00` proxy uses a hard-coded positive mass `1.9909e-30 kg`, while
  the repository's own 100-cycle simulation gives a final trapped mass of
  `-1.8775e-31 kg` (all values negative). The hard-coded magnitude is `10.60x` the
  simulated value and has the opposite sign; `g_00` has no backreaction on dynamics.
- Blockers: NR-1 (negative trapped mass), NR-3 (uncalibrated `chi=0.0`), NR-4
  (no continuum limit), `G_NEWTON` is an imported premise (P) not derived from
  `delta_0`, and no field equation or stress-energy source exists in the core.
- Consequence: a gravity placeholder must be labelled as an external background
  or H hypothesis and must not be cited as an M4/M6 result or an emergent-gravity
  prediction.

---

## What is *not* a negative result

The quasicrystal-network / conservative-network-bridge numerical modules added
on 2026-12-26 are self-contained and pass their own regression tests; they do
not depend on NR-1/NR-2/NR-3 and remain usable as verified numerical tools.
