# PRED-001 — Pre-registration: second-order correction to α⁻¹

**Written:** 2026-12-11, before any of the numbers below were evaluated.
**Author of the pre-registration:** the modelling session that produced
`docs/SDF_V137_Upgrade_Review_2026-12-11.md`.
**Status of this file: LOCKED.** The candidate set, the formulae and the pass criterion are
fixed here. The evaluation script (`scripts/verify_alpha_second_order.py`) may compute them, but
no formula may be added, removed or retuned after this file's SHA-256 is recorded in
`docs/predictions/PRED-001-results.md`. This file contains **no** evaluated numbers on purpose:
the point of the lock is that the arithmetic comes afterwards.

---

## 1. Question

`SDF_V137_Maturity_Roadmap.md` §هـ and `SDF_V137_Contradictions_and_Gaps.md` G2 record the single
open number of the whole framework:

| quantity | value | source |
| :--- | :--- | :--- |
| model base | α⁻¹₀ = (14/15)·(6π/δ₀) | `structural_alpha_inverse()` in `sdf_v137_trapped_metric.py` |
| target | 137.035999084 | CODATA 2022 |
| gap | **+0.0069259** in α⁻¹ | (target − model) |

The gap is a *second-order* claim: the framework already fixes the first-order screening
`(1 − η₀)` with η₀ = 2/30. Can a **second-order term built only from quantities the framework
already defines** reproduce +0.0069259?

The rule that makes this a test and not a fit: **no new number may be introduced.** Only
quantities that already exist in the code or in the 22-item specification may appear, and each
candidate must be a *mechanism with a stated justification* — not a monomial chosen after looking
at the target.

## 2. Locked inputs (all already in the repository)

| symbol | value | tag | where it lives |
| :--- | :--- | :---: | :--- |
| θ_d | arccos(1/3) | G | `tetrahedral_dihedral_angle()` |
| δ₀ | 2π − 5θ_d | G | `deficit_angle()` |
| ξ | δ₀/2π | G | `strain_fraction()` |
| Φ₀ | 6π/δ₀ | G/P | `bare_phase_capacity()` |
| η₀ | 2/30 | H | `NCOParameters` / Item 3 |
| w | 5θ_d/2π | G | `winding_parameter()` |
| ρ | frac(Φ₀) | G | `theoretical_147_fraction()` (0.816864) |
| ε* | 0.0757 | T | Item 11 (`SDF-V137 … Perturbative Correction`) |
| χ | 0.03 | T | `chi` in `sdf_v137_feedback_curvature.py` |

`ε*` and `χ` are tagged **T** (tuned). They are allowed to appear because they already exist, but
a candidate that needs them inherits their status and is reported separately: a hit built on a
tuned number is not evidence of derivation.

## 3. Locked candidate set (six mechanisms, no free constants)

Every candidate is written as `Δα⁻¹ = f(inputs)` with no dimensionless prefactor that was not
already in the framework. The "mechanism" column is the justification; the "why this term"
column explains why the *order* is second, not arbitrary.

| id | mechanism | formula | why this order | tags used |
| :--- | :--- | :--- | :--- | :--- |
| **C1** | Two-port multiple scattering: the screening `(1 − η₀)` is the first Born term of a two-port reflection series; truncating the series at second order adds the square of the same port fraction. | Δ = Φ₀·η₀² | second Born term of the same series that produced `(1 − η₀)` | G,H |
| **C2** | Elastic back-reaction of the disclination strain on the phase capacity: the lapse enters as `1/√(1 − ξ²) ≈ 1 + ξ²/2`. | Δ = α⁻¹₀·ξ²/2 | the lapse is the only place a strain-squared term can enter with no new constant | G |
| **C3** | Peristaltic flux drives the back-reaction (Items 14–15): flux amplitude `ε²/(1−ε²)` scaled by the pentagonal factor 1/5 multiplies the base coupling. | Δ = α⁻¹₀·(ε*²/(1−ε*²))/5 | ⟨Q⟩ in Item 14 is intrinsically second order in ε; 1/5 is Item 15 | G,T |
| **C4** | Arc-versus-chord: the phase accrued per step is the chord of the disclination arc, `2 sin(δ₀/2)`, not the arc `δ₀`; expanding gives `Φ₀(1 + δ₀²/24 + …)`. | Δ = α⁻¹₀·δ₀²/24 | first non-zero geometric correction in the deficit itself | G |
| **C5** | Nyquist cell: the sampler can only close in whole steps, `N = ⌈Φ₀⌉`, so the smallest second-order discrete quantity available to the coupling is one cell squared, `1/Φ₀²`. | Δ = α⁻¹₀/Φ₀² | the only second-order term produced by the discretization itself | G,H |
| **C6** | Item 18 screening law at the attractor strain: `δ_eff = δ₀(1 − χ·ε*)`, evaluated once (no iteration), with the coupling scaling linearly in the deficit. | Δ = α⁻¹₀·χ·ε* | first-order in χ but second-order in the framework (a strain-induced correction to a derived constant) | G,T |

Deliberately **excluded**, and why:

- **The ceiling itself**, `(14/15)(147 − Φ₀) = 0.171`: this is a counting convention, not a
  correction; including it would let the rounding of a convention masquerade as physics.
- **`1/Φ₀` alone**, `(14/15)/Φ₀ ≈ 0.00636`: it is the *first*-order discrete term. It is so close
  to the target that the temptation to relabel it "second order" is the exact failure mode this
  pre-registration exists to prevent. It is reported in the results as a **near-miss reference
  point**, not as a candidate.
- **Anything containing 137, 0.006926 or 137.036** on the right-hand side. A correction that
  contains the target is not a prediction.

## 4. Locked pass criterion

A candidate **passes** iff

```
|Δ_model − 0.0069259| ≤ 1.0e-6
```

i.e. it must reproduce the gap to 0.014 % of the gap, which is roughly the precision at which the
base value itself is quoted (137.0290732 has 1e-7 absolute resolution). The verdict for the
framework is:

- **PASS (M4)** if at least one candidate that uses only `G` and `P` quantities passes;
- **PARTIAL** if only a candidate that consumes a `T` quantity (`ε*` or `χ`) passes — that is a
  two-parameter fit, not a derivation, and must be reported as such;
- **FAIL** if none passes.

A FAIL is a legitimate, reportable result: it is the framework's first falsifiable statement, and
`SDF_V137_Maturity_Roadmap.md` §هـ already lists "نرسید → ابطالِ تمیز" as success.

## 5. Lock procedure

1. This file is committed (or, in this session, hashed with SHA-256) **before** the evaluation
   script exists in its final form.
2. The hash is written into `docs/predictions/PRED-001-results.md` together with the evaluated
   table.
3. `tests/test_sdf_v137_alpha_second_order.py` locks the evaluated numbers, so neither the
   formulas nor the arithmetic can drift silently afterwards.
