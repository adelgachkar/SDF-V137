# SDF-V137 Parameter Provenance Table

**STATUS: DAMAGED / PARTIAL (repaired 2026-12-11).**
The 2026-12-11 merge commit (`90cd9e5`) replaced this file with a 9-line fragment that contained a
raw control character (an `ESC` byte inside the `\eta_0` row) and truncated LaTeX ranges
(`0 1$` instead of `$[0,1]$`). The full table — the one `SDF_V137_Contradictions_and_Gaps.md`
cites at lines 143 and 158, including the "29 free coefficients / 0 constrained / 0 machine-readable
tags" census — is **not recoverable from git history**: it exists in no commit.

What follows is the honest remainder: the rows that survived, re-typed correctly, plus an explicit
reconstruction checklist. Do not cite this file as a complete provenance table until that checklist
is closed.

**Legend — provenance tags:** `G` = geometry-derived (no freedom), `P` = premise,
`H` = structural hypothesis, `T` = tuned to a target, `FIT` = fitted to data.

| Symbol | Code identifier | Dimension | Origin / status | Tag | Valid range |
| :--- | :--- | :--- | :--- | :---: | :--- |
| $\eta_0$ | `eta_0` | 1 | Combinatorial / energy-equipartition hypothesis: $\eta_0 = \frac{2}{30} = \frac{1}{15} \approx 0.066667$. Microscopic derivation pending. | **H** | $[0, 1]$ |
| $\chi$ | `chi` | 1 | Phenomenological curvature-pressure feedback coupling. Uncalibrated after the 2026-12-08 sign fix; code uses neutral placeholder `0.0` with interval `(0.0, 0.2)` until recalibrated (see `Negative_Results.md` NR-3). | **H** | $[0.0, 0.2]$ |
| $\xi$ | `xi` | 1 | Topological deficit ratio: $\xi = \delta_0 / 2\pi \approx 0.0204336$. Derived from geometry. | **G** | $[0, 0.1]$ |
| $\theta_d$ | `THETA_D` | rad | Tetrahedral dihedral angle $\arccos(1/3)$. Canonical definition in `src/sdf_v137_constants.py`. | **G** | $(0, \pi)$ |
| $\delta_0$ | `DELTA_0` | rad | Fivefold closure deficit $2\pi - 5\theta_d$. Canonical definition in `src/sdf_v137_constants.py`. | **G** | $(0, 2\pi)$ |
| $N_{\rm turns}$ | `THRESHOLD_TURNS` | turn | Three full phase turns accumulated before the $6\pi$ purge. Explicit structural hypothesis. | **H** | $(0, \infty)$ |
| $\Phi_0$ | `PHI_0` | rad | $2\pi N_{\rm turns}/\delta_0$; derived from `G` and `H` constants. | **G** + **H** | $(0, \infty)$ |
| $\alpha_0^{-1}$ | `ALPHA_INV_MODEL` | 1 | $(14/15)\Phi_0 \approx 137.0290732$. Depends on geometry and the 3-turn hypothesis only; no `T`/`FIT` input. | **G** + **H** | $(0, \infty)$ |

## Machine-readable registry (2026-12-26, R1–R5)

- `src/sdf_v137_constants.py` is now the single source of truth for the duplicated
  constants `THETA_D`, `DELTA_0`, `XI`, `THRESHOLD_TURNS`, `ETA_0`, `ALPHA_MODE`,
  `PHI_0`, `ALPHA_INV_MODEL`, `ALPHA_MODE`, `VORTEX_SCALE`, `CHI_DEFAULT`
  (`CHI_INTERVAL = (0.0, 0.2)`), `CAVITY_LENGTH`, `G_NEWTON` and `C_LIGHT`.
  Model modules import these instead of retyping literals.
- `src/sdf_v137_provenance.py` stores a tag, origin, unit and valid range for each
  canonical constant and exposes `field(...)` so every field of `Geometry`,
  `PhenomenologicalParameters`, `NCOParameters` and `ValveParameters` carries
  `metadata["provenance"]`.
- `tests/test_sdf_v137_constants_provenance.py` checks that the full dependency
  closure of `ALPHA_INV_MODEL` uses only `G`/`P`/`H` tags (never `T` or `FIT`).
- R3 (2026-12-26): the four chiral weights and bisector bias derive from the single
  `VORTEX_SCALE = 0.05` field (`ValveParameters.vortex_scale`), with shape ratios
  8/5, 2/5, 1, 1. R5: `ALPHA_MODE = round(ALPHA_INV_MODEL)` makes the alpha/mode loop explicit.
- Still open: inline function defaults and plotting literals in the remaining
  inventory targets are not yet machine-tagged.

## Reconstruction checklist (open)

The parameters below all exist in code and are counted by `scripts/parameter_inventory.py --strict`
(204 numeric literals across 11 modules), but have **no provenance row**: they were lost with the
truncated file. Each needs a tag, a dimension and a range before the M3 gate in
`SDF_V137_Maturity_Roadmap.md` can honestly be called passed.

- [ ] `src/sdf_v137_nco_cycle.py`: `threshold_turns = 3`, `phi_bare_documented`, `jitter_documented`
- [ ] `src/sdf_v137_asymmetric_coupling.py`: `KAPPA_MAX`, `shear_coupling`, `saturation_limit`, vortex weights `0.08 / 0.02 / 0.05 / 0.05`
- [ ] `src/sdf_v137_cycle_simulator.py`: `drive_amplitude`, `pressure_bias`, `chi_geometry`, `max_steps`
- [ ] `sdf_v137_trapped_metric.py`: `stiffness`, `efficiency`, `amplitude`, `mode = 137`, `closure`, `quality_factor = 1e6`, `temperature = 300`
- [ ] `simulate_asymmetric_trapped_mass.py`: `GAMMA_LEAK`, `BETA_DISPERSION`, `E_REF`, `N_CYCLES`
- [ ] `sdf_v137_feedback_curvature.py`: `beta_flexo`, `alpha`, `gamma`, `static_dp`, `samples_per_cycle`

## Rules that still hold

- Any new free coefficient requires a row here **before** it appears in a predictive formula (**PB-02**).
- A value "matched to 137.036" may never be labelled derived (**PB-03**).
- `0.044175 rad` is not a parameter: it is a rejected legacy constant, kept only so
  `scripts/audit_delta0_discrepancy.py` can demonstrate its rejection.
