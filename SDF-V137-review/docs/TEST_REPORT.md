# SDF-V137 Verification Report: Topology v2.0 Stability

> **⚠ Historical report (unverified claim).** No log, artifact or script backs the
> "990 passes / 18 iterations" figure below, and on 2026-12-11 the suite did not even collect
> without `-p no:zarr` (see `docs/SDF_V137_Upgrade_Review_2026-12-11.md`, D2). Treat the numbers
> below as an unverified claim; the verified state is recorded in the next section.
> Current verified run (2026-12-17): **109 passed**, `exit=0`.

## Verified current state (2026-12-17)

- **Test suite:** `python -m pytest -q` → **109 passed**, `exit=0`, no warnings.
- **Gates:** `scripts/doc_manifest.py` intact (24 documents, `exit=0`);
  `scripts/blacklist_check.py` clean (14 rules, code + docs, `exit=0`);
  `scripts/parameter_inventory.py` 205 numeric coefficients across 11 modules, `exit=0`.
- **Reproducibility of stability results:** 16 stability/invariant tests
  (`test_sdf_v137_longterm_stability`, `test_stability_bounds`,
  `test_sdf_v137_audit`, `test_invariants`, `test_nonlinear_perturbations`) ran
  in 3 separate processes: `exit=0` each time and byte-identical logs
  (SHA-256 `9bc07732774655b1306379117070a4e5d9449f4160ea5819a88f6a1521eea5c9`).
  A direct 500-cycle simulation ran twice in separate processes with identical
  results (SHA-256 `674bbaebc29a8eb2e3364c1aa0602d4e4430cceb66c06988f3f2d00b6fe5e2a7`,
  cycle lengths `{146, 147}`, final `(147, 0.0729161322379781, 0.06632610633460864)`).
  Re-running `scripts/semicrystal_phase_analysis.py` regenerated
  `results/semicrystal_phase_analysis.json` byte-identically
  (SHA-256 `db8cea007d082ba26d8a6a93cbd648ca35f234c744953a4b09fc9677bd64bb93`).
- **Non-deterministic metric:** the throughput benchmark (`run_lattice_benchmark`) is
  timing-based and not a stability result; it measured 1.96–2.26 MSPS for the vortex
  tracker on an idle machine and 0.54 MSPS while other CPU-heavy scripts ran in parallel.
- **API consistency fix:** `src/__init__.py` now re-exports the canonical
  `GaugeLattice2D` from `src.gauge_dynamics` instead of defining a stale duplicate
  without `set_gauge_field`; `from src import GaugeLattice2D` and
  `from src.gauge_dynamics import GaugeLattice2D` are the same class.

## Historical session (2026-12-11, unverified)

- **Date / Session:** 2026-12-11
- **Environment:** Python 3.12.6 (`.venv_312`), pytest 9.2.0, Windows PowerShell
- **Target Module:** Trihedral Active Edge Coupling & Trapped Metric Simulator (`sdf_v137_trapped_metric.py`)

### Execution Summary

- **Iterations:** 18 consecutive test cycles
- **Tests per Iteration:** 55 unit & integration checks (collected: 55 items)
- **Total Validated Runs:** 990 successful passes ($18 \times 55 = 990$)
- **Status:** **ALL TESTS PASSED SUCCESSFULLY (0 Errors / 0 Failures)**

### Geometric Constants Verified

- Dihedral Angle: $\theta = \arccos(1/3) \approx 1.2309594$ rad
- Angular Deficit: $\delta_0 = 2\pi - 5\theta \approx 0.1283882$ rad
- Sensitivity Parameter: $\xi = \frac{\delta_0}{2\pi} \approx 0.0204336$
