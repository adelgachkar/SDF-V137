# SDF-V137 Verification Report: Topology v2.0 Stability

> **⚠ Historical report (unverified claim).** No log, artifact or script backs the
> "990 passes / 18 iterations" figure below, and on 2026-12-11 the suite did not even collect
> without `-p no:zarr` (see `docs/SDF_V137_Upgrade_Review_2026-12-11.md`, D2). Treat the numbers
> below as an unverified claim; the verified state is recorded in the next section.
> Current verified run (2026-12-17): **109 passed**, `exit=0`.

## Verified current state (2026-12-26)

- **Test collection:** `python -m pytest --collect-only -q` collects **1534 tests in 80 files**, `exit=0`.
- **Executed suites:** the 886 original project tests passed in a full single-process run before the research batch was added;
  the 26 research test modules (641 tests + subtests) passed individually; after the R1–R5 changes the 12 affected core modules
  passed together (**72 passed**, `exit=0`).
- **Running total note:** a single end-to-end run of all 1534 tests was not completed in this session because the heaviest research
  modules alone take several minutes each; this is a runtime limitation, not a collection failure.
- **Gates (verified 2026-12-26):**
  - `python scripts/doc_manifest.py` -> documentation intact (24 files, `exit=0`), refreshed after deliberate doc edits.
  - `python scripts/blacklist_check.py` -> clean (14 rules, code + docs, `exit=0`).
  - `python scripts/parameter_inventory.py --strict` -> 0 dead defaults, `exit=0`.
- **R1/R2 constants and provenance:** `src/sdf_v137_constants.py` is the single source of duplicated constants;
  `src/sdf_v137_provenance.py` stores machine-readable tags and `tests/test_sdf_v137_constants_provenance.py` locks the
  `alpha^-1` dependency closure to `G`/`H` inputs only.
- **Negative results:** trapped mass remains negative over the whole range and PRED-001 FAIL is recorded in
  `docs/Negative_Results.md` (NR-1, NR-2); `chi` feedback is uncalibrated and left at neutral `0.0` with interval `(0.0, 0.2)` (NR-3).
- **R6 continuum limit (2026-12-26):** `scripts/continuum_limit_r6.py` written and recorded in `results/continuum_limit_r6.json`;
  `tests/test_sdf_v137_continuum_limit.py` passes (12 tests, `exit=0`). Verdict `NOT_ATTAINED` (NR-4): no physical `delta_0 -> 0`
  sequence (`N=5` is the closest integer, `N=6` overcloses), formal `delta_0 -> 0` makes `alpha^-1` diverge and the model Casimir
  pillar vanish relative to the standard law, and no core formula has a lattice-spacing/system-size parameter. See
  `docs/SDF_V137_Continuum_Limit_R6.md`.
- **R8 independent reproduction (2026-12-26):** `requirements.lock.txt` (17 pinned packages, 478 SHA-256 hashes, CPython 3.12),
  `scripts/reproduce_r8.py` + `scripts/reproduce.sh` and `tests/test_sdf_v137_reproduce_r8.py`. Verified in quick mode on a fresh
  clone with a fresh venv: `--require-hashes` install succeeded, versions matched the lock, `pip check` clean, all three
  deterministic scripts regenerated artifacts matching the committed JSON/PRED-001 files, all five gates passed, and 70 tests
  passed (`R8 PASS`, 330.8 s). The full 1534-test single-process run was not repeated in this session; M7 therefore remains partial
  until a full run is recorded.
- **R8 recorded artifact (2026-12-26):** [results/reproduction_r8.json](../results/reproduction_r8.json) — the machine-readable
  report written by `python scripts/reproduce_r8.py --quick` (rerun without `--quick` for the full 1534-test suite). It records
  the cloned commit `05073798a236`, `source_dirty=false`, lock SHA-256 `4b997951…596205d` (17 packages), every installed
  version vs. lock, `pip check`, the three deterministic script runs, the four regenerated artifacts (all matching), the five
  gates (all `exit=0`), and the 70-test quick subset (`exit=0`, `R8 PASS`, 310.5 s). The artifact is guarded by
  `tests/test_sdf_v137_reproduce_r8.py::TestRecordedR8Artifact`.
- **Gravity placeholder audit (2026-12-26):** `scripts/gravity_placeholder_audit.py` and
  `tests/test_sdf_v137_gravity_placeholder.py` recorded `results/gravity_placeholder_audit.json` with verdict
  `PLACEHOLDER_ONLY` (NR-5): only an externally supplied background field (the existing affine gravity helper) is
  possible; no internal/emergent gravity mechanism is supported. The trapped-metric lapse has no mass argument or
  `G_NEWTON`; the spectral `g_00` proxy uses a hard-coded positive mass `1.9909e-30 kg` while the 100-cycle
  simulation ends at `-1.8775e-31 kg` (ratio `10.60`, opposite sign) and has no backreaction. See
  `docs/SDF_V137_Gravity_Placeholder_Audit.md`.
- **Reproducibility of earlier stability results (2026-12-17):** 16 stability/invariant tests ran in 3 separate processes with
  `exit=0` and byte-identical logs (SHA-256 `9bc07732774655b1306379117070a4e5d9449f4160ea5819a88f6a1521eea5c9`); a 500-cycle simulation
  reproduced identically (SHA-256 `674bbaebc29a8eb2e3364c1aa0602d4e4430cceb66c06988f3f2d00b6fe5e2a7`).
- **Non-deterministic metric:** `run_lattice_benchmark` is timing-based and not a stability result (measured 1.96–2.26 MSPS idle,
  0.54 MSPS under parallel CPU load).

- **Verified snapshot (2026-12-26):** `docs/Negative_Results.md` NR-1..NR-3 and `docs/SDF_V137_Parameter_Provenance.md`
  are registered in the documentation manifest; `SDF-V137-review/` is published on main as a frozen snapshot.
- **Documentation gates note:** deliberate doc edits refresh the manifest with `python scripts/doc_manifest.py --update`;
  the prior verified run is retained below for history.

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
