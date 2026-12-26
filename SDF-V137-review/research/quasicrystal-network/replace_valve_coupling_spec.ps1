#requires -Version 5.1
<#
Preview (no files changed):
  .\replace_valve_coupling_spec.ps1
Apply to an existing SDF-V137 checkout:
  .\replace_valve_coupling_spec.ps1 -RepoPath 'C:\research\SDF-V137' -Apply
Optional dry run of the write:
  .\replace_valve_coupling_spec.ps1 -RepoPath 'C:\research\SDF-V137' -Apply -WhatIf
Only docs/SDF_V137_Valve_Coupling_Node.md is replaced. No code is modified.
This script is ASCII; the replacement document is written as UTF-8 without BOM.
#>
[CmdletBinding(SupportsShouldProcess = $true)]
param(
    [Parameter()]
    [string]$RepoPath = '.',
    [Parameter()]
    [switch]$Apply
)
$ErrorActionPreference = 'Stop'

$document = @'
# NODE SPECIFICATION: SDF-V137-NODE-04

## Phase-Dependent Cavity Storage, Delayed Pressure-Wave Feedback and Valve Coupling

- Node ID: `SDF_V137_VALVE_COUPLING_04`
- Parent system: SDF-V137 five-tetrahedral cluster and proposed quasicrystalline substrate.
- Status: Proposed consolidated mechanism specification; not a claim that the complete cycle is implemented or experimentally established.
- Revision basis: Existing project specifications, clarified by the author's mechanism description of 2026-12-17.
- Purpose: State the proposed causal cycle in one place, distinguish its phases and pressure variables, and separate existing equations from constitutive relations not yet specified.

## 1. Scope and provenance

This node describes a proposed storage-and-transfer process with flow inertia, phase-dependent inlet/outlet gating, and finite-delay pressure feedback. It is not equivalent to an instantaneous scalar conductance or passive diffusion on a graph.

The mechanism draws on existing repository descriptions:

- `SDF_V137_Hierarchical_Assembly_and_Quasicrystal_Topology.md`, Phase 3: cavity breathing and sequential phase delays among five tetrahedral cavities; Phase 4: reactive memory.
- Earlier versions of this node specification: internal/external pressure, transferred discharge pressure, inlet/outlet conductances, push-pull response and strain-gradient impedance modulation.
- `SDF_V137_Trapped_Mass_and_Topological_Invariance.md`, section 3 and its errata: a stored-energy variable and a candidate accumulation/leakage law, with known limitations.
- `SDF_V137_Cavity_NCO_Bridge.md`: an existing event-delay representation, not the full pressure-feedback dynamics.
- `SDF_V137_Master_Spec.md`: geometric gap and nominal leakage conventions.

The clarification here connects those components into a causal narrative. It does not retroactively establish the validity of their equations or supply missing numerical coefficients.

## 2. Geometry and distinct meanings of capacity

Retain the local five-tetrahedral geometric baseline:

\[
\theta_d=\arccos(1/3),\qquad
\delta_0=2\pi-5\theta_d\approx0.128388220476\;\mathrm{rad},
\]
\[
\xi=\frac{\delta_0}{2\pi},\qquad
c=\frac{\delta_0-\delta_{\mathrm{eff}}}{\delta_0}.
\]

For the nominal closure range, use `0 <= c <= 1`; any opening beyond the nominal gap is a separately declared extension of that range. The five-tetrahedral assembly is a model premise, not a derivation of the physical substrate.

Three capacities must not be conflated:

1. **Phase-count capacity:** `C_phi = 6*pi/delta_0`, conditional on the existing three-turn NCO trigger premise.
2. **Stored-energy capacity:** the author's proposed finite energy accommodation of a cavity, associated with its volume, narrow internal harmonic band, and admissible deformation/excitation state. Denote this provisionally by `E_cap`. No universal formula such as `E_cap = constant * volume` is asserted here.
3. **Transfer capacity:** the energy or other declared transported quantity that a port/path can pass per declared transition interval. It is not automatically equal to either capacity above.

A finite operating capacity does not by itself prescribe hard clipping, destruction of excess input, or a particular overflow law. In this proposed mechanism, continued inertial flow can instead change pressure, deformation and valve state, transferring the disturbance onward.

## 3. State and causal bookkeeping

The proposed complete unit must distinguish:

- cavity energy `E` and volume `V`;
- internal harmonic phase `phi` and the phase of receiving cavities;
- internal pressure `P_int` and external/confining pressure `P_ext`;
- local pressure differences across each port, distinct from the global forward-drive parameter;
- flow momentum or a corresponding inertial flow state; momentum is not itself energy;
- inlet/outlet states `g_in`, `g_out` in `[0,1]`;
- propagating compression and pressure-deficit disturbances, including their arrival and coupling to the receiving state;
- stored deformation and other energy channels, if those are included in the control volume.

The five-cavity sequence is retained. The inlet region and outlet region are roles in that coupled sequence, not a claim that the entire cluster has only two cavities. The earlier port labels `T_0` and `T_4` identify input/output roles; a complete port-to-cavity and inter-cluster incidence map remains to be specified.

An index `n` may label predecessor-to-successor events. Any continuous `t` used in the inherited response formulas below is an effective parametrization, not an assumption of an external absolute clock. A delay means a causal separation between emission and arrival; its conversion to seconds requires a separate clock map.

## 4. Proposed causal cycle

### 4.1 Intake near the receptive trough

At the receptive trough phase, the inlet is open and the cavity receives input. The flow changes the stored state while the internal harmonic advances. Other cavities can already be occupied and participating in their own phase cycles.

### 4.2 End of filling: inertial continuation and inlet closure

As the receiving cavity approaches its pressure peak, the incoming stream does not stop instantaneously. The momentum of the trailing flow can produce additional compression and pressure rise. In the author's proposed sequence, this pressure response closes the inlet.

This is a phase-dependent end-of-intake process. It must not be represented by an all-cycle rule saying that every increase of pressure always opens the inlet. It also must not be represented by deleting the incoming energy at a numerical ceiling.

### 4.3 Delayed compression-front transfer and outlet opening

Inlet closure launches a pressure disturbance into the coupled structure. It reaches the outlet cavity/region after a nonzero causal delay.

The receiving outlet cavity is not assumed to be empty: it is already filled and cycling. In the proposed operating regime, arrival of the front coincides with a suitable peak phase there and assists outlet opening and discharge after intake filling.

The required phase relationship is an operating hypothesis to be modeled, not something that follows automatically from naming a delay. Local phases, path delay and valve response jointly determine whether a pulse opens, closes or fails to actuate a port.

### 4.4 Discharge and outlet closure

During discharge, stored energy is transferred onward. After depletion of the relevant stored state, the outflow can continue by inertia. The associated pressure deficit/suction closes the outlet in the proposed cycle.

### 4.5 Delayed pressure-deficit return and renewed intake

The pressure-deficit disturbance propagates toward the inlet region. Its arrival during the receptive trough assists inlet reopening and renewed filling. This completes the proposed sequence.

The qualitative sequence is:

`trough/intake -> filling -> peak/inlet closure -> delayed compression front -> outlet opening/discharge -> inertial pressure deficit/outlet closure -> delayed return -> trough/intake`.

This sequence does not require two ports to switch instantaneously or to have exactly opposite time derivatives at every intermediate instant. Transient overlap and both-closed intervals must be determined by the eventual dynamics rather than excluded by an unsupported identity.

## 5. Pressure sign and the inherited push-pull response

The earlier specification defines a pressure-like forward drive:

\[
F_{\mathrm{in}}(t)=\Delta P_{\mathrm{ext}}(t)
 +\kappa_{\mathrm{tr}}\Delta P_{\mathrm{tr}}(t).
\]

Here `Delta P_tr` is the transferred pressure contribution toward the inlet. It must be given a sign convention when an actual geometry is implemented. The name `F_in` does not establish SI force units without an area/normalization map.

The existing candidate response is:

\[
g_{\mathrm{in}}=\operatorname{clip}_{[0,1]}
\left[g_{\mathrm{in},0}+\lambda_{\mathrm{in}}
\tanh\left(\frac{F_{\mathrm{in}}-F_{\mathrm{th}}}{\sigma_F}\right)\right],
\]
\[
g_{\mathrm{out}}=\operatorname{clip}_{[0,1]}
\left[g_{\mathrm{out},0}-\lambda_{\mathrm{out}}
\tanh\left(\frac{F_{\mathrm{in}}-F_{\mathrm{th}}}{\sigma_F}\right)\right].
\]

These equations preserve the earlier phenomenological intake-facilitating response and match the candidate tanh form in `src/sdf_v137_valve_node.py`. The master specification also presents a clipped linear candidate; the two forms should not be described as the same implemented equation.

Interpreting the candidate as a response within the intake-facilitating regime does not make it a complete switched-phase law. Internal peak pressure closing the inlet is not the same variable and stage as an increase in external forward drive facilitating intake. A phase/history-dependent extension must implement this distinction explicitly. No unprovided thresholds or fitted phase windows are introduced in this revision.

## 6. Energy, flow inertia and delayed feedback

There is already an energy-state proposal in `SDF_V137_Trapped_Mass_and_Topological_Invariance.md`; stored energy is not an entirely absent concept in the project. Its errata also identify a problem with using a signed coupling output as an energy injection term.

For a completed implementation, define the control volume and count energy changes without double counting. A suitable bookkeeping requirement, not a new constitutive law, is:

`change in stored energy = energy entering - energy leaving - work delivered to the surroundings`.

The terms must be disjoint. If pressure-wave energy, heat or mechanical work is already included in an outgoing term, it must not be subtracted again. Stored energy must include whichever inertial, internal-mode and deformation channels the chosen control volume actually contains.

In the proposed cycle:

- trailing inflow carries kinetic energy as well as momentum;
- compression can transfer that energy to internal modes/deformation and to a traveling pressure disturbance;
- discharge and the returning pressure-deficit disturbance redistribute energy and momentum through the coupled cavities and substrate;
- signed pressure, phase count and signed scalar transport are not automatically energy in joules.

The existing energy-state proposal should therefore be connected to the valve/inertial states, not replaced by the claim that no storage variable has ever been proposed.

## 7. Strain-gradient modulation and leakage

Retain the earlier optional, phenomenological flexoelectric-like coupling:

\[
P_i^{\mathrm{flexo}}=\mu_{ijkl}\partial_l\varepsilon_{jk}.
\]

The earlier impedance candidates are:

\[
R_{\mathrm{in}}\propto
\left[g_{\mathrm{in}}(1+\beta_{\mathrm{flexo}}
\|\nabla\varepsilon_{\mathrm{in}}\|)\right]^{-1},
\]
\[
R_{\mathrm{out}}\propto
\left[g_{\mathrm{out}}(1-\beta_{\mathrm{flexo}}
\|\nabla\varepsilon_{\mathrm{out}}\|)\right]^{-1}.
\]

These candidates require the relevant factors to remain positive. Their coefficients, units and mapping to a physical substrate are not derived here. The earlier statement associating flattening from approximately 70.53 degrees toward 72 degrees with inlet facilitation remains a proposed geometric interpretation, not an established maximum of a computed strain-gradient field.

Keep the nominal geometric leakage baseline distinct from discharge timing:

\[
\eta_{\mathrm{geom}}=\eta_0(1-\xi c),\qquad \eta_0=1/15.
\]

For `0 <= c <= 1`, this reproduces the master-specification closure convention: increasing closure lowers the nominal geometric leakage factor.

The earlier relation `eta_eff = eta_0 * g_out` is a separate proposed conductance-to-leakage mapping. It equals the geometric expression only when `g_out = 1 - xi*c` in the state being compared. It is not automatically an identity throughout the delayed opening/closing cycle. Do not silently multiply the two factors or equate every intentional discharge with parasitic leakage. A complete implementation must declare which quantity each leakage/output channel represents.

## 8. What existing code does and does not establish

- `sdf_v137_nco_cycle.py` advances the reference phase and retains overshoot at its trigger. It is not a cavity energy/momentum solver.
- `sdf_v137_valve_node.py` contains geometry, nominal leakage and candidate pressure/impedance responses. Those components are relevant but do not assemble the entire cycle by themselves.
- `sdf_v137_cavity_nco_bridge.py` schedules delayed trigger delivery. Delivery alone does not feed a physical pressure wave back into the NCO or valve state.
- `sdf_v137_asymmetric_coupling.py` constrains its coupling coefficient using a parameter named `saturation_limit`. Its output is still proportional to the drive at large drive; it is not a hard energy/throughput ceiling or a storage-and-overflow law.
- A passive scalar graph test of that last function is not a test of the complete mechanism specified in section 4.

Thus distinguish three claims: a component is described in a document; a candidate equation exists; the coupled mechanism is implemented and checked. None implies the next automatically.

## 9. Next implementation and verification targets

Use the cycle above as the mechanism to be formalized, not a list of ideas that the author has not supplied. Remaining quantitative choices include the pressure-energy-volume relation, flow-inertia state, valve transition relation, causal path delays, coupling normalization and exact port incidence. These must be declared as choices rather than inferred uniquely from the angular deficit.

Checks for a coupled implementation should include:

- [ ] Account for the declared stored-energy capacity without silently deleting overflow energy.
- [ ] Reproduce intake closure from inertial overpressure in the appropriate phase.
- [ ] Reproduce outlet actuation from delayed arrival at an already occupied receiving cavity.
- [ ] Reproduce discharge termination and pressure-deficit-assisted inlet reopening.
- [ ] Check how detuning the delay/phase relation changes or destroys the cycle; do not impose successful synchronization by definition.
- [ ] Verify energy and momentum exchange, including waves and the substrate or reservoirs that are modeled.
- [ ] Recover the inherited geometric leakage baseline in its stated comparison regime.
- [ ] Demonstrate a bounded cycle or identify instability; do not assume a limit cycle merely because gating is periodic.
- [ ] Only then test the same unit on specified multi-cavity and quasicrystalline graphs with size, boundary and orientation controls.

This document proposes a mechanism and an implementation target. It does not by itself derive alpha, c, G, galactic rotation curves or horizon behavior, and it does not assert that periodic operation is energy-free.
'@

# Normalize the payload; literal here-string protects LaTeX $ and backslashes.
$document = $document.Replace("`r`n", "`n").TrimEnd([char[]]"`r`n") + "`n"

if (-not $Apply) {
    Write-Output $document
    Write-Warning 'Preview only: no file changed. Add -RepoPath <checkout> -Apply to replace the existing document.'
    return
}

$root = (Resolve-Path -LiteralPath $RepoPath -ErrorAction Stop).ProviderPath
$target = Join-Path -Path $root -ChildPath 'docs/SDF_V137_Valve_Coupling_Node.md'
if (-not (Test-Path -LiteralPath $target -PathType Leaf)) {
    throw "Expected existing node document not found: $target. Supply the SDF-V137 repository root using -RepoPath."
}
$existing = [System.IO.File]::ReadAllText($target)
if ($existing -notmatch 'SDF-V137-NODE-04') {
    throw 'The target does not contain the expected node identifier. Nothing was changed.'
}
if ($PSCmdlet.ShouldProcess($target, 'Replace this document only, using UTF-8 without BOM')) {
    $encoding = [System.Text.UTF8Encoding]::new($false)
    [System.IO.File]::WriteAllText($target, $document, $encoding)
    Write-Host "Updated: $target"
    Write-Host 'No source code or other document was changed.'
    Write-Warning 'If docs/doc_manifest.json tracks this document, its old hash will no longer match. Review the diff and update the manifest through the project procedure; this script does not bypass that check.'
    Write-Host 'Suggested check: git diff -- docs/SDF_V137_Valve_Coupling_Node.md'
}
