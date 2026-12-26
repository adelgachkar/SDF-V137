# Analytical Model of Five-Tetrahedra Cluster Dynamics and Stability (`SDF-V137`)

## Abstract & Physical Domain Definition

This document provides the formal narrative and physical grounding for the dynamical behavior of a five-cell regular tetrahedral cluster arranged around a shared axial spine (active edge) and coupled to an external fluidic/wave medium via directional conduits.

To ensure rigorous physical consistency, the system is modeled as an **open thermodynamic system undergoing cyclic momentum, mass, and reactive energy exchange**. Center-of-mass displacements and momentum shifts are fully balanced by the surrounding medium and exhaust fluxes, preserving global conservation laws.

---

## 1. Geometric Topology and Intrinsic Pre-Strain ($\delta_0$)

* **Cluster Configuration:** Five identical regular tetrahedra share a single linear edge (the active spine/trihedral interface).
* **Dihedral Angle Deficit:** The dihedral angle of a regular tetrahedron is:
  $$\theta_D = \arccos\left(\frac{1}{3}\right) \approx 70.528779^\circ \approx 1.2309594\text{ rad}$$
  Arranging five regular tetrahedra sharing a common edge yields a spatial closure deficit:
  $$\delta_0 = 2\pi - 5\theta_D \approx 0.12838822\text{ rad} \approx 7.356107^\circ$$
* **Physical Manifestation:** Because the five tetrahedra cannot close flatly in Euclidean 3-space without deformation, $\delta_0$ induces an intrinsic geometric pre-strain field across the boundary facets. This pre-stress establishes a spatial anisotropy and non-linear constitutive response under periodic acoustic/hydraulic drive.

---

## 2. Five-Tick Zero Dead-Time Pumping Regime

The operational cycle of the cluster is discretized into a 5-tick cyclic sequence, mapped to the phase evolution of the coupled Numerically Controlled Oscillator (NCO):

1. **Intake Ticks (Ticks 1 & 2):** Inflow ingestion through asymmetric check-valve ports into adjacent tetrahedral chambers, accompanied by local elastic strain accumulation.
2. **Transition Ticks (Ticks 3 & 4):** Transient isolation, hydrostatic stress redistribution across boundary facets, and cavity-to-NCO phase tracking ($\Delta\Phi_{\text{bridge}}$).
3. **Exhaust Tick (Tick 5):** High-momentum directed discharge via active exhaust nozzles.

* **Zero Dead-Time Continuity:** With a relative inter-chamber phase offset of $2\pi/5$, the exhaustion of one chamber overlaps constructively with the intake and pressurization of subsequent chambers. This eliminates dynamical stagnancy and maintains continuous phasor progression.

---

## 3. Zero-DC Symmetry and Ratchet-Driven Stability

Periodic cyclic actuation typically risks secular drift (uncontrolled baseline creep of mass or structural stress).

* **First-Order Equilibrium:** The oscillatory vibrational force vector along the active spine satisfies a strict Zero-DC condition over one fundamental period $T$:
  $$\langle \mathbf{F}_{\text{vibrational}}(t) \rangle_T = \frac{1}{T}\oint_{0}^{T} \mathbf{F}(t)\,dt = 0$$
* **Ratchet Effect via Non-Linear Rectification:** While first-order net forces average to zero, the directional asymmetry of the valve conductances and time-reversal symmetry breaking during transition ticks yield non-vanishing second-order convective terms:
  $$\langle \mathbf{v} \cdot \nabla \mathbf{v} \rangle_T \neq 0$$
  This rectifies the oscillatory wave action into directed, usable cyclic work without accumulating destructive static residual pre-strains.

---

## 4. Centroid Orbit and Momentum Conservation

* **Centroid Trajectory:** Mass redistribution and dynamic pressure waves induce an orbital motion of the cluster's structural centroid $\mathbf{R}_{\text{CM}}(t)$. The presence of the angular defect $\delta_0$ perturbs circular symmetry into an elliptical/spiral locus.
* **Global Momentum Balance:** In strict compliance with Newtonian mechanics and fluid dynamics, the cluster does not exhibit closed-loop reactionless propulsion. The cluster's net motion is reaction-coupled to the working fluid:
  $$\frac{d}{dt}\left( M_{\text{cluster}}\mathbf{V}_{\text{CM}} + \mathbf{P}_{\text{fluid/exhaust}} \right) = \mathbf{F}_{\text{external}} = 0$$
  Centroid excursion represents dynamic elastic recoil and momentum transfer against the exchanged fluid stream, mitigating inertial resistance at the onset of each cycle tick.

---

## 5. Geometric Phase ($\Phi_{\text{Berry}}$) as Reactive Impedance

The closed-loop adiabatic excursion of deformation parameters across the five-step configuration manifold generates an effective Berry phase:
$$\Phi_{\text{Berry}} = \oint_{\mathcal{C}} \mathbf{A}(\mathbf{R}) \cdot d\mathbf{R}$$

* **Effective Geometric Force:** The gradient of this geometric connection acts as a non-dissipative, Lorentz-like gauge force on the structural degrees of freedom:
  $$\mathbf{F}_{\text{geom}} = \dot{\mathbf{R}} \times \mathbf{\Omega}_{\text{Berry}}$$
  where $\mathbf{\Omega}_{\text{Berry}} = \nabla_{\mathbf{R}} \times \mathbf{A}$ represents the Berry curvature tensor.
* **Reactive Energy Recirculation:** Because $\mathbf{F}_{\text{geom}} \perp \dot{\mathbf{R}}$, the geometric coupling performs zero net thermodynamic work ($\mathbf{F}_{\text{geom}} \cdot \dot{\mathbf{R}} = 0$). Instead, it acts as a lossless reactive mechanical impedance—storing kinetic energy during rapid exhaust phases and releasing it during transition ticks to overcome static inertia.

---

## 6. Implementation & Code Traceability

This conceptual model is numerically verified across core modules in the `SDF-V137` repository:

* **Geometry & Deficit:** Implemented and audited in `scripts/audit_delta0_discrepancy.py` and `tests/test_sdf_v137_audit.py`.
* **5-Tick Cycle & Drift Suppression:** Evaluated in `src/sdf_v137_cycle_simulator.py` and `src/sdf_v137_nco_cycle.py`.
* **Asymmetric Valve & Non-linear Coupling:** Modeled in `src/sdf_v137_valve_node.py` and `src/sdf_v137_asymmetric_coupling.py`.
* **Cavity Phase Dynamics & Bridge:** Captured in `src/sdf_v137_cavity_nco_bridge.py` and verified via `tests/test_sdf_v137_cavity_nco_bridge.py`.
