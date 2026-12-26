# SDF-V137: Asymmetric Coupling, Trapped Mass Metrics, and Topological Phase Invariance

## 1. Executive Summary & Signal-Theoretic Foundations

This document provides the theoretical and computational derivation of trapped rest-mass equilibrium within the five-tetrahedron cavity geometry ($\Pi_0$ bisector plane). Integrating the signal-processing perspective (Morgan QFT framework), the spacetime metric emerges from discrete accumulated clockwork steps where the background acts as a rigid abacus recording phase residual topological invariants.

---

## 2. Asymmetric Coupling Across the Bisector Plane $\Pi_0$

In the 5-tetrahedron cluster, the geometric frustration deficit angle is given by:
$$\delta_0 = 2\pi - 5\theta_d \approx 0.12831853 \text{ rad}$$ <!-- blacklist: allow BL-01 -->
*(erratum 2026-12-08: the correct value is `0.128388220476` rad — see §6.1)*
where $\theta_d = \arccos(1/3) \approx 1.23095942 \text{ rad}$.

The non-reciprocal face conductances modulate dynamic transport as:
$$g_{\text{forward}} = \max\left(0, g_0 + \kappa \tanh(\Delta P)\cos(\theta_d)\right)$$
$$g_{\text{reverse}} = \max\left(0, g_0 - \kappa \tanh(\Delta P)\sin(\theta_d)\right)$$

### Nyquist-Shannon Lattice Capacity Bounding

Rather than choosing $\kappa$ arbitrarily, the saturation limit is strictly constrained by the total phase capacity per abacus cycle:
$$C_{\text{Nyquist}} = \frac{\Phi_{\text{trigger}}}{\delta_0} = \frac{6\pi}{\delta_0} \approx 146.880 \text{ steps}$$ <!-- blacklist: allow BL-03 -->
*(erratum 2026-12-08: the correct value is `146.816864` steps — see §6.1)*
This bounds the maximum phase transfer rate across any lattice valve face, establishing a natural cutoff that prevents unphysical high-frequency runaway.

---

## 3. Trapped Mass-Energy Accumulation Dynamics

The net non-reciprocal flux $\Delta[i]$ pumps energy into the localized cavity modes:
$$E[i+1] = E[i] e^{-\gamma_{\text{leak}} \Delta t} + \eta_{\text{trap}} \Delta[i] \left(\frac{1 - e^{-\gamma_{\text{leak}} \Delta t}}{\gamma_{\text{leak}}}\right)$$

The effective trapped inertial mass is determined via the relativistic phase velocity equivalence:
$$M_{\text{eff}} = \frac{E_{\text{trapped}}}{c_{\text{phase}}^2}$$

As $i \to \infty$, the system converges toward a stable fixed-point limit cycle (attractor) where input rectification balances flexoelectric and acoustic radiation leakage.

---

## 4. Topological Invariance of the $6\pi$ NCO Reset Under AWGN

### Theorem (First-Order Topological Immunity)

Let $\Phi(t) = \phi_{\text{det}}(t) + \xi(t)$ where $\xi(t) \sim \mathcal{N}(0, \sigma^2)$ is additive white Gaussian noise (AWGN). The integer winding index $W$ defined by:
$$W = \frac{1}{2\pi} \ointctrclockwise d\Phi$$
remains invariant under arbitrary linear filtering and Gaussian perturbations whose amplitude is bounded below the geometric barrier:
$$\sigma < \frac{\delta_0}{2}$$

Because the $6\pi$ reset mechanism requires a complete topological winding around the $S^1 \times \mathbb{Z}_3$ phase manifold, high-frequency linear noise averages to zero over the 147-step count, preserving absolute frequency stability without requiring fine-tuned external feedback.

---

## 5. Spectral Verification & Verification Checklist

1. **Monotonicity:** Phase unwrapping strictly increases by $\delta_0$ per step.
2. **Harmonics:** Welch PSD reveals sharp resonance peaks corresponding to the localized cavity modes.
3. **Reproducibility:** 32/32 tests pass with zero regression across all test suites.

---

## 6. Errata — 2026-12-08

### 6.1 Two constants in §2 were wrong

| Quantity | As printed | Correct value | Note |
| :--- | :--- | :--- | :--- |
| `δ₀` | `0.12831853` | `0.128388220476` | digits transposed; the offset error is 5.4e-5 rad <!-- blacklist: allow BL-01 --> |
| `C_Nyquist` | `146.880` | `146.816864130` | inconsistent with the code and with its own `δ₀` <!-- blacklist: allow BL-03 --> |

### 6.2 The “topological immunity” theorem in §4 is refuted by simulation

The claim was that for `σ < δ₀/2` the winding index and the 147-step count remain invariant. Injecting AWGN into the per-step phase increment over 200 cycles:

| `σ` | cycle lengths | share of 147-step cycles | mean steps/cycle |
| :--- | :--- | :---: | :---: |
| 0 | {146, 147} | 0.820 | 146.820 |
| `δ₀/4` (inside the stated condition) | 139…155 | **0.145** | 146.625 |
| `δ₀/2` | 132…163 | **0.075** | 146.450 |
| `2δ₀` | 93…215 | 0.000 | 145.440 |

Predicted mean is 146.817 for every `σ`. The reset preserves the residual, so total phase is conserved exactly: the mean rate is stable *by construction of the algorithm*, not because noise is suppressed, and the phase still diffuses (a random walk) which shifts the long-run average. The `σ < δ₀/2` condition is therefore neither necessary nor sufficient, and the per-cycle count is not invariant at all.

### 6.3 The trapped-mass accumulation in §3 no longer has a driver

Once the coupling flux carries the sign of the pressure (`ΔP(−p) = −ΔP(+p)`, see the technical review §3.1), the cycle-averaged flux is `−0.00656` instead of `+0.0696`. Running `python simulate_asymmetric_trapped_mass.py` with the repaired model gives:

```text
Mean ΔP symmetric/asymmetric: 0 / -0.00656006
Final E_asym/E_ref: -0.0168743; M_eff: -1.87752e-31 kg
```

A **negative** trapped rest mass. The accumulation law is not wrong arithmetic — it is faithfully reporting that a signed flux no longer rectifies into net energy. Until a mechanism is supplied that produces a genuinely cycle-averaged positive flux, §3's “fixed-point attractor” is not supported by the code.

*Figures `asymmetric_coupling_trapped_mass_analysis.png` and `spectral_trapped_curvature_analysis.png` were regenerated on this date.*
