# SDF-V137 Cavity NCO Bridge

The bridge couples the existing discrete phase accumulator to a cavity oscillator's fixed propagation delay. `phase_delay(omega, tau)` returns the phase displacement `omega*tau`, wrapped to `[-pi, pi)`. `delay_from_phase` returns the principal signed delay. Frequencies are angular frequencies in rad/s and delays are seconds.

`CavityNCOBridge` preserves the NCO's native trigger and residual behavior. Trigger events are scheduled for delivery after `round(tau*omega/(2*pi))` discrete ticks; each `step()` returns a dictionary containing tick, NCO phase, trigger state, residual, delivered events and phase offset. The delay quantization is a modeling choice: physical delay is mapped to whole cycles using the configured angular frequency.

Run checks with `python -m pytest`. Run a sample using `python scripts/run_cavity_nco_bridge.py --ticks 150 --omega 6.283185307179586 --delay 2`.
