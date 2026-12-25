"""Read-only causal diagnosis of the existing P2 D/E flux discrepancy.

M_f e'' + K_f e = r, e=q_f-T q_c, r=f_f-M_f T q_c''-K_f T q_c.
The mass-normalized, ALL-MODE retarded Green operator reconstructs the signed
half-edge FLUX difference, not a fitted/corrected solution. Residuals are NOT
new physical sources, EM currents, loss, or a constitutive law for an SDF wall.
No assembler, source, initial history, observable, threshold or cap is changed.
"""
import json
import numpy as np
from numpy.polynomial.legendre import leggauss
import p2_port_receiver_resolution as baseline

pulse = baseline.pulse
bridge = baseline.bridge
BLOCK = 16
PANELS_PER_DURATION = 128
ORDERS = (8, 16)
GROUP_NAMES = ('paired_face_coordinate', 'receiver_plus', 'receiver_minus',
               'shared_transfer_coordinate', 'gap_port_coordinates')


def allocation_plan(memory_budget=baseline.p2.MAX_BUDGET):
    """Keep the old worst-case reservation AND add bounded diagnostic storage."""
    plans = {k: baseline.p2.allocation_plan(32, *baseline.CONFIGURATIONS[k], memory_budget)
             for k in ('D', 'E')}
    nc = plans['D']['coordinates']; nf = plans['E']['coordinates']
    extra = 8*(32*BLOCK*nf + 4*nf*nc + 2*nf*nf +
               8*1025*(1+len(pulse.OBSERVABLES)))
    estimate = max(p['working_set_policy_bytes'] for p in plans.values()) + extra
    if estimate > memory_budget:
        raise ValueError('Residual-trace working-set policy exceeds budget before assembly')
    return dict(existing_case_plans=plans, diagnostic_workspace_bytes=extra,
                working_set_policy_bytes=estimate, memory_budget_bytes=memory_budget,
                block_size=BLOCK, note='Planning heuristic, not an OS or Windows peak-memory guarantee.')


def coordinate_groups(model):
    n = model['receiver_n']; size = model['size']
    slices = (slice(0, 1), slice(1, n), slice(n, 2*n-1),
              slice(2*n-1, 2*n), slice(2*n, size))
    return dict(zip(GROUP_NAMES, slices))


def half_flux_row(model):
    return model['injection_map'][:model['n']//2].sum(axis=0)


def prepare_pair(coarse, fine, initial=None, force=None):
    """Use an exact trial-space lift, NOT a projection/reset of evolving states.

    Optional initial data belong to the coarse initial-value problem; the SAME
    initial field, including circulating velocity and pressure content, is
    embedded in the fine space. The fixed D/E study uses the old rest state.
    """
    lift = baseline.trial_prolongation(fine, coarse)
    pc = pulse.prepare(coarse, initial)
    ci = pc['initial']
    fi = bridge.initial_state(fine, lift@ci['q'], lift@ci['v'], ci['initial_pressures'])
    pf = pulse.prepare(fine, fi)
    h = half_flux_row(fine); hc = half_flux_row(coarse)
    mismatch = float(np.max(abs(h@lift-hc)))
    if mismatch > 1e-12*max(1., float(np.max(abs(hc)))):
        raise ValueError('Half-edge functional does not pull back to the original readout')
    lifted_modes = lift@pc['modes']
    return dict(coarse=pc, fine=pf, lift=lift, lifted_modes=lifted_modes,
                mass_modes=fine['M']@lifted_modes,
                stiffness_modes=fine['K']@lifted_modes,
                constant_force=bridge.load(fine, fi['initial_pressures']),
                force=pulse.Pulse() if force is None else force,
                h=h, h_modes=h@pf['modes'], groups=coordinate_groups(fine),
                functional_pullback_absolute=mismatch)


def build_pair(degree=3, memory_budget=baseline.p2.MAX_BUDGET):
    plan = allocation_plan(memory_budget)  # ALL checks precede either builder.
    coarse = baseline.p2.build_quadratic_bridge(32, *baseline.CONFIGURATIONS['D'],
                                              degree=degree, memory_budget=memory_budget)
    fine = baseline.p2.build_quadratic_bridge(32, *baseline.CONFIGURATIONS['E'],
                                            degree=degree, memory_budget=memory_budget)
    return prepare_pair(coarse, fine), plan


def _block_times(times):
    t = pulse._times(times)
    if len(t) > BLOCK:
        raise ValueError('Use bounded time blocks, at most 16 observations')
    return t


def _residual(context, t, coarse_modal=None):
    z, _, zdd = (pulse.modal_state(context['coarse'], t, context['force'])
                 if coarse_modal is None else coarse_modal)
    r = (context['constant_force'][None, :] -
         zdd@context['mass_modes'].T - z@context['stiffness_modes'].T)
    r[:, 0] += context['force'].force(t)
    return r


def residual_samples(context, times):
    return _residual(context, _block_times(times))


def velocity_green(prepared, lags, readout):
    """h V cos(Omega*lag) V.T, zero for negative lag; zero modes INCLUDED."""
    lag = np.asarray(lags, dtype=float); h = np.asarray(readout, dtype=float)
    if lag.ndim != 1 or len(lag) > BLOCK or not np.isfinite(lag).all():
        raise ValueError('Finite one-dimensional lag block of length <=16 required')
    if h.shape != (prepared['model']['size'],) or not np.isfinite(h).all():
        raise ValueError('Finite readout matching the model required')
    modes = prepared['modes']
    result = (np.cos(np.maximum(lag, 0.)[:, None]*prepared['omega']) * (h@modes))@modes.T
    result[lag < 0.] = 0.
    return result


def error_samples(context, times):
    t = _block_times(times); force = context['force']
    coarse = pulse.modal_state(context['coarse'], t, force)
    zf, vf, af = pulse.modal_state(context['fine'], t, force)
    modes = context['fine']['modes']; lifted = context['lifted_modes']
    eq = zf@modes.T - coarse[0]@lifted.T
    ev = vf@modes.T - coarse[1]@lifted.T
    ea = af@modes.T - coarse[2]@lifted.T
    r = _residual(context, t, coarse)
    fine = context['fine']['model']
    energy = .5*np.sum((ev@fine['M'])*ev + (eq@fine['K'])*eq, axis=1)
    return dict(q=eq, v=ev, a=ea, residual=r, energy=energy,
                residual_work_rate=np.sum(ev*r, axis=1), flux_error=ev@context['h'],
                equation_residual=ea@fine['M'].T + eq@fine['K'].T-r)


def causal_reconstruction(context, observation_time, order=16):
    """Signed adjoint-weighted residual history for ONE physical observation.

    Quadrature is predeclared, split at forcing endpoints, never fitted to the
    flux error. The residual uses ONLY the coarse trajectory and fine operators.
    Fine trajectories enter only the separate error-energy balance check.
    """
    t = bridge.base._real(observation_time, 'observation time')
    force = context['force']
    if not 0. <= t <= force.start+2*force.duration:
        raise ValueError('Observation outside the declared nonnegative two-duration window')
    if isinstance(order, bool) or not isinstance(order, int) or order not in ORDERS:
        raise ValueError('Predeclared quadrature orders are 8 and 16')
    if t == 0.:
        return dict(time=t, order=order, predicted_flux_error=0., contributions={k: 0. for k in GROUP_NAMES},
                    residual_work=0., bins=[])
    edges = np.unique(np.r_[np.arange(0., t, force.duration/PANELS_PER_DURATION), t,
                            [x for x in (force.start, force.start+force.duration) if 0. < x < t]])
    x, w = leggauss(order); totals = np.zeros(len(GROUP_NAMES)); work = 0.; bins = []
    for left, right in zip(edges[:-1], edges[1:]):
        if right <= left:
            continue
        nodes = (left+right)/2+(right-left)*x/2; weights = (right-left)*w/2
        residual = residual_samples(context, nodes)
        green = velocity_green(context['fine'], t-nodes, context['h'])
        values = np.array([float(weights@np.sum(green[:, sl]*residual[:, sl], axis=1))
                           for sl in context['groups'].values()])
        totals += values
        error = error_samples(context, nodes)
        increment_work = float(weights@error['residual_work_rate']); work += increment_work
        bins.append(dict(begin=float(left), end=float(right), signed_flux_contribution=float(values.sum()),
                         coordinate_contributions=dict(zip(GROUP_NAMES, map(float, values))),
                         residual_work=increment_work))
    return dict(time=t, order=order, predicted_flux_error=float(totals.sum()),
                contributions=dict(zip(GROUP_NAMES, map(float, totals))),
                residual_work=work, bins=bins)


def residual_history_summary(context, times):
    t = pulse._times(times); peak = -1.; peak_time = 0.; pullback = 0.; equation = 0.
    for start in range(0, len(t), BLOCK):
        block = t[start:start+BLOCK]; values = error_samples(context, block)
        r = values['residual']; magnitudes = np.max(abs(r), axis=1)
        k = int(np.argmax(magnitudes))
        if magnitudes[k] > peak:
            peak = float(magnitudes[k]); peak_time = float(block[k])
        pullback = max(pullback, float(np.max(abs(r@context['lift']))))
        equation = max(equation, float(np.max(abs(values['equation_residual']))))
    return dict(residual_covector_max_absolute=peak, residual_covector_peak_time=peak_time,
                galerkin_pullback_absolute=pullback,
                galerkin_pullback_relative=pullback/peak if peak > 0. else None,
                error_equation_absolute=equation,
                error_equation_relative=equation/peak if peak > 0. else None,
                note='Covector-coordinate norms are not physical energy shares or unique source locations.')


def _compact_case(prepared, times, dense_times, force):
    trace = pulse.simulate(prepared, times, force)
    compact = {key: trace[key].copy() for key in ('time', *pulse.OBSERVABLES)}
    diagnostics = {key: trace[key] for key in (
        'energy_work_relative', 'work_refinement_relative', 'pressure_match_absolute', 'pressure_scale',
        'gap_power_identity_absolute', 'mechanical_force_identity_absolute', 'content_identity_absolute',
        'relative_squeeze_peak', 'relative_pressure_peak')}
    model = prepared['model']
    recovered = baseline.factorial.recover_half_edge_flux(model, trace['v'])
    scale = float(np.max(abs(trace['half_edge_flux'])))
    diagnostics['half_flux_recovery_relative'] = float(np.max(abs(recovered-trace['half_edge_flux'])))/scale if scale else 0.
    diagnostics['global_volume_rate_residual'] = float(np.max(abs(
        (trace['v']@model['injection_map'].T).sum(axis=1)-model['gap_wall_flux']*trace['eta_velocity'])))
    phase = pulse.phase_readout(prepared, force, 128)
    check = pulse.phase_readout(prepared, force, 256)
    phase_change = (pulse.wrapped_phase_difference(phase['phase'], check['phase'])
                    if phase['phase'] is not None and check['phase'] is not None else None)
    del trace, recovered
    dense = baseline.p2.refined.probe_readouts(prepared, dense_times, force)
    return compact, dense, dict(diagnostics=diagnostics, phase=phase,
        phase_quadrature_change=phase_change, circulation_modes=int(np.sum(prepared['lam'] == 0.)),
        positive_modes=int(np.sum(prepared['lam'] > 0.)), size=model['size'])


def study(degree=3, memory_budget=baseline.p2.MAX_BUDGET):
    context, plan = build_pair(degree, memory_budget)
    times = np.linspace(0., 2., 513); dense_times = np.linspace(0., 2., 1025)
    traces = {}; dense = {}; rows = {}
    for key, prepared in (('D', context['coarse']), ('E', context['fine'])):
        traces[key], dense[key], rows[key] = _compact_case(prepared, times, dense_times, context['force'])
    comparison = pulse.compare(traces['D'], traces['E'], rows['D']['phase'], rows['E']['phase'])
    comparison_dense = pulse.compare(dense['D'], dense['E'], rows['D']['phase'], rows['E']['phase'])
    delta = traces['E']['half_edge_flux']-traces['D']['half_edge_flux']
    peak_index = int(np.argmax(abs(delta))); peak_time = float(times[peak_index])
    target_times = sorted(set((.5, 1., peak_time, 2.)))
    reconstructed = []
    for t in target_times:
        low = causal_reconstruction(context, t, 8); high = causal_reconstruction(context, t, 16)
        exact = error_samples(context, [t]); observed = float(exact['flux_error'][0])
        error_energy = float(exact['energy'][0]); absolute = abs(high['predicted_flux_error']-observed)
        reconstructed.append(dict(time=t, observed_signed_flux_difference=observed,
            predicted_signed_flux_difference=high['predicted_flux_error'], reconstruction_absolute=absolute,
            reconstruction_relative_to_difference=absolute/abs(observed) if observed else None,
            quadrature_8_16_absolute=abs(high['predicted_flux_error']-low['predicted_flux_error']),
            coordinate_contributions=high['contributions'], error_state_energy=error_energy,
            integrated_residual_work=high['residual_work'],
            error_energy_balance_relative=abs(error_energy-high['residual_work'])/error_energy if error_energy > 0. else None,
            driven_interval_contribution=sum(b['signed_flux_contribution'] for b in high['bins']
                if b['end'] <= context['force'].duration),
            post_drive_interval_contribution=sum(b['signed_flux_contribution'] for b in high['bins']
                if b['begin'] >= context['force'].duration),
            causal_bins=high['bins'] if t == peak_time else None))
    controls = all(row['diagnostics']['energy_work_relative'] is not None and
                   row['diagnostics']['energy_work_relative'] <= pulse.ENERGY_WORK_TOLERANCE and
                   row['diagnostics']['work_refinement_relative'] <= pulse.ENERGY_WORK_TOLERANCE and
                   row['phase_quadrature_change'] is not None and row['phase_quadrature_change'] <= 1e-8
                   for row in rows.values())
    return dict(degree=degree, pair={'D': [32, 16], 'E': [32, 32]}, gap_n=32,
        receiver_order=2, time=times.tolist(), observation_count=513, dense_observation_count=1025,
        original_readouts={key: {name: traces[key][name].tolist() for name in pulse.OBSERVABLES} for key in traces},
        signed_flux_difference=delta.tolist(), flux_difference_peak_time=peak_time,
        rows=rows, comparison=comparison, comparison_1025=comparison_dense,
        original_controls_pass=bool(controls), reconstructions=reconstructed,
        residual_history=residual_history_summary(context, times),
        functional_pullback_absolute=context['functional_pullback_absolute'], allocation=plan,
        space_tolerance=pulse.SPACE_TOLERANCE, phase_tolerance=pulse.PHASE_TOLERANCE,
        force_amplitude=context['force'].amplitude, force_duration=context['force'].duration,
        diagnostic_changes_solution=False, numerical_discrepancy_removed=False,
        certified_continuum_error_bound=False, full_joint_convergence_demonstrated=False,
        electromagnetic_potential_computed=False, physical_curtain_law_derived=False,
        unique_physical_cause_proved=False, optical_stage64_started=False,
        scope='Causal accounting of a signed discrete D/E response difference, not correction or physical loss.')


def print_summary(result):
    peak = next(r for r in result['reconstructions'] if r['time'] == result['flux_difference_peak_time'])
    print('u^%d: D/E half-flux difference %.9f%%; peak t=%.9f; reconstruction relative %.3e; old readouts pass=%s' % (
        result['degree'], 100*result['comparison']['errors']['half_edge_flux']['relative'],
        peak['time'], peak['reconstruction_relative_to_difference'], result['comparison']['spatial_readouts_pass']))


if __name__ == '__main__':
    print(json.dumps({'studies': [study(2), study(3)]}, indent=2, allow_nan=False))
