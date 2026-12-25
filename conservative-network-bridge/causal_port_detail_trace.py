"""Read-only paired-port detail attribution of the original P2 D/E flux error.

The coarse/fine readout is UNCHANGED. Opposite total-volume variations of
adjacent fine ports span the added trial-space directions, NOT necessarily
zero-frequency circulation modes. Signed adjoint-weighted inertial/elastic
terms are accounting contributions, not removable sources or physical losses.
"""
import json
from math import fsum
import numpy as np
from numpy.polynomial.legendre import leggauss
import causal_flux_residual_trace as trace

BLOCK = trace.BLOCK
ORDERS = trace.ORDERS
COMPONENTS = ('external', 'inertial', 'elastic')
WINDOWS_PER_DURATION = 4
MAX_HISTORY_PANELS = 512


def allocation_plan(memory_budget=trace.baseline.p2.MAX_BUDGET):
    old = trace.allocation_plan(memory_budget)
    nc = old['existing_case_plans']['D']['coordinates']
    nf = old['existing_case_plans']['E']['coordinates']
    nd = nf-nc
    # New static maps U,D and modal inertial/elastic maps; bounded extra
    # detail/coarse blocks and compact quarter-duration summaries at 2 orders.
    # The ENTIRE preceding reservation is retained, not traded for this one.
    extra = 8*(2*nf*nd+2*nd*nc+12*BLOCK*nd+2*BLOCK*nc+2*10*4*nd)
    estimate = old['working_set_policy_bytes']+extra
    if estimate > memory_budget:
        raise ValueError('Port-detail working-set policy exceeds budget before assembly')
    return dict(previous_plan=old, additional_workspace_bytes=extra,
                working_set_policy_bytes=estimate, memory_budget_bytes=memory_budget,
                block_size=BLOCK, detail_dimensions=nd,
                note='Conservative planning heuristic, not an OS/Windows peak-memory guarantee.')


def restrict_rows(context, values):
    """Coarse coordinates: same receiver coordinates and pair-total port volume."""
    x = np.asarray(values, dtype=float)
    fine = context['fine']['model']; coarse = context['coarse']['model']
    if x.ndim != 2 or x.shape[1] != fine['size'] or len(x) > BLOCK or not np.isfinite(x).all():
        raise ValueError('Finite bounded rows in the fine coordinate space required')
    start = 2*fine['receiver_n']; nd = 2*coarse['n']
    raw = x@fine['injection_map'].T
    totals = raw.reshape(len(x), nd, 2).sum(axis=2)
    return np.column_stack((x[:, :start], totals[:, :-1]))


def prepare_details(context):
    """q_f=T q_c + U d, d=D q_f; D T=0, D U=I, no state reset.

    A detail is +1/-1 TOTAL volume in two adjacent fine ports on one receiver.
    The last fine port is already eliminated by the OLD global content law.
    """
    fine = context['fine']['model']; coarse = context['coarse']['model']
    if (fine['receiver_elements'] != coarse['receiver_elements'] or
            fine['n'] != 2*coarse['n'] or fine['receiver_order'] != 2 or coarse['receiver_order'] != 2):
        raise ValueError('Same P2 receiver space and exactly doubled nested ports required')
    nd = 2*coarse['n']; start = 2*fine['receiver_n']
    u = np.zeros((fine['size'], nd))
    for j in range(nd):
        for k, sign in ((2*j, 1.), (2*j+1, -1.)):
            if k < 2*fine['n']-1:
                u[start+k, j] = sign
    d = .5*(fine['injection_map'][::2]-fine['injection_map'][1::2])
    if np.max(abs(d@context['lift'])) > 1e-13 or np.max(abs(d@u-np.eye(nd))) > 1e-13:
        raise ValueError('Paired-port detail maps do not form the declared nested complement')
    return dict(context=context, lift=u, extraction=d,
                inertial_modes=u.T@context['mass_modes'],
                elastic_modes=u.T@context['stiffness_modes'],
                constant_external=u.T@context['constant_force'],
                point_external=u[0].copy(), count=nd,
                labels=[dict(receiver=('receiver_plus' if j < coarse['n'] else 'receiver_minus'),
                             coarse_cell=j % coarse['n']+1,
                             fine_ports=[2*(j % coarse['n'])+1, 2*(j % coarse['n'])+2],
                             normalized_interval=[(j % coarse['n'])/coarse['n'],
                                                  (j % coarse['n']+1)/coarse['n']]) for j in range(nd)])


def build_pair(degree=3, memory_budget=trace.baseline.p2.MAX_BUDGET):
    plan = allocation_plan(memory_budget)  # Refuse BEFORE either old builder.
    context, _ = trace.build_pair(degree, memory_budget)
    return prepare_details(context), plan


def detail_residual_parts(details, times):
    t = trace._block_times(times); ctx = details['context']
    z, _, acceleration = trace.pulse.modal_state(ctx['coarse'], t, ctx['force'])
    external = (np.tile(details['constant_external'], (len(t), 1))+
                ctx['force'].force(t)[:, None]*details['point_external'])
    return dict(external=external, inertial=-acceleration@details['inertial_modes'].T,
                elastic=-z@details['elastic_modes'].T)


def _window_edges(force, t):
    quarters = force.start+np.arange(2*WINDOWS_PER_DURATION+1)*force.duration/WINDOWS_PER_DURATION
    return np.unique(np.r_[0., quarters[(quarters > 0.) & (quarters < t)], t])


def decompose(details, observation_time, order=16):
    """No fine solution/error enters this causal integral; all Green modes stay.

    If g(s)^T=T a(s)+U b(s), then g(s)r(s)=a(s)^T T^T r(s)
    +b(s)^T U^T r(s). The coarse leakage is retained, not set to zero.
    Inside U^T r, external, -U^T M T q_c'' and -U^T K T q_c are kept signed.
    """
    ctx = details['context']; force = ctx['force']
    t = trace.bridge.base._real(observation_time, 'observation time')
    if not 0. <= t <= force.start+2*force.duration:
        raise ValueError('Observation outside the declared nonnegative two-duration window')
    if isinstance(order, bool) or not isinstance(order, int) or order not in ORDERS:
        raise ValueError('Predeclared quadrature orders are 8 and 16')
    panels = (t/force.duration)*trace.PANELS_PER_DURATION
    if not np.isfinite(panels) or panels > MAX_HISTORY_PANELS:
        raise ValueError('Port-detail panel guard exceeded before history allocation; history is NOT truncated')
    total = np.zeros((len(COMPONENTS), details['count'])); windows = []
    leakage = 0.; direct = 0.; parts_mismatch = 0.; parts_scale = 0.; map_mismatch = 0.; green_scale = 0.
    window_edges = _window_edges(force, t)
    if t > 0.:
        # Fixed 1/128-duration panels, forcing endpoints and quarter-duration
        # report boundaries; no window/step is fitted to the answer.
        edges = np.unique(np.r_[np.arange(0., t, force.duration/trace.PANELS_PER_DURATION),
            window_edges, [x for x in (force.start, force.start+force.duration) if 0. < x < t], t])
        x, w = leggauss(order)
        for wl, wr in zip(window_edges[:-1], window_edges[1:]):
            partial = np.zeros_like(total); coarse_part = 0.; raw_part = 0.
            local = edges[(edges >= wl) & (edges <= wr)]
            for left, right in zip(local[:-1], local[1:]):
                if right <= left:
                    continue
                nodes = (left+right)/2+(right-left)*x/2; weights = (right-left)*w/2
                g = trace.velocity_green(ctx['fine'], t-nodes, ctx['h'])
                b = g@details['extraction'].T; a = restrict_rows(ctx, g)
                r = trace.residual_samples(ctx, nodes)
                parts = detail_residual_parts(details, nodes)
                for i, key in enumerate(COMPONENTS):
                    partial[i] += weights@(b*parts[key])
                coarse_part += float(weights@np.sum(a*(r@ctx['lift']), axis=1))
                raw_part += float(weights@np.sum(g*r, axis=1))
                summed = sum(parts.values()); independent = r@details['lift']
                parts_mismatch = max(parts_mismatch, float(np.max(abs(summed-independent))))
                parts_scale = max(parts_scale, *(float(np.max(abs(v))) for v in parts.values()))
                map_mismatch = max(map_mismatch, float(np.max(abs(a@ctx['lift'].T+b@details['lift'].T-g))))
                green_scale = max(green_scale, float(np.max(abs(g))))
            total += partial; leakage += coarse_part; direct += raw_part
            windows.append(dict(begin=float(wl), end=float(wr),
                component_sums=dict(zip(COMPONENTS, map(float, partial.sum(axis=1)))),
                pair_contributions=partial.sum(axis=0).tolist(),
                signed_detail_contribution=float(fsum(map(float, partial.flat))),
                coarse_leakage=coarse_part, direct_residual_contribution=raw_part))
    by_pair = total.sum(axis=0); components = total.sum(axis=1)
    signed = float(fsum(map(float, total.flat))); predicted = signed+leakage
    rows = [dict(**label, signed_contribution=float(by_pair[j]),
                 components=dict(zip(COMPONENTS, map(float, total[:, j]))))
            for j, label in enumerate(details['labels'])]
    return dict(time=t, order=order, predicted_flux_difference=predicted,
        signed_detail_contribution=signed, coarse_leakage=leakage,
        direct_residual_integral=direct, decomposition_closure_absolute=abs(predicted-direct),
        component_sums=dict(zip(COMPONENTS, map(float, components))), pairs=rows, windows=windows,
        signed_component_cancellation_ratio=float(fsum(map(abs, components))/abs(signed)) if signed else None,
        residual_parts_relative_to_component_scale=parts_mismatch/parts_scale if parts_scale else 0.,
        adjoint_coordinate_identity_relative=map_mismatch/green_scale if green_scale else 0.,
        future_history_used=False, fine_solution_used_as_source=False,
        coordinate_shares_are_unique_physical_causes=False)


def study(degree=3, memory_budget=trace.baseline.p2.MAX_BUDGET):
    details, plan = build_pair(degree, memory_budget); ctx = details['context']
    times = np.linspace(0., 2., 513); dense_times = np.linspace(0., 2., 1025)
    traces = {}; dense = {}; rows = {}
    for key, prepared in (('D', ctx['coarse']), ('E', ctx['fine'])):
        traces[key], dense[key], rows[key] = trace._compact_case(prepared, times, dense_times, ctx['force'])
    comparison = trace.pulse.compare(traces['D'], traces['E'], rows['D']['phase'], rows['E']['phase'])
    dense_comparison = trace.pulse.compare(dense['D'], dense['E'], rows['D']['phase'], rows['E']['phase'])
    delta = traces['E']['half_edge_flux']-traces['D']['half_edge_flux']
    peak_time = float(times[int(np.argmax(abs(delta)))])
    low = decompose(details, peak_time, 8); high = decompose(details, peak_time, 16)
    observed = float(trace.error_samples(ctx, [peak_time])['flux_error'][0])
    absolute = abs(high['predicted_flux_difference']-observed)
    high['observed_signed_flux_difference'] = observed
    high['reconstruction_absolute'] = absolute
    high['reconstruction_relative_to_difference'] = absolute/abs(observed) if observed else None
    high['quadrature_8_16_absolute'] = abs(high['predicted_flux_difference']-low['predicted_flux_difference'])
    # Only the final quarter-duration bin is truncated at the observation.
    driven = [v for v in high['windows'] if v['end'] <= ctx['force'].start+ctx['force'].duration]
    after = [v for v in high['windows'] if v['begin'] >= ctx['force'].start+ctx['force'].duration]
    controls = all(row['diagnostics']['energy_work_relative'] <= trace.pulse.ENERGY_WORK_TOLERANCE and
                   row['diagnostics']['work_refinement_relative'] <= trace.pulse.ENERGY_WORK_TOLERANCE and
                   row['phase_quadrature_change'] is not None and row['phase_quadrature_change'] <= 1e-8
                   for row in rows.values())
    return dict(degree=degree, pair={'D': [32, 16], 'E': [32, 32]}, gap_n=32, allocation=plan,
        detail_dimensions=details['count'], observation_count=513, dense_observation_count=1025,
        original_readouts={key: {name: traces[key][name].tolist() for name in trace.pulse.OBSERVABLES} for key in traces},
        comparison=comparison, comparison_1025=dense_comparison, rows=rows,
        original_controls_pass=bool(controls), flux_difference_peak_time=peak_time, peak=high,
        driven_interval_contribution=fsum(v['signed_detail_contribution']+v['coarse_leakage'] for v in driven),
        post_drive_interval_contribution=fsum(v['signed_detail_contribution']+v['coarse_leakage'] for v in after),
        force_amplitude=ctx['force'].amplitude, force_duration=ctx['force'].duration,
        space_tolerance=trace.pulse.SPACE_TOLERANCE, phase_tolerance=trace.pulse.PHASE_TOLERANCE,
        diagnostic_changes_solution=False, numerical_discrepancy_removed=False,
        certified_continuum_error_bound=False, full_joint_convergence_demonstrated=False,
        electromagnetic_potential_computed=False, physical_curtain_law_derived=False,
        unique_physical_cause_proved=False, optical_stage64_started=False,
        scope='Signed causal accounting in adjacent-port refinement details, not correction, damping, leakage or an EM law.')


def print_summary(result):
    p = result['peak']; terms = p['component_sums']
    print('u^%d: old D/E flux %.9f%%, t=%.9f, external=%+.9e inertia=%+.9e elastic=%+.9e; signed=%+.9e; original pass=%s' % (
        result['degree'], 100*result['comparison']['errors']['half_edge_flux']['relative'], p['time'],
        terms['external'], terms['inertial'], terms['elastic'], p['predicted_flux_difference'],
        result['comparison']['spatial_readouts_pass']))


if __name__ == '__main__':
    print(json.dumps({'studies': [study(2), study(3)]}, indent=2, allow_nan=False))
