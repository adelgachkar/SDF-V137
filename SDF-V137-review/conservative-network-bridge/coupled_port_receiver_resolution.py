"""Four-case signed receiver/port experiment, gap fixed, unchanged observables.

No new mesh capability, physical parameter, filtered flux or threshold. Signed
increments add; their norms do NOT represent additive physical error shares.
The recovered half-edge flux checks the SAME discrete continuity equation.
"""
import json
import numpy as np
import receiver_axial_refinement as refined

pulse=refined.pulse
bridge=refined.bridge
CASES=('A','B','C','D')
COMPARISONS={'receiver_at_ports16':('A','B'),'receiver_at_ports32':('C','D'),
             'ports_at_receiver32':('A','C'),'ports_at_receiver64':('B','D'),
             'joint_diagonal':('A','D')}


def allocation_plan(gap_n,receiver_n,port_n,memory_budget=512*1024**2):
    p=refined.allocation_plan(gap_n,receiver_n,port_n,memory_budget)
    # Compact histories for four cases/two observation grids + bounded recovery.
    extra=8*(16*1025*(1+len(pulse.OBSERVABLES))*4+
             8*64*6*receiver_n+8*64*p['coordinates'])
    estimate=p['working_set_policy_bytes']+extra
    if estimate>memory_budget:
        raise ValueError('Four-case working-set policy exceeds budget before assembly')
    return dict(p,diagnostic_workspace_bytes=extra,working_set_policy_bytes=estimate,
        note='Conservative planning heuristic, not an OS-enforced or Windows memory guarantee.')


def _norm(a,scale):
    absolute=float(np.max(abs(a)))
    return dict(absolute=absolute,relative=absolute/scale if scale else (0. if absolute==0 else None))


def signed_effects(traces):
    """2x2 inclusion-exclusion on raw signed histories, one common D scale."""
    if set(traces)!=set(CASES):raise ValueError('Exactly four cases A, B, C, D required')
    times=pulse._times(traces['D']['time'])
    if any(not np.array_equal(np.asarray(traces[k]['time']),times) for k in CASES):
        raise ValueError('Identical physical times required; no interpolation or phase alignment')
    output={}
    for name in pulse.OBSERVABLES:
        values=[np.asarray(traces[k][name],dtype=float) for k in CASES]
        if any(v.shape!=times.shape or not np.isfinite(v).all() for v in values):
            raise ValueError('Finite comparable history required: '+name)
        a,b,c,d=values
        receiver=b-a;ports=c-a;interaction=d-b-c+a;total=d-a
        conditional_receiver=d-c;conditional_ports=d-b
        scale=float(np.max(abs(d)));peak=int(np.argmax(abs(total)))
        norms={key:_norm(value,scale) for key,value in (
            ('receiver',receiver),('ports',ports),('interaction',interaction),('total',total),
            ('receiver_at_high_ports',conditional_receiver),('ports_at_high_receiver',conditional_ports))}
        signed={key:float(value[peak]) for key,value in
                (('receiver',receiver),('ports',ports),('interaction',interaction),('total',total))}
        sumabs=sum(abs(signed[k]) for k in ('receiver','ports','interaction'))
        output[name]=dict(reference_case='D',reference_scale=scale,norms=norms,
            signed_closure_absolute=float(np.max(abs(receiver+ports+interaction-total))),
            receiver_path_closure_absolute=float(np.max(abs(receiver+interaction-conditional_receiver))),
            port_path_closure_absolute=float(np.max(abs(ports+interaction-conditional_ports))),
            total_peak_time=float(times[peak]),signed_components_at_total_peak=signed,
            cancellation_at_total_peak=(1-abs(signed['total'])/sumabs) if sumabs else 0.,
            dominant_norm=max(('receiver','ports','interaction'),key=lambda k:norms[k]['absolute']),
            note='Response increments for this four-case design, not continuum error bounds or physical shares.')
    return output


def recover_half_edge_flux(model,velocities):
    """Same integral functional via receiver continuity, not a new observable.

    Qhalf = Zdot(1/2)-Zdot(0) + eta_dot*int_half J_d
            + int_half (J/B)*p_dot.
    p_dot is computed from the existing strain operator. This cross-check shares
    the discretization; it is NOT an independent PDE solution/error estimator.
    """
    v=np.asarray(velocities,dtype=float)
    if v.ndim!=2 or v.shape[1]!=model['size'] or not np.isfinite(v).all():
        raise ValueError('Finite velocity history matching the model required')
    line=model['lines'][0];nr=line['n']
    if nr%2 or model['n']%2:raise ValueError('Half-edge boundary must align with both partitions')
    mask=line['u']<.5;weights=line['weights'][mask]
    volume_derivative=float(weights@line['J_d'][mask]);answer=[]
    for begin in range(0,len(v),64):
        block=v[begin:begin+64];z=block@model['line_maps'][0].T
        pressure_rate=-(block@model['strains'][0][mask].T)*line['bulk_modulus']/line['J'][mask]
        compression=pressure_rate@(weights*line['J'][mask]/line['bulk_modulus'])
        answer.append(z[:,1+nr//2]-z[:,1]+block[:,0]*volume_derivative+compression)
    return np.concatenate(answer) if answer else np.empty(0)


def run_experiment(degree=2,memory_budget=512*1024**2):
    configurations={'A':(32,32,16),'B':(32,64,16),'C':(32,32,32),'D':(32,64,32)}
    # Check the entire declared experiment before allocating ANY model.
    plans={k:allocation_plan(*grids,memory_budget) for k,grids in configurations.items()}
    force=pulse.Pulse();times=np.linspace(0.,2.,513);dense_times=np.linspace(0.,2.,1025)
    traces={};dense={};phases={};rows={}
    for key,grids in configurations.items():
        model=refined.build_refined_receiver(*grids,degree=degree,memory_budget=memory_budget)
        prepared=pulse.prepare(model);trace=pulse.simulate(prepared,times,force)
        recovered=recover_half_edge_flux(model,trace['v'])
        raw=trace['v']@model['injection_map'].T
        pressure_rate_error=float(np.max(abs(recovered-trace['half_edge_flux'])))
        flux_scale=float(np.max(abs(trace['half_edge_flux'])))
        phases[key]=pulse.phase_readout(prepared,force,128)
        phase_check=pulse.phase_readout(prepared,force,256)
        traces[key]={name:trace[name].copy() for name in ('time',*pulse.OBSERVABLES)}
        dense[key]=refined.probe_readouts(prepared,dense_times,force)
        rows[key]=dict(gap_n=grids[0],receiver_n=grids[1],port_n=grids[2],size=model['size'],
            circulation_modes=int(np.sum(prepared['lam']==0)),positive_modes=int(np.sum(prepared['lam']>0)),
            energy_work_relative=trace['energy_work_relative'],work_quadrature_relative=trace['work_refinement_relative'],
            pressure_match_absolute=trace['pressure_match_absolute'],pressure_scale=trace['pressure_scale'],
            gap_power_identity_absolute=trace['gap_power_identity_absolute'],
            mechanical_force_identity_absolute=trace['mechanical_force_identity_absolute'],
            material_content_absolute=trace['content_identity_absolute'],
            half_flux_recovery_absolute=pressure_rate_error,
            half_flux_recovery_relative=pressure_rate_error/flux_scale if flux_scale else 0.,
            global_volume_rate_identity_absolute=float(np.max(abs(raw.sum(axis=1)-model['gap_wall_flux']*trace['eta_velocity']))),
            phase=phases[key],phase_quadrature_change=pulse.wrapped_phase_difference(phases[key]['phase'],phase_check['phase'])
                if phases[key]['phase'] is not None and phase_check['phase'] is not None else None,
            allocation=plans[key])
        # Do not retain dense pressure/state fields from previous cases.
        del prepared,trace,raw,recovered,model
    comparisons={};dense_comparisons={}
    for name,(first,second) in COMPARISONS.items():
        comparisons[name]=pulse.compare(traces[first],traces[second],phases[first],phases[second])
        dense_comparisons[name]=pulse.compare(dense[first],dense[second],phases[first],phases[second])
    return dict(degree=degree,configurations={k:list(v) for k,v in configurations.items()},rows=rows,
        force_amplitude=force.amplitude,force_duration=force.duration,observation_interval=[0.,2.],
        observation_count=513,dense_observation_count=1025,
        effects=signed_effects(traces),effects_1025=signed_effects(dense),
        comparisons=comparisons,comparisons_1025=dense_comparisons,
        space_tolerance=pulse.SPACE_TOLERANCE,phase_tolerance=pulse.PHASE_TOLERANCE,
        receiver_saturation_demonstrated=False,unique_interface_bottleneck_demonstrated=False,
        continuum_error_bound_proved=False,full_joint_convergence_demonstrated=False,
        optical_stage64_started=False,
        scope='Signed two-factor response sensitivity at one fixed gap, not physical leakage or universal error attribution.')


if __name__=='__main__':
    print(json.dumps(dict(studies=[run_experiment(2),run_experiment(3)]),indent=2,allow_nan=False))
