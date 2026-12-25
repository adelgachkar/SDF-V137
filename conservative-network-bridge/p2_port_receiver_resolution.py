"""P2 receiver/volume-port study without changing any existing assembler or cap.

The admissible rectangle is receivers16/32 x ports8/16. A fifth case probes
ports32 at receiver32 ONLY; receiver16/ports32 remains explicitly forbidden.
Diagonal agreement is diagnostic, never the acceptance rule or a PDE bound.
"""
import json
import numpy as np
import quadratic_receiver_resolution as p2

pulse=p2.pulse
bridge=p2.bridge
factorial=p2.factorial
CONFIGURATIONS={'A':(16,8),'B':(32,8),'C':(16,16),'D':(32,16),'E':(32,32)}
DIRECTIONAL_PAIRS={
    'receiver_at_ports8':('A','B'),'receiver_at_ports16':('C','D'),
    'ports_at_receiver16':('A','C'),'ports_at_receiver32_low':('B','D'),
    'ports_at_receiver32_high':('D','E')}
DIAGONALS={'rectangle_diagonal':('A','D'),'extended_diagonal':('A','E')}


def quadratic_interpolation(fine_elements,coarse_elements):
    for n in (fine_elements,coarse_elements):
        if isinstance(n,bool) or not isinstance(n,int) or n not in (4,8,16,32):
            raise ValueError('P2 element counts must be integer 4,8,16,32')
    if fine_elements%coarse_elements:raise ValueError('Nested P2 partitions required; no coarsening')
    x=np.linspace(0.,1.,2*fine_elements+1)*coarse_elements
    cell=np.minimum(np.floor(x).astype(int),coarse_elements-1)
    values,_=p2.shape_functions(x-cell)
    out=np.zeros((len(x),2*coarse_elements+1))
    out[np.arange(len(x))[:,None],2*cell[:,None]+np.arange(3)]=values
    return out


def trial_prolongation(fine,coarse):
    """Embed nested P2 fields AND P0 total-volume ports; not a time-state reset."""
    if fine.get('receiver_order')!=2 or coarse.get('receiver_order')!=2:
        raise ValueError('Both receiver spaces must be explicitly P2')
    keys=('gap_n','edge','degree','closure_fraction','density','solid_mass','solid_stiffness')
    if any(fine[k]!=coarse[k] for k in keys) or any(
        a[k]!=b[k] for a,b in zip(fine['lines'],coarse['lines']) for k in ('area','bulk_modulus','side')):
        raise ValueError('Same gap, geometry and physical coefficients required')
    nf=fine['receiver_n'];nc=coarse['receiver_n'];pf=fine['n'];pc=coarse['n']
    h=quadratic_interpolation(fine['receiver_elements'],coarse['receiver_elements'])
    ports=p2.partitioned.port_prolongation(pf,pc)
    out=np.zeros((fine['size'],coarse['size']));out[0,0]=1.;out[2*nf-1,2*nc-1]=1.
    for e in range(2):
        out[1+e*(nf-1):1+(e+1)*(nf-1)]=h[1:-1]@coarse['line_maps'][e][1:]
    out[2*nf:]=(ports@coarse['injection_map'])[:-1]
    return out


def pressure_operator(model):
    """Linear port-pressure map at p0=0; same quadrature as strain/energy."""
    return np.vstack([-source.T@((line['weights']*line['bulk_modulus']/line['J'])[:,None]*strain)
                      for line,source,strain in zip(model['lines'],model['inlet_basis'],model['strains'])])


def embedding_audit(fine,coarse):
    t=trial_prolongation(fine,coarse)
    ports=p2.partitioned.port_prolongation(fine['n'],coarse['n'])
    rel=pulse.relative_error
    result={key:rel(t.T@fine[key]@t,coarse[key]) for key in ('M','K','M_gap')}
    result['injection']=rel(fine['injection_map']@t,ports@coarse['injection_map'])
    result['gap_loading']=rel(fine['gap_loading']@t,coarse['gap_loading'])
    result['gap_potential']=rel(fine['gap_potentials']@t,coarse['gap_potentials'])
    result['pressure_dual']=rel(ports.T@pressure_operator(fine)@t,pressure_operator(coarse))
    result['content']=[rel(t.T@a,b) for a,b in zip(fine['content_vectors'],coarse['content_vectors'])]
    half_f=fine['injection_map'][:fine['n']//2].sum(axis=0)@t
    half_c=coarse['injection_map'][:coarse['n']//2].sum(axis=0)
    result['half_edge_functional']=rel(half_f,half_c)
    loops=t@coarse['loop_basis']
    result['mapped_circulation_dimension']=int(np.linalg.matrix_rank(loops))
    result['mapped_circulation_strain_max']=max(float(np.max(abs(s@loops))) for s in fine['strains'])
    result['scope']='Trial-space/functional consistency, not equality of solved responses or proof of continuum accuracy.'
    return result


def directional_decision(comparisons):
    """No diagonal is read by this function."""
    rectangle=all(comparisons[key]['spatial_readouts_pass'] for key in tuple(DIRECTIONAL_PAIRS)[:4])
    highest=comparisons['ports_at_receiver32_high']['spatial_readouts_pass']
    return dict(rectangle_directional_readouts_pass=bool(rectangle),
                highest_port_pair_readouts_pass=bool(highest),
                all_tested_directional_readouts_pass=bool(rectangle and highest),
                acceptance_uses_diagonal=False,
                full_joint_convergence_demonstrated=False,certified_continuum_error_bound=False)


def study(degree=2,memory_budget=p2.MAX_BUDGET):
    # Five <= seven compact histories; no new static/modal array family.
    # Full-space embedding audits run without time/modal work arrays and reuse
    # the already reserved static diagnostic workspace. Old policy is not cut.
    plans={key:p2.allocation_plan(32,ne,np_,memory_budget) for key,(ne,np_) in CONFIGURATIONS.items()}
    force=pulse.Pulse();times=np.linspace(0.,2.,513);dense_times=np.linspace(0.,2.,1025)
    traces={};dense={};phases={};rows={}
    for key,(ne,np_) in CONFIGURATIONS.items():
        model=p2.build_quadratic_bridge(32,ne,np_,degree=degree,memory_budget=memory_budget)
        prepared=pulse.prepare(model);trace=pulse.simulate(prepared,times,force)
        recovered=factorial.recover_half_edge_flux(model,trace['v'])
        phase=pulse.phase_readout(prepared,force,128);phase_check=pulse.phase_readout(prepared,force,256)
        traces[key]={name:trace[name].copy() for name in ('time',*pulse.OBSERVABLES)}
        dense[key]=p2.refined.probe_readouts(prepared,dense_times,force);phases[key]=phase
        diagnostics={name:trace[name] for name in ('energy_work_relative','work_refinement_relative',
            'pressure_match_absolute','pressure_scale','gap_power_identity_absolute',
            'mechanical_force_identity_absolute','content_identity_absolute','relative_squeeze_peak','relative_pressure_peak')}
        raw=trace['v']@model['injection_map'].T
        scale=float(np.max(abs(trace['half_edge_flux'])))
        rows[key]=dict(receiver_elements=ne,receiver_nodes=2*ne+1,ports=np_,size=model['size'],
            circulation_modes=int(np.sum(prepared['lam']==0)),positive_modes=int(np.sum(prepared['lam']>0)),
            diagnostics=diagnostics,half_flux_recovery_relative=float(np.max(abs(recovered-trace['half_edge_flux'])))/scale if scale else 0.,
            global_volume_rate_residual=float(np.max(abs(raw.sum(axis=1)-model['gap_wall_flux']*trace['eta_velocity']))),
            phase=phase,phase_quadrature_change=pulse.wrapped_phase_difference(phase['phase'],phase_check['phase'])
                if phase['phase'] is not None and phase_check['phase'] is not None else None,
            raw_symmetry=model['raw_symmetry'],allocation=plans[key])
        del prepared,trace,recovered,raw,model
    comparisons={key:pulse.compare(traces[a],traces[b],phases[a],phases[b]) for key,(a,b) in DIRECTIONAL_PAIRS.items()}
    dense_comparisons={key:pulse.compare(dense[a],dense[b],phases[a],phases[b]) for key,(a,b) in DIRECTIONAL_PAIRS.items()}
    diagonal_results={key:pulse.compare(traces[a],traces[b],phases[a],phases[b]) for key,(a,b) in DIAGONALS.items()}
    audits={}
    # At most two models held; audit matrices are released before the next pair.
    for key,(a,b) in DIRECTIONAL_PAIRS.items():
        coarse=p2.build_quadratic_bridge(32,*CONFIGURATIONS[a],degree=degree,memory_budget=memory_budget)
        fine=p2.build_quadratic_bridge(32,*CONFIGURATIONS[b],degree=degree,memory_budget=memory_budget)
        audits[key]=embedding_audit(fine,coarse)
        del coarse,fine
    controls=all(row['diagnostics']['energy_work_relative']<=pulse.ENERGY_WORK_TOLERANCE and
                 row['diagnostics']['work_refinement_relative']<=pulse.ENERGY_WORK_TOLERANCE and
                 row['phase_quadrature_change'] is not None and row['phase_quadrature_change']<=1e-8
                 for row in rows.values())
    return dict(degree=degree,configurations={k:list(v) for k,v in CONFIGURATIONS.items()},rows=rows,
        comparisons=comparisons,comparisons_1025=dense_comparisons,diagonal_diagnostics=diagonal_results,
        effects=factorial.signed_effects({k:traces[k] for k in factorial.CASES}),
        effects_1025=factorial.signed_effects({k:dense[k] for k in factorial.CASES}),
        port_increment_orders=p2.refined.increment_rates([traces[k] for k in ('B','D','E')]),
        port_increment_orders_1025=p2.refined.increment_rates([dense[k] for k in ('B','D','E')]),
        embedding_audits=audits,controls_pass=bool(controls),decision=directional_decision(comparisons),
        force_amplitude=force.amplitude,force_duration=force.duration,observation_interval=[0.,2.],
        observation_count=513,dense_observation_count=1025,space_tolerance=pulse.SPACE_TOLERANCE,
        phase_tolerance=pulse.PHASE_TOLERANCE,
        omitted_corner=dict(receiver_elements=16,ports=32,reason='P0 ports would cut P2 elements and lose circulation directions.'),
        unique_interface_bottleneck_proved=False,physical_validation=False,optical_stage64_started=False,
        scope='Fixed-gap P2 study: admissible rectangle16/32 x8/16, plus receiver32 ports32. Not a joint continuum certificate.')


if __name__=='__main__':
    print(json.dumps(dict(studies=[study(2),study(3)]),indent=2,allow_nan=False))
