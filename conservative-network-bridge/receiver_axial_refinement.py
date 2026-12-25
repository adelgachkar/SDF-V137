"""Explicit receiver-only enrichment to 64 axial cells; gap/ports stay <=32.

No old guard, source file, pulse or physical coefficient is changed. The existing
standalone receiver already supports 64 cells. This NEW coupled assembler uses
that capability with a pre-assembly resource policy and complete circulation
kernel. Fixed-gap/fixed-port self-comparison is NOT full joint convergence.
"""
import json
import numpy as np
import partitioned_bridge_resolution as partitioned

pulse=partitioned.pulse
bridge=pulse.bridge


def allocation_plan(gap_n,receiver_n,port_n,memory_budget=512*1024**2):
    for name,n,allowed in (('gap',gap_n,(4,8,16,32)),('receiver',receiver_n,(4,8,16,32,64)),
                            ('ports',port_n,(4,8,16,32))):
        if isinstance(n,bool) or not isinstance(n,int) or n not in allowed:
            raise ValueError(name+' resolution outside the explicit receiver-enrichment policy')
    if gap_n%port_n or receiver_n%port_n:raise ValueError('Ports must divide both bulk partitions')
    if isinstance(memory_budget,bool) or not isinstance(memory_budget,int) or memory_budget<=0:
        raise ValueError('Positive integer memory budget required')
    nodes=(gap_n+1)*(gap_n+2)//2;size=2*receiver_n+2*port_n-1
    maximum=max(size,4*gap_n-1)
    principal=8*(4*nodes*maximum+4*nodes*gap_n+16*maximum**2+
                 48*max(gap_n,receiver_n)*maximum+36*gap_n**2)
    modal_work=8*16*(256*16)*maximum
    estimate=4*(principal+modal_work)+64*1024**2
    if estimate>memory_budget:raise ValueError('Working-set planning policy exceeds budget before assembly')
    return dict(gap_nodes=nodes,gap_triangles=gap_n**2,receiver_cells_each=receiver_n,
        receiver_quadrature_points_each=6*receiver_n,ports_each=port_n,coordinates=size,
        circulation_modes=2*port_n-1,positive_modes=2*receiver_n,
        principal_array_estimate_bytes=principal,modal_work_estimate_bytes=modal_work,
        working_set_policy_bytes=estimate,memory_budget_bytes=memory_budget,
        note='Same planning formula as the prior diagnostic; heuristic, not an OS-enforced memory bound.')


def build_refined_receiver(gap_n=32,receiver_n=64,port_n=16,*,edge=1.,degree=2,
        closure_fraction=0.,fluid_density=1.,receiver_areas=None,bulk_moduli=(1.,1.),
        face_areal_density=1.,plate_rigidity=1.,memory_budget=512*1024**2):
    plan=allocation_plan(gap_n,receiver_n,port_n,memory_budget)
    # The old assembler is invoked ONLY inside its unchanged declared limits.
    seed=partitioned.build_partitioned_bridge(gap_n,port_n,port_n,edge=edge,degree=degree,
        closure_fraction=closure_fraction,fluid_density=fluid_density,receiver_areas=receiver_areas,
        bulk_moduli=bulk_moduli,face_areal_density=face_areal_density,plate_rigidity=plate_rigidity,
        memory_budget=memory_budget)
    nr=receiver_n;np_=port_n;size=plan['coordinates'];nz=2*nr-1
    # Gap kinematics depend only on eta and Y, not on the interior axial Z.
    gap_embedding=np.zeros((seed['size'],size));gap_embedding[0,0]=1.
    gap_embedding[2*np_:,2*nr:]=np.eye(2*np_-1)
    loading=seed['gap_loading']@gap_embedding
    potentials=seed['gap_potentials']@gap_embedding
    mg=gap_embedding.T@seed['M_gap']@gap_embedding
    injection=seed['injection_map']@gap_embedding
    lines=[bridge.carrier.build_receiver(edge,degree,closure_fraction,nr,line['area'],
            fluid_density,line['bulk_modulus'],side=line['side']) for line in seed['lines']]
    mass=mg.copy();stiffness=np.zeros_like(mass);zmap=[];strains=[];contents=[];inlet_basis=[]
    # This prolongation certifies nesting of trial spaces; it NEVER resets a state.
    prolong=np.zeros((size,seed['size']));prolong[0,0]=1.
    prolong[nz,2*np_-1]=1.;prolong[2*nr:,2*np_:]=np.eye(2*np_-1)
    interpolate=partitioned._node_interpolation(nr,np_)
    for e,line in enumerate(lines):
        z=np.zeros((nr+2,size));z[0,0]=1.
        z[np.arange(2,nr+1),1+e*(nr-1)+np.arange(nr-1)]=1.
        z[-1,nz]=1. if e==0 else -1.;zmap.append(z)
        prolong[1+e*(nr-1):1+(e+1)*(nr-1)]=interpolate[1:-1]@seed['line_maps'][e][1:]
        source=np.zeros((len(line['u']),np_));cells=np.minimum((line['u']*np_).astype(int),np_-1)
        source[np.arange(len(cells)),cells]=np_
        if not np.allclose(line['weights']@source,1.,atol=1e-13,rtol=0):
            raise RuntimeError('Receiver quadrature failed unit-volume port integration')
        strain=line['strain_map']@z-source@injection[e*np_:(e+1)*np_]
        mass+=z.T@line['M']@z
        stiffness+=line['bulk_modulus']*strain.T@((line['weights']/line['J'])[:,None]*strain)
        contents.append(z.T@line['content_vector']-injection[e*np_:(e+1)*np_].sum(axis=0))
        strains.append(strain);inlet_basis.append(source)
    mass[0,0]+=seed['solid_mass'];stiffness[0,0]+=seed['solid_stiffness']
    loops=prolong@seed['loop_basis']
    if np.max(abs(loading.sum(axis=0)))>1e-11*max(1.,np.max(abs(loading))):
        raise ValueError('Incompatible gap flux; no source mean subtraction')
    residual=np.linalg.norm(seed['gap_matrix']@potentials-loading)/(1+np.linalg.norm(loading))
    if residual>1e-10:raise RuntimeError('Enriched gap lifting failed')
    if np.linalg.norm(stiffness@loops)>1e-9*(1+np.linalg.norm(stiffness)):
        raise RuntimeError('Receiver enrichment lost an exact circulation state')
    result=dict(seed)
    result.update(receiver_n=nr,size=size,M=(mass+mass.T)/2,K=(stiffness+stiffness.T)/2,
        M_gap=(mg+mg.T)/2,lines=lines,line_maps=zmap,strains=strains,inlet_basis=inlet_basis,
        content_vectors=contents,injection_map=injection,gap_loading=loading,gap_potentials=potentials,
        gap_residual=float(residual),loop_basis=loops,allocation=plan,
        seed_prolongation=prolong,gap_coordinate_embedding=gap_embedding)
    return result


def probe_readouts(prepared,times,force):
    """Analytic observation only, in bounded blocks; no work quadrature or time step."""
    t=pulse._times(times);model=prepared['model'];output={name:[] for name in pulse.OBSERVABLES}
    p0=bridge._pressures(prepared['initial']['initial_pressures'])
    fluid_mass=model['M'][0].copy();fluid_mass[0]-=model['solid_mass']
    fluid_stiffness=model['K'][0].copy();fluid_stiffness[0]-=model['solid_stiffness']
    for begin in range(0,len(t),256):
        sample=t[begin:begin+256];z,zd,zdd=pulse.modal_state(prepared,sample,force)
        q=z@prepared['modes'].T;v=zd@prepared['modes'].T;a=zdd@prepared['modes'].T
        ports=[]
        for e,line in enumerate(model['lines']):
            pressure=p0[e]-(q@model['strains'][e].T)*line['bulk_modulus']/line['J']
            ports.append((pressure*line['weights'])@model['inlet_basis'][e])
        flows=v@model['injection_map'].T
        values=dict(eta=q[:,0],eta_velocity=v[:,0],
            fluid_force=-(a@fluid_mass+q@fluid_stiffness-bridge.load(model,p0)[0]),
            port_power=np.sum(np.column_stack(ports)*flows,axis=1),
            half_edge_flux=flows[:,:model['n']//2].sum(axis=1))
        for name in pulse.OBSERVABLES:output[name].append(values[name])
    return dict(time=t,**{name:np.concatenate(parts) for name,parts in output.items()})


def increment_rates(traces):
    """Observed ratio from three levels; NOT a certified error estimator."""
    if len(traces)!=3 or not all(np.array_equal(t['time'],traces[0]['time']) for t in traces):
        raise ValueError('Exactly three traces at identical physical times required')
    result={}
    for name in pulse.OBSERVABLES:
        first=float(np.max(abs(traces[1][name]-traces[0][name])))
        second=float(np.max(abs(traces[2][name]-traces[1][name])))
        result[name]=dict(first_increment_absolute=first,last_increment_absolute=second,
            observed_order=float(np.log2(first/second)) if first>0 and second>0 else None)
    return result


def study(degree=2):
    force=pulse.Pulse();times=np.linspace(0.,2.,513);dense_times=np.linspace(0.,2.,1025)
    cases={};series=[]
    for port_n,receiver_meshes in ((16,(16,32,64)),(32,(32,64))):
        rows=[];traces=[];dense=[];phases=[]
        for nr in receiver_meshes:
            model=build_refined_receiver(32,nr,port_n,degree=degree);prepared=pulse.prepare(model)
            trace=pulse.simulate(prepared,times,force);sampled=probe_readouts(prepared,dense_times,force)
            phase=[pulse.phase_readout(prepared,force,order) for order in (128,256,512)]
            compact={name:trace[name] for name in ('time',*pulse.OBSERVABLES)}
            diagnostics={name:trace[name] for name in ('energy_work_relative','work_refinement_relative',
                'pressure_match_absolute','pressure_scale','gap_power_identity_absolute',
                'mechanical_force_identity_absolute','content_identity_absolute',
                'relative_squeeze_peak','relative_pressure_peak')}
            phase_changes=[pulse.wrapped_phase_difference(a['phase'],b['phase'])
                           if a['phase'] is not None and b['phase'] is not None else None
                           for a,b in zip(phase[:-1],phase[1:])]
            row=dict(receiver_n=nr,size=model['size'],circulation_modes=int(np.sum(prepared['lam']==0)),
                positive_modes=int(np.sum(prepared['lam']>0)),diagnostics=diagnostics,
                phase=phase[0],phase_quadrature_128_256=phase_changes[0],phase_quadrature_256_512=phase_changes[1],
                allocation=model['allocation'],peak_sampling_change_513_to_1025={
                    name:abs(float(np.max(abs(trace[name])))-float(np.max(abs(sampled[name]))))/float(np.max(abs(sampled[name])))
                    if np.max(abs(sampled[name])) else 0. for name in pulse.OBSERVABLES})
            rows.append(row);traces.append(compact);dense.append(sampled);phases.append(phase[0])
            cases[(port_n,nr)]=(compact,sampled,phase[0],row)
        comparisons=[]
        for i in range(len(receiver_meshes)-1):
            comparisons.append(dict(coarse_receiver_n=receiver_meshes[i],fine_receiver_n=receiver_meshes[i+1],
                sampled_513=pulse.compare(traces[i],traces[i+1],phases[i],phases[i+1]),
                sampled_1025=pulse.compare(dense[i],dense[i+1],phases[i],phases[i+1])))
        controls=all(r['diagnostics']['energy_work_relative']<=pulse.ENERGY_WORK_TOLERANCE and
            r['diagnostics']['work_refinement_relative']<=pulse.ENERGY_WORK_TOLERANCE and
            r['phase_quadrature_128_256'] is not None and r['phase_quadrature_128_256']<=1e-8 and
            r['phase_quadrature_256_512'] is not None and r['phase_quadrature_256_512']<=1e-8 for r in rows)
        last=comparisons[-1]
        series.append(dict(gap_n=32,port_n=port_n,receiver_meshes=list(receiver_meshes),rows=rows,
            comparisons=comparisons,observed_orders=increment_rates(traces) if len(traces)==3 else None,
            receiver_only_last_pair_pass=bool(controls and last['sampled_513']['spatial_readouts_pass'] and
                                              last['sampled_1025']['spatial_readouts_pass'])))
    a,b=cases[(16,64)],cases[(32,64)]
    return dict(degree=degree,force_amplitude=force.amplitude,force_duration=force.duration,
        observation_interval=[0.,2.],observation_count=513,observation_check_count=1025,
        space_relative_tolerance=pulse.SPACE_TOLERANCE,phase_tolerance_radians=pulse.PHASE_TOLERANCE,
        series=series,port_change_at_receiver_64=pulse.compare(a[0],b[0],a[2],b[2]),
        port_change_at_receiver_64_sampled_1025=pulse.compare(a[1],b[1],a[2],b[2]),
        full_joint_convergence_demonstrated=False,optical_stage64_started=False,
        scope='Receiver-only self-comparison at fixed finite gap/port spaces; not full joint or physical validation.')


if __name__=='__main__':print(json.dumps({'studies':[study(2),study(3)]},indent=2,allow_nan=False))
