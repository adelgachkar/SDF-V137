"""Conservative P2 receiver, <=32 elements/65 nodes; unchanged gap/volume ports.

P1(64 cells) and P2(32 elements) share nodes, NOT nested function spaces.
P1(32) -> P2(32) is nested. Ports must align with ELEMENT boundaries so the
complete old circulation kernel survives. No diagonal/lumped mass, damping,
filtered flux, source projection, threshold change or old guard modification.
"""
import json
import math
import numpy as np
from numpy.polynomial.legendre import leggauss
import paired_face_capacitance_reference as reference
import coupled_port_receiver_resolution as factorial

refined=reference.refined
partitioned=refined.partitioned
pulse=refined.pulse
bridge=refined.bridge
volume=bridge.carrier.volume
MAX_BUDGET=512*1024**2
CONFIGURATIONS={
    'A':('P1',64,16),'B':('P2',32,16),
    'C':('P1',64,32),'D':('P2',32,32),
    'E':('P1',32,16),'F':('P1',32,32),'G':('P2',16,16)}
PAIRS={'basis_at_ports16':('A','B'),'basis_at_ports32':('C','D'),
       'ports_at_P1_64':('A','C'),'ports_at_P2_32':('B','D'),
       'joint_diagonal':('A','D'),'nested_p_at_ports16':('E','B'),
       'nested_p_at_ports32':('F','D'),'P2_h_at_ports16':('G','B')}


def shape_functions(xi):
    x=np.asarray(xi,dtype=float)
    if x.ndim!=1 or not np.isfinite(x).all() or np.any((x<0)|(x>1)):
        raise ValueError('Finite one-dimensional local coordinates in [0,1] required')
    return (np.column_stack((2*x*x-3*x+1,4*x*(1-x),2*x*x-x)),
            np.column_stack((4*x-3,4-8*x,4*x-1)))


def _symmetric(matrix):
    scale=float(np.max(abs(matrix)));absolute=float(np.max(abs(matrix-matrix.T)))
    relative=absolute/scale if scale else 0.
    if relative>128*np.finfo(float).eps:raise RuntimeError('Assembly is asymmetric beyond roundoff')
    return (matrix+matrix.T)/2,dict(absolute=absolute,relative=relative)


def allocation_plan(gap_n=32,receiver_elements=32,port_n=32,memory_budget=MAX_BUDGET):
    if isinstance(receiver_elements,bool) or not isinstance(receiver_elements,int) or receiver_elements not in (4,8,16,32):
        raise ValueError('P2 receiver elements must be integer 4,8,16,32; at most 65 nodes')
    if isinstance(memory_budget,bool) or not isinstance(memory_budget,int) or not 0<memory_budget<=MAX_BUDGET:
        raise ValueError('Positive integer memory budget no greater than 512 MiB required')
    old=refined.allocation_plan(gap_n,2*receiver_elements,port_n,memory_budget)
    if receiver_elements%port_n:raise ValueError('Ports must divide P2 ELEMENTS, not merely the nodal intervals')
    n=old['coordinates'];s=n+old['circulation_modes']
    # Old policy counts 12*elements quadrature nodes/line, enough for order12.
    # Additional static saddle diagnostics, compact seven-case histories,
    # blocked flux recovery and element connectivity; no raised memory ceiling.
    extra=8*(6*s*s+6*n*n+4*128*n+16*1025*6*4+
             8*64*6*(2*receiver_elements)+8*64*n+3*receiver_elements)
    estimate=old['working_set_policy_bytes']+extra
    if estimate>memory_budget:raise ValueError('P2 diagnostic working-set policy exceeds budget before assembly')
    return dict(old,receiver_cells_each=receiver_elements,receiver_elements_each=receiver_elements,
        receiver_order=2,receiver_nodes_each=2*receiver_elements+1,
        receiver_quadrature_points_each=6*receiver_elements,
        maximum_receiver_quadrature_points_each=12*receiver_elements,
        diagnostic_workspace_bytes=extra,working_set_policy_bytes=estimate,
        note='Conservative planning heuristic, not an OS-enforced or Windows peak-memory guarantee.')


def build_receiver(edge=1.,degree=2,closure_fraction=0.,elements=32,area=None,
                   fluid_density=1.,bulk_modulus=1.,side=1,quadrature_order=6):
    volume.edge_kinematics(0.,edge,degree,closure_fraction)
    if isinstance(elements,bool) or not isinstance(elements,int) or elements not in (4,8,16,32):
        raise ValueError('P2 receiver elements must be integer 4,8,16,32')
    if isinstance(quadrature_order,bool) or not isinstance(quadrature_order,int) or not 6<=quadrature_order<=12:
        raise ValueError('P2 quadrature order must be integer 6..12; no underintegration')
    if isinstance(side,bool) or side not in (-1,1):raise ValueError('Side must be -1 or +1')
    real=volume.base._real;area=real(.01*edge**2 if area is None else area,'area',True)
    rho=real(fluid_density,'fluid density',True);bulk=real(bulk_modulus,'bulk modulus',True)
    xi,ww=leggauss(quadrature_order);local=(xi+1)/2;nf=2*elements
    values,derivatives=shape_functions(local)
    u=((np.arange(elements)[:,None]+local)/elements).ravel()
    weights=np.tile(ww/(2*elements),elements);count=len(u)
    basis=np.zeros((count,nf+1));gradient=np.zeros_like(basis)
    connectivity=2*np.arange(elements)[:,None]+np.arange(3)
    for cell,ids in enumerate(connectivity):
        rows=np.arange(cell*quadrature_order,(cell+1)*quadrature_order)
        basis[np.ix_(rows,ids)]=values;gradient[np.ix_(rows,ids)]=elements*derivatives
    g=volume.edge_kinematics(u,edge,degree,closure_fraction)
    ell=g['arc_density'];xd=g['x_d'];j=area*ell;jd=area*g['arc_derivative']
    tangent=np.column_stack((g['x_u']/ell,np.full(count,-side*edge/2)/ell))
    bx=np.column_stack((xd,tangent[:,0,None]*basis/area))
    by=np.column_stack((np.zeros(count),tangent[:,1,None]*basis/area))
    mass=rho*(bx.T@((weights*j)[:,None]*bx)+by.T@((weights*j)[:,None]*by))
    strain=np.column_stack((jd,gradient));stiffness=bulk*strain.T@((weights/j)[:,None]*strain)
    mass,raw_m=_symmetric(mass);stiffness,raw_k=_symmetric(stiffness)
    vol=float(weights@j);vd=float(weights@jd)
    content=np.r_[vd,-1.,np.zeros(nf-1),1.]
    normal_mass=float(rho*np.sum(weights*j*xd**2*tangent[:,1]**2))
    return dict(edge=edge,degree=degree,closure_fraction=closure_fraction,n=nf,
        elements=elements,polynomial_order=2,node_count=nf+1,connectivity=connectivity,
        area=area,density=rho,bulk_modulus=bulk,wave_speed=math.sqrt(bulk/rho),side=side,
        M=mass,K=stiffness,u=u,weights=weights,basis=basis,gradient=gradient,J=j,J_d=jd,
        tangent=tangent,r_d=np.column_stack((xd,np.zeros(count))),Bx=bx,By=by,
        strain_map=strain,volume=vol,volume_derivative=vd,content_vector=content,
        normal_carrier_mass=normal_mass,fluid_indices=np.arange(2,nf+1),
        nodes=np.linspace(0,1,nf+1),raw_symmetry=dict(M=raw_m,K=raw_k),
        n_convention='n is nodal intervals for legacy vector/readout compatibility; elements is the P2 cell count.')


def linear_prolongation(model,coarse):
    """Exact embedding ONLY if every P1 knot is a P2 element boundary.

    Shared nodes with P1(64) do not embed a kink inside a P2(32) polynomial.
    This map certifies trial-space identities; it never resets a dynamic state.
    """
    ne=model['receiver_elements'];nc=coarse['receiver_n'];nf=2*ne;np_=model['n']
    if coarse.get('receiver_order',1)!=1 or ne%nc or coarse['n']!=np_ or coarse['gap_n']!=model['gap_n']:
        raise ValueError('P1 knots must align with P2 element boundaries and use the same gap/ports')
    keys=('edge','degree','closure_fraction','density','solid_mass','solid_stiffness')
    if any(model[k]!=coarse[k] for k in keys) or any(
        a[k]!=b[k] for a,b in zip(model['lines'],coarse['lines']) for k in ('area','bulk_modulus','side')):
        raise ValueError('Same physical coefficients and geometry required for an embedding')
    out=np.zeros((model['size'],coarse['size']));out[0,0]=1.
    out[2*nf-1,2*nc-1]=1.;out[2*nf:,2*nc:]=np.eye(2*np_-1)
    interpolation=partitioned._node_interpolation(nf,nc)
    for e in range(2):
        out[1+e*(nf-1):1+(e+1)*(nf-1)]=interpolation[1:-1]@coarse['line_maps'][e][1:]
    return out


def build_quadratic_bridge(gap_n=32,receiver_elements=32,port_n=32,*,edge=1.,degree=2,
        closure_fraction=0.,fluid_density=1.,receiver_areas=None,bulk_moduli=(1.,1.),
        face_areal_density=1.,plate_rigidity=1.,memory_budget=MAX_BUDGET,quadrature_order=6):
    plan=allocation_plan(gap_n,receiver_elements,port_n,memory_budget)
    if isinstance(quadrature_order,bool) or not isinstance(quadrature_order,int) or not 6<=quadrature_order<=12:
        raise ValueError('P2 quadrature order must be integer 6..12; no underintegration')
    plan=dict(plan,receiver_quadrature_points_each=quadrature_order*receiver_elements)
    seed=partitioned.build_partitioned_bridge(gap_n,port_n,port_n,edge=edge,degree=degree,
        closure_fraction=closure_fraction,fluid_density=fluid_density,receiver_areas=receiver_areas,
        bulk_moduli=bulk_moduli,face_areal_density=face_areal_density,plate_rigidity=plate_rigidity,
        memory_budget=memory_budget)
    nf=2*receiver_elements;np_=port_n;size=plan['coordinates'];nz=2*nf-1
    gap_embedding=np.zeros((seed['size'],size));gap_embedding[0,0]=1.
    gap_embedding[2*np_:,2*nf:]=np.eye(2*np_-1)
    loading=seed['gap_loading']@gap_embedding;potentials=seed['gap_potentials']@gap_embedding
    mg=gap_embedding.T@seed['M_gap']@gap_embedding;injection=seed['injection_map']@gap_embedding
    lines=[build_receiver(edge,degree,closure_fraction,receiver_elements,line['area'],
        seed['density'],line['bulk_modulus'],line['side'],quadrature_order) for line in seed['lines']]
    mass=mg.copy();stiffness=np.zeros_like(mass);zmap=[];strains=[];contents=[];inlet_basis=[]
    for e,line in enumerate(lines):
        z=np.zeros((nf+2,size));z[0,0]=1.
        z[np.arange(2,nf+1),1+e*(nf-1)+np.arange(nf-1)]=1.
        z[-1,nz]=1. if e==0 else -1.;zmap.append(z)
        source=np.zeros((len(line['u']),np_));cells=np.minimum((line['u']*np_).astype(int),np_-1)
        source[np.arange(len(cells)),cells]=np_
        if not np.allclose(line['weights']@source,1.,atol=1e-13,rtol=0):
            raise RuntimeError('P2 quadrature lost exact total-volume port integration')
        strain=line['strain_map']@z-source@injection[e*np_:(e+1)*np_]
        mass+=z.T@line['M']@z
        stiffness+=line['bulk_modulus']*strain.T@((line['weights']/line['J'])[:,None]*strain)
        contents.append(z.T@line['content_vector']-injection[e*np_:(e+1)*np_].sum(axis=0))
        strains.append(strain);inlet_basis.append(source)
    mass[0,0]+=seed['solid_mass'];stiffness[0,0]+=seed['solid_stiffness']
    mass,raw_m=_symmetric(mass);stiffness,raw_k=_symmetric(stiffness)
    result=dict(seed)
    result.update(receiver_n=nf,receiver_elements=receiver_elements,receiver_order=2,
        receiver_nodes=nf+1,size=size,M=mass,K=stiffness,M_gap=mg,lines=lines,line_maps=zmap,
        strains=strains,inlet_basis=inlet_basis,content_vectors=contents,injection_map=injection,
        gap_loading=loading,gap_potentials=potentials,allocation=plan,
        raw_symmetry=dict(M=raw_m,K=raw_k),gap_coordinate_embedding=gap_embedding)
    prolong=linear_prolongation(result,seed);loops=prolong@seed['loop_basis']
    if np.max(abs(loading.sum(axis=0)))>1e-11*max(1.,np.max(abs(loading))):
        raise ValueError('Incompatible P2 gap flux; no source mean subtraction')
    residual=np.linalg.norm(seed['gap_matrix']@potentials-loading)/(1+np.linalg.norm(loading))
    if residual>1e-10:raise RuntimeError('P2 gap lifting failed')
    if np.linalg.norm(stiffness@loops)>1e-9*(1+np.linalg.norm(stiffness)):
        raise RuntimeError('P2 assembly lost a circulation direction')
    result.update(loop_basis=loops,seed_prolongation=prolong,gap_residual=float(residual))
    return result


def study(degree=2,memory_budget=MAX_BUDGET):
    # All seven cases preflight before ANY assembly. P1 uses unchanged builders.
    plans={key:(allocation_plan(32,count,ports,memory_budget) if basis=='P2' else
                refined.allocation_plan(32,count,ports,memory_budget))
           for key,(basis,count,ports) in CONFIGURATIONS.items()}
    # A user cannot relax the fixed 512 MiB policy even if early cases are P1.
    if isinstance(memory_budget,bool) or not isinstance(memory_budget,int) or not 0<memory_budget<=MAX_BUDGET:
        raise ValueError('Positive integer memory budget no greater than 512 MiB required')
    force=pulse.Pulse();times=np.linspace(0.,2.,513);dense_times=np.linspace(0.,2.,1025)
    traces={};dense={};phases={};rows={}
    for key,(basis,count,ports) in CONFIGURATIONS.items():
        builder=build_quadratic_bridge if basis=='P2' else refined.build_refined_receiver
        model=builder(32,count,ports,degree=degree,memory_budget=memory_budget)
        static=reference.static_shape(model)
        static_row={name:static[name] for name in ('effective_stiffness','compliance','stiffness_relative_error','identity_residual_absolute')}
        del static
        prepared=pulse.prepare(model);trace=pulse.simulate(prepared,times,force)
        recovered=factorial.recover_half_edge_flux(model,trace['v'])
        phase=pulse.phase_readout(prepared,force,128);phase_check=pulse.phase_readout(prepared,force,256)
        traces[key]={name:trace[name].copy() for name in ('time',*pulse.OBSERVABLES)}
        dense[key]=refined.probe_readouts(prepared,dense_times,force);phases[key]=phase
        recovery=float(np.max(abs(recovered-trace['half_edge_flux'])))
        flux_scale=float(np.max(abs(trace['half_edge_flux'])))
        diagnostics={name:trace[name] for name in ('energy_work_relative','work_refinement_relative',
            'pressure_match_absolute','pressure_scale','gap_power_identity_absolute',
            'mechanical_force_identity_absolute','content_identity_absolute',
            'relative_squeeze_peak','relative_pressure_peak')}
        rows[key]=dict(basis=basis,receiver_elements=count,receiver_nodes=model['receiver_n']+1,
            ports=ports,size=model['size'],circulation_modes=int(np.sum(prepared['lam']==0)),
            positive_modes=int(np.sum(prepared['lam']>0)),diagnostics=diagnostics,static=static_row,
            half_flux_recovery_relative=recovery/flux_scale if flux_scale else 0.,phase=phase,
            phase_quadrature_change=pulse.wrapped_phase_difference(phase['phase'],phase_check['phase'])
                if phase['phase'] is not None and phase_check['phase'] is not None else None,
            raw_symmetry=model.get('raw_symmetry'),allocation=plans[key])
        del prepared,trace,recovered,model
    comparisons={key:pulse.compare(traces[a],traces[b],phases[a],phases[b]) for key,(a,b) in PAIRS.items()}
    dense_comparisons={key:pulse.compare(dense[a],dense[b],phases[a],phases[b]) for key,(a,b) in PAIRS.items()}
    return dict(degree=degree,configurations={k:list(v) for k,v in CONFIGURATIONS.items()},rows=rows,
        effects=factorial.signed_effects({k:traces[k] for k in factorial.CASES}),
        effects_1025=factorial.signed_effects({k:dense[k] for k in factorial.CASES}),
        comparisons=comparisons,comparisons_1025=dense_comparisons,
        force_amplitude=force.amplitude,force_duration=force.duration,observation_interval=[0.,2.],
        observation_count=513,dense_observation_count=1025,space_tolerance=pulse.SPACE_TOLERANCE,
        phase_tolerance=pulse.PHASE_TOLERANCE,
        factor_definition='Same-node basis replacement P1(64) -> P2(32), crossed with ports16 ->32; not a nested p refinement.',
        nested_control='P1(32) -> P2(32), at ports16 and32. P2(16)->P2(32) only at ports16.',
        certified_continuum_error_bound=False,full_joint_convergence_demonstrated=False,
        physical_subject_phase_law_proved=False,optical_stage64_started=False)


if __name__=='__main__':
    print(json.dumps(dict(studies=[study(2),study(3)]),indent=2,allow_nan=False))
