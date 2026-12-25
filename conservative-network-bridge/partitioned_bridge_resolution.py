"""Separate gap, receiver and port resolution in the unchanged linear reference.

Nested P0 volume ports use the exact dual P1 trace pairing. Old modules and
mesh guards are NOT edited or monkeypatched. This is a Galerkin resolution
experiment, not new inlet physics or a proof of continuum/physical accuracy.
Norms of response increments do not add; the signed increments do.
"""
import json
import numpy as np
import smooth_forced_bridge_convergence as pulse

bridge=pulse.bridge
COMPONENTS=('gap','receiver','interaction','ports')


def allocation_plan(gap_n,receiver_n,port_n,memory_budget=512*1024**2):
    for name,n in (('gap',gap_n),('receiver',receiver_n),('ports',port_n)):
        if isinstance(n,bool) or not isinstance(n,int) or n not in (4,8,16,32):
            raise ValueError(name+' resolution must be integer 4,8,16,32; existing caps are not bypassed')
    if gap_n%port_n or receiver_n%port_n:raise ValueError('Port partition must divide both bulk meshes')
    if isinstance(memory_budget,bool) or not isinstance(memory_budget,int) or memory_budget<=0:
        raise ValueError('Positive integer memory budget required')
    nodes=(gap_n+1)*(gap_n+2)//2;size=2*receiver_n+2*port_n-1
    # Also account for the existing matched reference used to supply the gap.
    max_size=max(size,4*gap_n-1)
    principal=8*(4*nodes*max_size+4*nodes*gap_n+16*max_size**2+48*max(gap_n,receiver_n)*max_size+36*gap_n**2)
    modal_work=8*16*(256*16)*max_size
    estimate=4*(principal+modal_work)+64*1024**2
    if estimate>memory_budget:raise ValueError('Estimated working-set policy exceeds budget before assembly')
    return {'gap_nodes':nodes,'gap_triangles':gap_n**2,'receiver_cells_each':receiver_n,
            'ports_each':port_n,'coordinates':size,'circulation_modes':2*port_n-1,
            'principal_array_estimate_bytes':principal,'modal_work_estimate_bytes':modal_work,
            'working_set_policy_bytes':estimate,'memory_budget_bytes':memory_budget,
            'note':'Conservative planning heuristic, not an OS-enforced or platform-independent peak-memory bound.'}


def port_prolongation(gap_n,port_n):
    """Fine gap-segment TOTAL volumes from coarse port TOTAL volumes."""
    if isinstance(gap_n,bool) or isinstance(port_n,bool) or not isinstance(gap_n,int) or not isinstance(port_n,int):
        raise ValueError('Integer port grids required')
    if port_n<=0 or gap_n<=0 or gap_n%port_n:raise ValueError('Nested port grids required')
    matrix=np.zeros((2*gap_n,2*port_n));ratio=gap_n//port_n
    for e in range(2):
        for j in range(gap_n):matrix[e*gap_n+j,e*port_n+j//ratio]=1/ratio
    return matrix


def _node_interpolation(fine_n,coarse_n):
    x=np.arange(fine_n+1)*coarse_n/fine_n
    left=np.minimum(np.floor(x).astype(int),coarse_n-1);fraction=x-left
    out=np.zeros((fine_n+1,coarse_n+1));rows=np.arange(fine_n+1)
    out[rows,left]=1-fraction;out[rows,left+1]=fraction
    return out


def build_partitioned_bridge(gap_n=16,receiver_n=16,port_n=8,*,edge=1.,degree=2,
        closure_fraction=0.,fluid_density=1.,receiver_areas=None,bulk_moduli=(1.,1.),
        face_areal_density=1.,plate_rigidity=1.,memory_budget=512*1024**2):
    plan=allocation_plan(gap_n,receiver_n,port_n,memory_budget)
    reference=bridge.build_bridge(edge,degree,closure_fraction,gap_n,fluid_density,
        receiver_areas,bulk_moduli,face_areal_density,plate_rigidity)
    nr=receiver_n;np_=port_n;size=plan['coordinates'];nz=2*nr-1;ystart=1+nz
    lines=[bridge.carrier.build_receiver(edge,degree,closure_fraction,nr,line['area'],
               reference['density'],line['bulk_modulus'],side=line['side']) for line in reference['lines']]
    zmap=[]
    for e in range(2):
        z=np.zeros((nr+2,size));z[0,0]=1.
        z[np.arange(2,nr+1),1+e*(nr-1)+np.arange(nr-1)]=1.
        z[-1,nz]=1. if e==0 else -1.;zmap.append(z)
    injection=np.zeros((2*np_,size));injection[:-1,ystart:]=np.eye(2*np_-1)
    injection[-1,0]=reference['gap_wall_flux'];injection[-1,ystart:]=-1.
    prolongation=port_prolongation(gap_n,np_)
    trace=reference['gap_trace']@prolongation
    loading=-trace@injection;loading[:,0]+=reference['gap_source']
    if np.max(abs(loading.sum(axis=0)))>1e-11*max(1.,np.max(abs(loading))):
        raise ValueError('Incompatible partitioned gap flux; no source mean subtraction')
    solution=reference['gap_factor'].solve(np.vstack((loading,np.zeros((1,size)))))
    potentials=solution[:-1];rho=reference['density']
    residual=np.linalg.norm(reference['gap_matrix']@potentials-loading)/(1+np.linalg.norm(loading))
    if residual>1e-10:raise RuntimeError('Partitioned Neumann solve failed')
    mg=rho*loading.T@potentials;mass=mg.copy();stiffness=np.zeros_like(mass)
    strains=[];contents=[];inlet_basis=[]
    for e,line in enumerate(lines):
        source=np.zeros((len(line['u']),np_));cells=np.minimum((line['u']*np_).astype(int),np_-1)
        source[np.arange(len(cells)),cells]=np_
        if not np.allclose(line['weights']@source,np.ones(np_),atol=1e-13):
            raise RuntimeError('Receiver quadrature did not resolve the volume ports')
        strain=line['strain_map']@zmap[e]-source@injection[e*np_:(e+1)*np_]
        mass+=zmap[e].T@line['M']@zmap[e]
        stiffness+=line['bulk_modulus']*strain.T@((line['weights']/line['J'])[:,None]*strain)
        contents.append(zmap[e].T@line['content_vector']-injection[e*np_:(e+1)*np_].sum(axis=0))
        strains.append(strain);inlet_basis.append(source)
    mass[0,0]+=reference['solid_mass'];stiffness[0,0]+=reference['solid_stiffness']
    # Only coarse-port-linear Z fields have zero strain when nr > np_.
    loops=np.zeros((size,2*np_-1));interpolation=_node_interpolation(nr,np_);coarse_fields=[]
    for e in range(2):
        coarse=np.zeros((np_+1,2*np_-1))
        coarse[np.arange(1,np_),e*(np_-1)+np.arange(np_-1)]=1.
        coarse[-1,-1]=1. if e==0 else -1.;coarse_fields.append(coarse)
        loops[1+e*(nr-1):1+(e+1)*(nr-1)]=interpolation[1:-1]@coarse
    loops[nz,-1]=1.
    loops[ystart:]=np.vstack([np.diff(c,axis=0) for c in coarse_fields])[:-1]
    if np.linalg.norm(stiffness@loops)>1e-9*(1+np.linalg.norm(stiffness)):
        raise RuntimeError('Exact partitioned circulation kernel was lost')
    result=dict(reference)
    result.update(n=np_,gap_n=gap_n,receiver_n=nr,port_n=np_,size=size,
        M=(mass+mass.T)/2,K=(stiffness+stiffness.T)/2,M_gap=(mg+mg.T)/2,lines=lines,
        line_maps=zmap,strains=strains,inlet_basis=inlet_basis,content_vectors=contents,
        injection_map=injection,gap_trace=trace,gap_loading=loading,gap_potentials=potentials,
        gap_residual=float(residual),loop_basis=loops,port_prolongation=prolongation,allocation=plan)
    # n denotes the PORT partition for legacy half-edge readouts and raw flow checks.
    # Each receiver's own line['n'] remains its independent axial resolution.
    return result


def attribution(traces):
    a,b,c,d,e=[traces[key] for key in ('A','B','C','D','E')]
    if not all(np.array_equal(item['time'],e['time']) for item in (a,b,c,d)):
        raise ValueError('Identical physical times required; no phase alignment')
    results={}
    for observable in pulse.OBSERVABLES:
        pieces={'gap':b[observable]-a[observable],
                'receiver':c[observable]-a[observable],
                'interaction':d[observable]-b[observable]-c[observable]+a[observable],
                'ports':e[observable]-d[observable]}
        total=e[observable]-a[observable];scale=float(np.max(abs(e[observable])))
        norms={key:float(np.max(abs(value))) for key,value in pieces.items()}
        relative={key:(value/scale if scale else (0. if value==0 else None)) for key,value in norms.items()}
        closure=float(np.max(abs(sum(pieces.values())-total)))
        results[observable]={'total_relative_change':float(np.max(abs(total)))/scale if scale else None,
            'increment_relative_norms':relative,'signed_identity_absolute_residual':closure,
            'dominant_increment':max(norms,key=norms.get),
            'note':'Signed increments add exactly; their norms and percentages do not.'}
    return results


def resolution_study(degree=2):
    force=pulse.Pulse();times=np.linspace(0.,2.,513);cache={};levels=[]
    for coarse in (8,16):
        fine=2*coarse
        configurations={'A':(coarse,coarse,coarse),'B':(fine,coarse,coarse),
                        'C':(coarse,fine,coarse),'D':(fine,fine,coarse),'E':(fine,fine,fine)}
        cases={}
        for key,grids in configurations.items():
            if grids not in cache:
                model=build_partitioned_bridge(*grids,degree=degree);prepared=pulse.prepare(model)
                output=pulse.simulate(prepared,times,force)
                phase=pulse.phase_readout(prepared,force,128);phase2=pulse.phase_readout(prepared,force,256)
                diagnostics={name:output[name] for name in ('energy_work_relative','work_refinement_relative',
                    'pressure_match_absolute','pressure_scale','gap_power_identity_absolute','content_identity_absolute')}
                diagnostics.update(size=model['size'],null_modes=int(np.sum(prepared['lam']==0)),
                    phase_quadrature_change=pulse.wrapped_phase_difference(phase['phase'],phase2['phase'])
                        if phase['phase'] is not None and phase2['phase'] is not None else None)
                cache[grids]={'trace':{name:output[name] for name in ('time',*pulse.OBSERVABLES)},
                              'phase':phase,'diagnostics':diagnostics,'allocation':model['allocation']}
            cases[key]=cache[grids]
        traces={key:value['trace'] for key,value in cases.items()}
        comparison=pulse.compare(traces['A'],traces['E'],cases['A']['phase'],cases['E']['phase'])
        levels.append({'coarse':coarse,'fine':fine,'configurations':{key:list(value) for key,value in configurations.items()},
            'attribution':attribution(traces),'matched_comparison':comparison,
            'diagnostics':{key:value['diagnostics'] for key,value in cases.items()},
            'allocations':{key:value['allocation'] for key,value in cases.items()}})
    return {'degree':degree,'pulse_amplitude':force.amplitude,'pulse_duration':force.duration,
        'times':[0.,2.,513],'levels':levels,'unique_configurations':len(cache),
        'physical_parameters_changed':False,'old_mesh_caps_changed':False,
        'scope':'Path-dependent Galerkin response increments, not additive absolute error bounds or physical attribution.'}


if __name__=='__main__':print(json.dumps({'studies':[resolution_study(2),resolution_study(3)]},indent=2,allow_nan=False))
