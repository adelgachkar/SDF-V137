"""Conservative LINEAR mixed-dimensional reference: gap + two moving receivers.

Distributed relative-volume ports use the SAME edge label u on both sides.
A zero-storage side interface and a zero-volume common tip are DECLARED ideal
connections; real 3-D inlet/cavity anatomy and lateral entry inertia are absent.
Gap inertia is depth-averaged and incompressible; receivers are compressible,
slender and include their carrier motion. All coefficients are frozen at d0.
Two intrinsic face energies use the existing assumed heel witnesses. This is
not a nonlinear valve cycle, full fluid momentum model, EM or gravity validation.
"""
import math
import numpy as np
from scipy.linalg import cholesky, eigh, null_space, qr, solve_triangular
from scipy.sparse import bmat, coo_matrix, csc_matrix
from scipy.sparse.linalg import splu
import moving_receiver_carrier_response as carrier

base=carrier.volume.base


def _pair(values,name):
    values=np.asarray(values,dtype=float)
    if values.shape!=(2,) or not np.isfinite(values).all() or np.any(values<=0):
        raise ValueError(name+' requires two positive finite values')
    return values


def build_bridge(edge=1.,degree=2,closure_fraction=0.,n=8,fluid_density=1.,
                 receiver_areas=None,bulk_moduli=(1.,1.),face_areal_density=1.,plate_rigidity=1.):
    face=base.face_integrals(edge,degree)
    base.graph_geometry(0.,edge,degree,closure_fraction)
    if isinstance(n,bool) or not isinstance(n,int) or n not in (4,8,16,32):
        raise ValueError('Reference bridge mesh n must be integer 4,8,16,32')
    rho=base._real(fluid_density,'fluid density',True)
    mu=base._real(face_areal_density,'face areal density',True)
    rigidity=base._real(plate_rigidity,'intrinsic plate rigidity',True)
    areas=_pair((.01*edge**2,.01*edge**2) if receiver_areas is None else receiver_areas,'receiver areas')
    bulks=_pair(bulk_moduli,'bulk moduli')
    lines=[carrier.build_receiver(edge,degree,closure_fraction,n,float(areas[e]),rho,float(bulks[e]),side=sign)
           for e,sign in enumerate((-1,1))]
    budget=carrier.volume.volume_budget(edge,degree,closure_fraction,areas)
    hg=-budget['gap_volume_derivative'];nz=2*n-1;ny=2*n-1;size=1+nz+ny;ystart=1+nz
    zmap=[]
    for e in range(2):
        z=np.zeros((n+2,size));z[0,0]=1.
        z[np.arange(2,n+1),1+e*(n-1)+np.arange(n-1)]=1.
        z[-1,nz]=1. if e==0 else -1.  # both line directions point TOWARD the tip
        zmap.append(z)
    injection=np.zeros((2*n,size));injection[:-1,ystart:]=np.eye(ny)
    injection[-1,0]=hg;injection[-1,ystart:]=-1.

    # Full gap Neumann operator. Source mean is NEVER subtracted.
    nodes,tri,interior,grad,det,bary,w,uq=base._mesh(float(edge),n,4)
    g=base.graph_geometry(uq,edge,degree,closure_fraction)
    integrate=lambda v:det*np.sum(w*v,axis=1)
    gu=grad[:,:,0];gz=grad[:,:,1]
    local=integrate(g['a_u'])[:,None,None]*gu[:,:,None]*gu[:,None,:]
    local+=integrate(g['a_z'])[:,None,None]*gz[:,:,None]*gz[:,None,:]
    rows=np.repeat(tri,3,axis=1).ravel();cols=np.tile(tri,(1,3)).ravel()
    kg=coo_matrix((local.ravel(),(rows,cols)),shape=(len(nodes),len(nodes))).tocsc()
    be=np.zeros(len(nodes));lb=det[:,None]*((g['source_pullback']*w)@bary)
    np.add.at(be,tri.ravel(),lb.ravel())
    trace=np.zeros((len(nodes),2*n));sweep=np.zeros(len(nodes));edge_nodes=[]
    q,w1=np.polynomial.legendre.leggauss(6);t=(q+1)/2;w1=w1/2
    for e,sign in enumerate((-1,1)):
        ids=np.flatnonzero(np.isclose(nodes[:,1],sign*edge*(1-nodes[:,0])/2,atol=1e-13*edge,rtol=1e-12))
        ids=ids[np.argsort(nodes[ids,0])]
        if len(ids)!=n+1:raise RuntimeError('Unexpected gap edge topology')
        edge_nodes.append(ids)
        for j in range(n):
            trace[ids[j:j+2],e*n+j]=.5  # integral of P1 trace against unit cell volume
            geom=carrier.volume.edge_kinematics((j+t)/n,edge,degree,closure_fraction)
            cut=edge/2*geom['gap']*geom['x_d']
            sweep[ids[j]]+=np.sum(w1*cut*(1-t))/n
            sweep[ids[j+1]]+=np.sum(w1*cut*t)/n
    bg=be-sweep
    if not np.isclose(bg.sum(),hg,rtol=1e-11,atol=1e-14*edge**2):
        raise RuntimeError('Reynolds correction and material gap volume disagree')
    loading=-trace@injection;loading[:,0]+=bg
    if np.max(abs(loading.sum(axis=0)))>1e-11*max(1.,np.max(abs(loading))):
        raise ValueError('Incompatible incompressible gap flux; no source mean removal')
    ones=csc_matrix(np.ones((len(nodes),1)))
    augmented=bmat([[kg,ones],[ones.T,csc_matrix((1,1))]],format='csc')
    factor=splu(augmented)
    solution=factor.solve(np.vstack((loading,np.zeros((1,size)))))
    potentials=solution[:-1]
    residual=np.linalg.norm(kg@potentials-loading)/(1+np.linalg.norm(loading))
    if residual>1e-10:raise RuntimeError('Compatible Neumann residual exceeded tolerance')
    mg=rho*loading.T@potentials
    mass=mg.copy();stiffness=np.zeros((size,size));contents=[];strains=[];inlet_basis=[]
    for e,line in enumerate(lines):
        source=np.zeros((len(line['u']),n))
        source[np.arange(len(line['u'])),np.repeat(np.arange(n),6)]=n
        strain=line['strain_map']@zmap[e]-source@injection[e*n:(e+1)*n]
        mass+=zmap[e].T@line['M']@zmap[e]
        stiffness+=line['bulk_modulus']*strain.T@((line['weights']/line['J'])[:,None]*strain)
        contents.append(zmap[e].T@line['content_vector']-injection[e*n:(e+1)*n].sum(axis=0))
        strains.append(strain);inlet_basis.append(source)
    # Both faces: w_+ = +eta*psi/2, w_- = -eta*psi/2; no external replacement spring.
    solid_mass=.5*mu*face['area']*face['mass_fraction']
    solid_stiffness=.5*rigidity*face['bending_per_plate_rigidity']
    mass[0,0]+=solid_mass;stiffness[0,0]+=solid_stiffness
    # Exact circulating-material kernel: Y_cell = Z_right - Z_left, eta=0.
    loops=np.zeros((size,nz));loops[1:1+nz]=np.eye(nz)
    changes=np.vstack((np.diff(zmap[0][1:],axis=0),np.diff(zmap[1][1:],axis=0)))
    loops[ystart:]=changes[:-1,1:1+nz]
    if np.linalg.norm(stiffness@loops)>1e-9*(1+np.linalg.norm(stiffness)):
        raise RuntimeError('Known circulation kernel lost')
    return {'edge':edge,'degree':degree,'closure_fraction':closure_fraction,'n':n,'size':size,
            'density':rho,'M':(mass+mass.T)/2,'K':(stiffness+stiffness.T)/2,'M_gap':(mg+mg.T)/2,
            'lines':lines,'line_maps':zmap,'strains':strains,'inlet_basis':inlet_basis,
            'content_vectors':contents,'injection_map':injection,'gap_wall_flux':hg,
            'net_compression_area':budget['net_compression_area'],'volume_budget':budget,
            'gap_matrix':kg,'gap_trace':trace,'gap_loading':loading,'gap_potentials':potentials,
            'gap_source':bg,'gap_eulerian_source':be,'gap_boundary_sweep':sweep,'gap_factor':factor,
            'gap_nodes':nodes,'gap_edge_nodes':edge_nodes,'gap_residual':float(residual),
            'loop_basis':loops,'solid_mass':solid_mass,'solid_stiffness':solid_stiffness}


def _vector(model,value):
    v=np.asarray(value,dtype=float)
    if v.shape!=(model['size'],) or not np.isfinite(v).all():raise ValueError('Invalid bridge vector')
    return v


def _pressures(values):
    values=np.asarray(values,dtype=float)
    if values.shape!=(2,) or not np.isfinite(values).all():raise ValueError('Two finite initial pressure contents required')
    return values


def load(model,initial_pressures=(0.,0.)):
    p=_pressures(initial_pressures)
    return p[0]*model['content_vectors'][0]+p[1]*model['content_vectors'][1]


def fields(model,q,velocity,initial_pressures=(0.,0.)):
    q=_vector(model,q);v=_vector(model,velocity);p0=_pressures(initial_pressures)
    out=[]
    for e,line in enumerate(model['lines']):
        pressure=p0[e]-line['bulk_modulus']*(model['strains'][e]@q)/line['J']
        local=model['line_maps'][e]@v
        out.append({'pressure':pressure,'port_pressures':model['inlet_basis'][e].T@(line['weights']*pressure),
                    'relative_axial_flux':line['basis']@local[1:],
                    'absolute_velocity':np.column_stack((line['Bx']@local,line['By']@local))})
    return {'receivers':out,'relative_injection_rates':model['injection_map']@v,
            'gap_potential':model['gap_potentials']@v}


def energy(model,q,velocity,initial_pressures=(0.,0.)):
    q=_vector(model,q);v=_vector(model,velocity);f=fields(model,q,v,initial_pressures)
    potential=.5*model['solid_stiffness']*q[0]**2
    for line,field in zip(model['lines'],f['receivers']):
        potential+=.5*np.sum(line['weights']*line['J']*field['pressure']**2/line['bulk_modulus'])
    return float(.5*v@model['M']@v+potential)


def raw_gap_potential(model,eta_rate,injection_rates):
    rate=base._real(eta_rate,'eta rate');flows=np.asarray(injection_rates,dtype=float)
    if flows.shape!=(2*model['n'],) or not np.isfinite(flows).all():raise ValueError('Invalid distributed flow')
    mismatch=float(flows.sum()-model['gap_wall_flux']*rate)
    scale=max(np.linalg.norm(flows,1),abs(model['gap_wall_flux']*rate),np.finfo(float).tiny)
    if abs(mismatch)>1e-10*scale:raise ValueError('Incompatible relative gap flux; source mean is NOT subtracted')
    rhs=model['gap_source']*rate-model['gap_trace']@flows
    return model['gap_factor'].solve(np.r_[rhs,0.])[:-1]


def _spectral(model,clamped):
    active=np.arange(1,model['size']) if clamped else np.arange(model['size'])
    mass=model['M'][np.ix_(active,active)];stiff=model['K'][np.ix_(active,active)]
    chol=cholesky(mass,lower=True)
    zero,_=qr(chol.T@model['loop_basis'][active],mode='economic')
    complement=null_space(zero.T)
    whitened=solve_triangular(chol,stiff,lower=True)
    whitened=solve_triangular(chol,whitened.T,lower=True).T
    small=complement.T@whitened@complement
    lam,vectors=eigh((small+small.T)/2)
    if lam[0]<=0:raise RuntimeError('Nonpositive mode outside the known circulation kernel')
    modes=solve_triangular(chol.T,np.column_stack((zero,complement@vectors)),lower=False)
    return active,np.r_[np.zeros(zero.shape[1]),lam],modes


def initial_state(model,q=None,velocity=None,initial_pressures=(0.,0.),clamped=False):
    q=np.zeros(model['size']) if q is None else _vector(model,q).copy()
    v=np.zeros(model['size']) if velocity is None else _vector(model,velocity).copy()
    if clamped and (q[0]!=0 or v[0]!=0):raise ValueError('Clamped test requires eta=eta_dot=0; no projection')
    return {'q':q,'v':v,'initial_pressures':_pressures(initial_pressures).copy(),'clamped':bool(clamped)}


def advance_closed(model,state,time):
    time=base._real(time,'time')
    if time<0:raise ValueError('Nonnegative elapsed time required')
    q=_vector(model,state['q']);v=_vector(model,state['v']);clamped=state['clamped']
    if clamped and (q[0]!=0 or v[0]!=0):raise ValueError('Invalid clamped state; no phase projection')
    active,lam,modes=_spectral(model,clamped);mass=model['M'][np.ix_(active,active)]
    z=modes.T@mass@q[active];zd=modes.T@mass@v[active]
    forcing=modes.T@load(model,state['initial_pressures'])[active]
    zero=lam==0;positive=~zero
    zn=z+time*zd+.5*time*time*forcing;vd=zd+time*forcing
    omega=np.sqrt(lam[positive]);angle=omega*time
    c=np.cos(angle);s=np.sin(angle);g=forcing[positive]
    zn[positive]=c*z[positive]+s*zd[positive]/omega+2*np.sin(angle/2)**2*g/lam[positive]
    vd[positive]=-omega*s*z[positive]+c*zd[positive]+s*g/omega
    outq=q.copy();outv=v.copy();outq[active]=modes@zn;outv[active]=modes@vd
    return {'q':outq,'v':outv,'initial_pressures':_pressures(state['initial_pressures']).copy(),'clamped':clamped}


def acceleration(model,state):
    q=_vector(model,state['q']);active,lam,modes=_spectral(model,state['clamped'])
    rhs=(load(model,state['initial_pressures'])-model['K']@q)[active]
    # Complete mass-orthonormal basis, INCLUDING all circulation modes.
    out=np.zeros(model['size']);out[active]=modes@(modes.T@rhs)
    return out


def interface_audit(model,state):
    q=_vector(model,state['q']);v=_vector(model,state['v']);a=acceleration(model,state)
    f=fields(model,q,v,state['initial_pressures']);ports=np.concatenate([x['port_pressures'] for x in f['receivers']])
    pg0=model['density']*(model['gap_potentials']@a)
    # Constant pressure is recovered from matching, NOT set to zero by the potential gauge.
    offset=float(ports[-1]-model['gap_trace'][:,-1]@pg0)
    pg=pg0+offset;gap_ports=model['gap_trace'].T@pg
    power=float(ports@f['relative_injection_rates'])
    egdot=float(v@model['M_gap']@a)
    gap_power=float((model['gap_source']@pg)*v[0]-gap_ports@f['relative_injection_rates'])
    force_on_body=-float((model['M']@a+model['K']@q-load(model,state['initial_pressures']))[0])
    return {'receiver_port_pressures':ports,'gap_port_pressures':gap_ports,
            'pressure_match_residual':float(np.max(abs(ports-gap_ports))),
            'power_into_receivers':power,'power_out_of_gap':float(gap_ports@f['relative_injection_rates']),
            'gap_kinetic_energy_rate':egdot,'gap_power_identity':gap_power,
            'gap_pressure_offset':offset,'force_on_body':force_on_body}


def reference_demo():
    print('DISTRIBUTED LINEAR REFERENCE BRIDGE; not actual 3D cavities, nonlinear inlet momentum, EM or gravity')
    for n in (4,8,16,32):
        m=build_bridge(n=n);_,lam,_=_spectral(m,False)
        s=initial_state(m,initial_pressures=(1e-4,-1e-4),clamped=True)
        e=energy(m,s['q'],s['v'],s['initial_pressures'])
        final=advance_closed(m,s,.3);audit=interface_audit(m,final)
        print('n=%d size=%d loops=%d first_positive_omega=%.12g Hg=%.12g Htotal=%.12g' %
              (n,m['size'],np.sum(lam==0),math.sqrt(lam[lam>0][0]),m['gap_wall_flux'],m['net_compression_area']))
        print('contrast at t=.3: energy_relative=%.4g pressure_match=%.4g side_power=%.12g gap_dE=%.12g' %
              (energy(m,final['q'],final['v'],final['initial_pressures'])/e-1,
               audit['pressure_match_residual'],audit['power_into_receivers'],audit['gap_kinetic_energy_rate']))
    m=build_bridge(n=8);s=initial_state(m,initial_pressures=(1e-4,1e-4),clamped=True)
    print('Uniform pressure body force:',interface_audit(m,s)['force_on_body'],
          'expected:',-1e-4*m['net_compression_area'])
    print('Both intrinsic faces: mass=',m['solid_mass'],'stiffness=',m['solid_stiffness'])
    print('Known circulation states retained as zero-frequency drift; no source mean subtraction or phase reset.')


if __name__=='__main__':reference_demo()
