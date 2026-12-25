"""Finite conservative boundary receiver for the triangular squeeze component.

Two finite acoustic lines live on the reference edge labels, with a common tip
node. Their A, L and c are DECLARED inputs, not extracted SDF cavity anatomy.
This is a fixed-reference, linear, Eulerian power-port load. Motion/volume work
of actual moving receivers, full exterior fluid and physical gravity are absent.
The uniform compression state and all initial phases are retained.
"""
import math
import numpy as np
from scipy.linalg import cholesky, eigh, expm, null_space, solve_triangular
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
import triangular_gap_added_mass as base


def _positive(value,name):
    value=base._real(value,name,True)
    return value


def _pair(values,name):
    values=np.asarray(values,dtype=float)
    if values.shape!=(2,) or not np.isfinite(values).all() or np.any(values<=0):
        raise ValueError(name+' must contain two finite positive values')
    return values


def build_receiver(edge=1.,degree=2,closure_fraction=0.,n=32,fluid_density=1.,
                   line_areas=None,line_lengths=None,wave_speeds=(1.,1.),quadrature_order=4):
    # Reuse the verified component without changing its files or boundary case.
    vent=base.solve_gap(edge,degree,closure_fraction,n,fluid_density,
                        quadrature_order=quadrature_order)
    density=_positive(fluid_density,'fluid density');f=vent['face']
    rho=f['radial_height'];alpha=f['half_gap_angle']
    areas=_pair((.01*edge**2,.01*edge**2) if line_areas is None else line_areas,'line areas')
    reference_length=math.hypot(rho*math.cos(alpha),edge/2)
    lengths=_pair((reference_length,reference_length) if line_lengths is None else line_lengths,'line lengths')
    speeds=_pair(wave_speeds,'wave speeds')
    nodes,tri,interior,grad,det,bary,w,uq=base._mesh(float(edge),n,quadrature_order)
    g=base.graph_geometry(uq,edge,degree,closure_fraction)
    integral=lambda a:det*np.sum(w*a,axis=1)
    gu=grad[:,:,0];gz=grad[:,:,1]
    loc=integral(g['a_u'])[:,None,None]*gu[:,:,None]*gu[:,None,:]
    loc+=integral(g['a_z'])[:,None,None]*gz[:,:,None]*gz[:,None,:]
    locd=integral(g['a_u_derivative'])[:,None,None]*gu[:,:,None]*gu[:,None,:]
    locd+=integral(g['a_z_derivative'])[:,None,None]*gz[:,:,None]*gz[:,None,:]
    rows=np.repeat(tri,3,axis=1).ravel();cols=np.tile(tri,(1,3)).ravel()
    shape=(len(nodes),len(nodes))
    k=coo_matrix((loc.ravel(),(rows,cols)),shape=shape).tocsr()
    kd=coo_matrix((locd.ravel(),(rows,cols)),shape=shape).tocsr()
    rhs=np.zeros(len(nodes));local_b=det[:,None]*((g['source_pullback']*w)@bary)
    np.add.at(rhs,tri.ravel(),local_b.ravel())
    boundary=np.setdiff1d(np.arange(len(nodes)),interior);size=len(boundary)
    lookup={int(node):i for i,node in enumerate(boundary)}
    k_ii=k[interior][:,interior].tocsc();k_ib=k[interior][:,boundary].toarray()
    factor=splu(k_ii)
    psi=factor.solve(rhs[interior]);extension=-factor.solve(k_ib)
    schur_gap=k[boundary][:,boundary].toarray()+k_ib.T@extension
    h=rhs[boundary]-k_ib.T@psi
    compliance=np.zeros((size,size));line_k=np.zeros((size,size));edge_nodes=[]
    u=nodes[:,0];z=nodes[:,1]
    for side,sign in enumerate((-1.,1.)):
        ids=np.flatnonzero(np.isclose(z,sign*edge*(1-u)/2,atol=1e-13*edge,rtol=1e-12))
        ids=ids[np.argsort(u[ids])];indices=np.array([lookup[int(i)] for i in ids])
        if len(indices)!=n+1:raise RuntimeError('Unexpected edge trace topology')
        edge_nodes.append(indices)
        for left,right in zip(indices[:-1],indices[1:]):
            pair=np.ix_([left,right],[left,right]);ds=lengths[side]/n
            line_k[pair]+=areas[side]/ds*np.array([[1.,-1.],[-1.,1.]])
            compliance[pair]+=areas[side]*ds/(6*speeds[side]**2)*np.array([[2.,1.],[1.,2.]])
    s=(schur_gap+schur_gap.T)/2+line_k
    ones=np.ones(size);total_c=float(ones@compliance@ones)
    kernel_residual=float(np.linalg.norm(s@ones)/(1+np.linalg.norm(s)))
    if kernel_residual>1e-10:raise RuntimeError('Constant boundary state lost')
    # Separate the KNOWN constant mode analytically, but KEEP it and its load.
    # This is NOT source-mean subtraction: g0 = H/sqrt(total C) remains nonzero.
    chol=cholesky(compliance,lower=True)
    whitened=solve_triangular(chol,s,lower=True)
    whitened=solve_triangular(chol,whitened.T,lower=True).T
    z0=chol.T@ones/math.sqrt(total_c);q=null_space(z0[None,:])
    small=q.T@whitened@q
    lam,vec=eigh((small+small.T)/2)
    if lam[0]<=0:raise RuntimeError('Nonpositive nonuniform receiver mode')
    modes=np.column_stack((ones/math.sqrt(total_c),solve_triangular(chol.T,q@vec,lower=False)))
    eigenvalues=np.r_[0.,lam];coupling=modes.T@h
    mass=float(density*rhs[interior]@psi)
    if not np.isclose(mass,vent['added_mass'],rtol=1e-11,atol=1e-15):
        raise RuntimeError('Pressure-release baseline was not recovered')
    return {'edge':edge,'degree':degree,'closure_fraction':closure_fraction,'n':n,
            'density':density,'vented_mass':mass,'vented_mass_derivative':vent['mass_squeeze_derivative'],
            'S':s,'C':compliance,'S_gap':schur_gap,'S_line':line_k,'h':h,
            'eigenvalues':eigenvalues,'modes':modes,'coupling':coupling,
            'total_compliance':total_c,'wall_area':float(rhs.sum()),
            'compression_stiffness':density*coupling[0]**2,
            'line_areas':areas,'line_lengths':lengths,'wave_speeds':speeds,
            'nodes':nodes,'boundary':boundary,'interior':interior,'edge_nodes':edge_nodes,
            'gap_matrix':k,'gap_derivative':kd,'rhs':rhs,'psi':psi,'extension':extension,
            'constant_mode_residual':kernel_residual}


def frequency_response(model,omega):
    omega=_positive(omega,'angular frequency');lam=model['eigenvalues'];h=model['coupling']
    denominator=lam-omega**2
    distance=float(np.min(np.abs(denominator)/(1+lam+omega**2)))
    if distance<1e-9:
        raise ValueError('At or too close to a receiver pole; no regularization or branch crossing.')
    boundary=model['modes']@(h/denominator)
    potential=np.empty(len(model['nodes']))
    potential[model['boundary']]=boundary
    potential[model['interior']]=model['psi']+model['extension']@boundary
    effective=model['vented_mass']+model['density']*np.sum(h*h/denominator)
    derivative=-model['density']*float(potential@(model['gap_derivative']@potential))
    return {'effective_mass':float(effective),'mass_squeeze_derivative':derivative,
            'relative_pole_distance':distance,'potential':potential}


def laplace_impedance(model,s):
    s=complex(s)
    if not np.isfinite(s) or s.real<=0:raise ValueError('Use finite Re(s)>0; this is not added physical damping')
    return s*model['vented_mass']+model['density']*np.sum(model['coupling']**2*s/(s*s+model['eigenvalues']))


def memory_kernel(model,times):
    times=np.asarray(times,dtype=float)
    if not np.isfinite(times).all() or np.any(times<0):raise ValueError('Causal times must be finite and nonnegative')
    return model['density']*(np.cos(times[...,None]*np.sqrt(model['eigenvalues']))@(model['coupling']**2))


def initial_state(model,displacement=0.,velocity=0.,potential=None,pressure=None):
    size=len(model['h']);c=model['C'];e=model['modes']
    def field(value):
        v=np.zeros(size) if value is None else np.asarray(value,dtype=float)
        if v.shape!=(size,) or not np.isfinite(v).all():raise ValueError('Invalid boundary field')
        return v
    d=base._real(displacement,'incremental displacement');v=base._real(velocity,'velocity')
    return np.r_[d,v,e.T@c@field(potential),e.T@c@field(pressure)/model['density']]


def closed_generator(model,body_mass=1.,body_stiffness=4.):
    """Intrinsic TWO-flexible-face squeeze mass/tangent, not an external spring.

    Defaults 1 and 4 are normalized energy-witness inputs, not SDF material data.
    """
    mass=_positive(body_mass,'body mass')+model['vented_mass']
    stiffness=_positive(body_stiffness,'body stiffness');size=len(model['h'])
    a=np.zeros((2+2*size,2+2*size));a[0,1]=1.
    a[1,0]=-stiffness/mass;a[1,2+size:]=-model['density']*model['coupling']/mass
    a[2:2+size,2+size:]=np.eye(size)
    a[2+size:,2:2+size]=-np.diag(model['eigenvalues'])
    a[2+size:,1]=model['coupling']
    return a


def _state(model,state):
    state=np.asarray(state,dtype=float)
    if state.shape!=(2+2*len(model['h']),) or not np.isfinite(state).all():raise ValueError('Invalid closed state')
    return state


def advance_closed(model,state,time,body_mass=1.,body_stiffness=4.):
    state=_state(model,state);time=base._real(time,'time')
    if time<0:raise ValueError('Use nonnegative elapsed time')
    return expm(time*closed_generator(model,body_mass,body_stiffness))@state


def closed_energy(model,state,body_mass=1.,body_stiffness=4.):
    state=_state(model,state);size=len(model['h']);q=state[2:2+size];p=state[2+size:]
    mass=_positive(body_mass,'body mass')+model['vented_mass'];k=_positive(body_stiffness,'body stiffness')
    return .5*(mass*state[1]**2+k*state[0]**2+model['density']*(p@p+(model['eigenvalues']*q)@q))


def compression_content(model,state):
    state=_state(model,state);size=len(model['h'])
    return math.sqrt(model['total_compliance'])*(state[2+size]-model['coupling'][0]*state[0])


def reference_demo():
    print('FINITE FIXED-REFERENCE EDGE LOAD; not actual SDF cavity anatomy or optical validation')
    for n in (8,16,32,64):
        m=build_receiver(n=n);bright=np.flatnonzero(m['coupling'][1:]**2>1e-10*np.max(m['coupling']**2))+1
        print('n=%d boundary=%d Mvent=%.12g Kcompression=%.12g first_bright_omega=%.12g' %
              (n,len(m['h']),m['vented_mass'],m['compression_stiffness'],math.sqrt(m['eigenvalues'][bright[0]])))
    m=build_receiver(n=32)
    print('First positive receiver frequencies:',np.sqrt(m['eigenvalues'][1:7]))
    for omega in (.5,1.,2.,4.,8.):
        r=frequency_response(m,omega)
        print('omega=%.6g effective_M=%.12g partial_M_d=%.12g pole_distance=%.4g' %
              (omega,r['effective_mass'],r['mass_squeeze_derivative'],r['relative_pole_distance']))
    print('Positive-real probe Re Z(.2+2i):',laplace_impedance(m,.2+2j).real)
    m=build_receiver(n=16);state=initial_state(m,displacement=1e-4,velocity=-2e-4)
    energy=closed_energy(m,state);content=compression_content(m,state)
    error=0.;content_error=0.
    for time in (.1,.5,1.,2.):
        final=advance_closed(m,state,time)
        error=max(error,abs(closed_energy(m,final)/energy-1))
        content_error=max(content_error,abs(compression_content(m,final)-content))
    print('Closed normalized witness: max relative energy change=',error,'content change=',content_error)
    print('All initial states retained; no pressure mean subtraction, cycle reset or energy injection.')


if __name__=='__main__':reference_demo()
