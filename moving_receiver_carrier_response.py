"""Linear material-frame acoustic RECEIVER COMPONENT with carrier inertia.

Same declared centerline and fixed area as moving_receiver_volume_work. This
is a slender, cross-section-averaged fluid ansatz, not actual SDF cavity anatomy.
It has an independent mechanical port and TWO END ports. It is NOT wired to
the previous gap's distributed edge ports or to the second receiver/junction.
All coefficients are frozen at the supplied reference closure; eta is a small
increment. No finite valve cycle, finite static preload or body-face replacement.
"""
import math
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg import eigh, solve
import moving_receiver_volume_work as volume


def _real(x,name,positive=False):
    return volume.base._real(x,name,positive)


def build_receiver(edge=1.,degree=2,closure_fraction=0.,n=16,area=None,
                   fluid_density=1.,bulk_modulus=1.,side=1,quadrature_order=6):
    volume.edge_kinematics(0.,edge,degree,closure_fraction)
    if isinstance(n,bool) or not isinstance(n,int) or not 2<=n<=64:
        raise ValueError('Receiver mesh n must be integer 2..64; not an optical grid cap')
    if isinstance(quadrature_order,bool) or not isinstance(quadrature_order,int) or not 4<=quadrature_order<=12:
        raise ValueError('Quadrature order must be integer 4..12')
    if side not in (-1,1):raise ValueError('Side must be -1 or +1')
    area=_real(.01*edge**2 if area is None else area,'area',True)
    rho=_real(fluid_density,'fluid density',True);bulk=_real(bulk_modulus,'bulk modulus',True)
    xi,ww=leggauss(quadrature_order);local=(xi+1)/2
    u=((np.arange(n)[:,None]+local)/n).ravel()
    weights=np.tile(ww/(2*n),n);count=len(u)
    basis=np.zeros((count,n+1));gradient=np.zeros_like(basis)
    for cell in range(n):
        rows=slice(cell*quadrature_order,(cell+1)*quadrature_order)
        basis[rows,cell]=1-local;basis[rows,cell+1]=local
        gradient[rows,cell]=-n;gradient[rows,cell+1]=n
    g=volume.edge_kinematics(u,edge,degree,closure_fraction)
    ell=g['arc_density'];xd=g['x_d'];j=area*ell;jd=area*g['arc_derivative']
    tangent=np.column_stack((g['x_u']/ell,np.full(count,-side*edge/2)/ell))
    # q=(eta,Z_0,...,Z_n); Z is RELATIVE volume displacement, Q=Z_dot.
    bx=np.column_stack((xd,tangent[:,0,None]*basis/area))
    by=np.column_stack((np.zeros(count),tangent[:,1,None]*basis/area))
    mass=rho*(bx.T@((weights*j)[:,None]*bx)+by.T@((weights*j)[:,None]*by))
    strain=np.column_stack((jd,gradient))
    stiffness=bulk*strain.T@((weights/j)[:,None]*strain)
    vol=float(weights@j);vd=float(weights@jd)
    content=np.r_[vd,-1.,np.zeros(n-1),1.]
    normal_mass=float(rho*np.sum(weights*j*xd**2*tangent[:,1]**2))
    return {'edge':edge,'degree':degree,'closure_fraction':closure_fraction,'n':n,
            'area':area,'density':rho,'bulk_modulus':bulk,'wave_speed':math.sqrt(bulk/rho),
            'side':side,'M':(mass+mass.T)/2,'K':(stiffness+stiffness.T)/2,
            'u':u,'weights':weights,'basis':basis,'gradient':gradient,'J':j,'J_d':jd,
            'tangent':tangent,'r_d':np.column_stack((xd,np.zeros(count))),
            'Bx':bx,'By':by,'strain_map':strain,'volume':vol,'volume_derivative':vd,
            'content_vector':content,'normal_carrier_mass':normal_mass,
            'fluid_indices':np.arange(2,n+1),'nodes':np.linspace(0,1,n+1)}


def _vector(model,value):
    v=np.asarray(value,dtype=float)
    if v.shape!=(model['n']+2,) or not np.isfinite(v).all():raise ValueError('Invalid component vector')
    return v


def fields(model,q,velocity,content_pressure=0.):
    q=_vector(model,q);velocity=_vector(model,velocity)
    p0=_real(content_pressure,'initial content pressure')
    relative_flux=model['basis']@velocity[1:]
    strain=model['strain_map']@q
    pressure=p0-model['bulk_modulus']*strain/model['J']
    absolute=np.column_stack((model['Bx']@velocity,model['By']@velocity))
    return {'pressure':pressure,'relative_flux':relative_flux,'absolute_velocity':absolute,
            'volume_strain_numerator':strain,
            'pressure_volume_force':float(model['weights']@(pressure*model['J_d']))}


def energy(model,q,velocity,content_pressure=0.):
    q=_vector(model,q);velocity=_vector(model,velocity)
    p=fields(model,q,velocity,content_pressure)['pressure']
    potential=.5*np.sum(model['weights']*model['J']*p*p/model['bulk_modulus'])
    return float(.5*velocity@model['M']@velocity+potential)


def kinetic_terms(model,velocity):
    v=_vector(model,velocity);f=fields(model,np.zeros_like(v),v)
    w=model['weights'];j=model['J'];rho=model['density']
    relative=f['relative_flux']/model['area'];carrier=model['r_d']*v[0]
    carrier_energy=.5*rho*np.sum(w*j*np.sum(carrier*carrier,axis=1))
    relative_energy=.5*rho*np.sum(w*j*relative**2)
    cross=rho*np.sum(w*j*relative*np.sum(carrier*model['tangent'],axis=1))
    return {'absolute':float(.5*rho*np.sum(w*j*np.sum(f['absolute_velocity']**2,axis=1))),
            'carrier':float(carrier_energy),'relative':float(relative_energy),'cross':float(cross),
            'normal_lower_bound':float(.5*model['normal_carrier_mass']*v[0]**2)}


def required_force(model,q,acceleration,content_pressure=0.):
    q=_vector(model,q);acceleration=_vector(model,acceleration)
    p0=_real(content_pressure,'initial content pressure')
    return model['M']@acceleration+model['K']@q-p0*model['content_vector']


def port_acceleration(model,q,mechanical_force=0.,left_pressure=0.,right_pressure=0.,content_pressure=0.):
    q=_vector(model,q);p0=_real(content_pressure,'initial content pressure')
    force=np.zeros_like(q)
    force[0]=_real(mechanical_force,'mechanical force')
    force[1]=_real(left_pressure,'left pressure');force[-1]=-_real(right_pressure,'right pressure')
    return solve(model['M'],force-model['K']@q+p0*model['content_vector'],assume_a='pos')


def static_reduction(model):
    i=model['fluid_indices'];k=model['K'];mass=model['M']
    shape=np.zeros(model['n']+2);shape[0]=1.
    shape[i]=-solve(k[np.ix_(i,i)],k[i,0],assume_a='pos')
    zshape=shape.copy();zshape[0]=0.
    return {'shape':shape,'stiffness':float(shape@k@shape),
            'uniform_volume_lower_bound':model['bulk_modulus']*model['volume_derivative']**2/model['volume'],
            'quasistatic_inertance':float(shape@mass@shape),
            'relative_only_inertance':float(zshape@mass@zshape)}


def frequency_response(model,omega):
    omega=_real(omega,'angular frequency',True);i=model['fluid_indices']
    k=model['K'];mass=model['M'];kii=k[np.ix_(i,i)];mii=mass[np.ix_(i,i)]
    lam,modes=eigh(kii,mii);den=lam-omega**2
    distance=float(np.min(np.abs(den)/(lam+omega**2)))
    if distance<1e-9:raise ValueError('At or too close to a sealed receiver pole; no regularization')
    coupling=k[i,0]-omega**2*mass[i,0]
    shape=np.zeros(model['n']+2);shape[0]=1.
    shape[i]=-modes@((modes.T@coupling)/den)
    dynamic=float((k[0]-omega**2*mass[0])@shape)
    # Error diagnostic only: not a second physical model or a recommended shortcut.
    omitted=float(k[0,0]-np.sum((modes.T@k[i,0])**2/den))
    return {'dynamic_stiffness':dynamic,'shape':shape,'relative_pole_distance':distance,
            'omitting_carrier_dynamic_stiffness':omitted,'sealed_frequencies':np.sqrt(lam)}


def initial_state(model,volume_displacement=None,relative_flux=None,content_pressure=0.):
    def field(value):
        a=np.zeros(model['n']+1) if value is None else np.asarray(value,dtype=float)
        if a.shape!=(model['n']+1,) or not np.isfinite(a).all():raise ValueError('Invalid initial field')
        if a[0]!=0 or a[-1]!=0:raise ValueError('Sealed test requires zero end displacement/relative flux')
        return a.copy()
    return {'q':np.r_[0.,field(volume_displacement)],'v':np.r_[0.,field(relative_flux)],
            'content_pressure':_real(content_pressure,'initial content pressure')}


def advance_sealed(model,state,time):
    """All acoustic modes, clamped mechanical port, sealed END ports; no reset."""
    time=_real(time,'time');q=_vector(model,state['q']);v=_vector(model,state['v'])
    if time<0:raise ValueError('Elapsed time must be nonnegative')
    if np.any(q[[0,1,-1]]!=0) or np.any(v[[0,1,-1]]!=0):raise ValueError('Not a clamped/sealed state')
    i=model['fluid_indices'];mii=model['M'][np.ix_(i,i)]
    lam,modes=eigh(model['K'][np.ix_(i,i)],mii);omega=np.sqrt(lam)
    z=modes.T@mii@q[i];zd=modes.T@mii@v[i]
    c=np.cos(omega*time);s=np.sin(omega*time)
    outq=q.copy();outv=v.copy()
    outq[i]=modes@(c*z+s*zd/omega);outv[i]=modes@(-omega*s*z+c*zd)
    return {'q':outq,'v':outv,'content_pressure':_real(state['content_pressure'],'initial content pressure')}


def sealed_reaction(model,state):
    q=_vector(model,state['q']);v=_vector(model,state['v']);i=model['fluid_indices']
    if np.any(q[[0,1,-1]]!=0) or np.any(v[[0,1,-1]]!=0):raise ValueError('Not a clamped/sealed state')
    a=np.zeros_like(q);a[i]=-solve(model['M'][np.ix_(i,i)],model['K'][np.ix_(i,i)]@q[i],assume_a='pos')
    p0=_real(state['content_pressure'],'initial content pressure')
    pressure=fields(model,q,v,p0)['pressure_volume_force']
    carrier=-float(model['M'][0]@a)
    return {'force_on_body':-float(required_force(model,q,a,p0)[0]),
            'pressure_volume_force':pressure,'carrier_inertial_force':carrier}


def reference_demo():
    print('LINEAR MOVING RECEIVER COMPONENT ONLY; no distributed gap attachment or physical SDF validation')
    for degree in (2,3):
        for n in (8,16,32,64):
            m=build_receiver(degree=degree,n=n);s=static_reduction(m)
            z=1e-6*np.sin(math.pi*m['nodes']);z[[0,-1]]=0.
            state=initial_state(m,volume_displacement=z);reaction=sealed_reaction(m,state)
            print('degree=%d n=%d normal_mass=%.12g static_K=%.12g uniform_bound=%.12g quasistatic_M=%.12g' %
                  (degree,n,m['normal_carrier_mass'],s['stiffness'],s['uniform_volume_lower_bound'],s['quasistatic_inertance']))
            print('standing Z=1e-6*sin(pi*u): Qbody=%.12g pressure_volume=%.12g carrier_force=%.12g' %
                  (reaction['force_on_body'],reaction['pressure_volume_force'],reaction['carrier_inertial_force']))
        for omega in (.5,1.,2.):
            f=frequency_response(m,omega)
            print('omega=%.3g dynamic_K=%.12g omitting_carrier_INVALID=%.12g' %
                  (omega,f['dynamic_stiffness'],f['omitting_carrier_dynamic_stiffness']))
    m=build_receiver(n=16);z=1e-6*np.sin(math.pi*m['nodes']);z[[0,-1]]=0.
    state=initial_state(m,volume_displacement=z,content_pressure=2e-4)
    e=energy(m,state['q'],state['v'],state['content_pressure'])
    errors=[]
    for t in (.1,.5,1.,2.):
        final=advance_sealed(m,state,t)
        errors.append(abs(energy(m,final['q'],final['v'],final['content_pressure'])/e-1))
    print('Clamped/sealed component max relative energy change:',max(errors))
    print('Uniform content and all wave modes retained; no body-face spring, pressure averaging or phase reset.')


if __name__=='__main__':reference_demo()
