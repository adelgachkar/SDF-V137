"""Geometry-derived moving-gap inertia with explicit chamber/neck continuity.

Two linear elastic strip surrogates, two finite lossless wave lines, and two
compact incompressible necks. NOT tetrahedral SDF geometry, valve startup,
EM modes, a gravitational field, mass equivalence, or a drag calculation.
No dependency on the not-yet-Windows-confirmed pressure-preload extension.
"""
import math
import numpy as np
from scipy.optimize import brentq
from conservative_network_bridge import scalar
from elastic_junction_response import junction_response


def reference_geometry(sense='closing',neck_length_scale=1.):
    scale=scalar(neck_length_scale,'neck length scale',nonnegative=True)
    if sense not in ('closing','opening') or scale>1:
        raise ValueError('Use closing/opening and neck length scale in [0,1]')
    ell=np.array([.3,.2]);length=np.array([1.2,1.]);area=np.array([4.,3.75])
    width=area/length;thickness=.02;young=5e6;solid_density=1000.
    mass=solid_density*thickness*area
    jface=np.diag(mass*ell**2/5)
    section_moment=width*thickness**3/12
    # Effective strip bending; a plane-sheet interpretation assumes Poisson ratio zero.
    cstrip=4*young*section_moment*ell**2/length**3
    # Conservative shared-frame elasticity, not an external return spring.
    c=np.diag(cstrip)+.15*np.array([[1.,-1.],[-1.,1.]])
    hb=area*ell/3  # integral of strip shape (x/L)^2
    k=(-1. if sense=='closing' else 1.)*ell
    w=np.array([.5,.4]);n=scale*np.array([.04,.05]);rho=1.
    h=hb-w*k*n  # Q_out = Q_in - dV_neck/dt; DO NOT substitute hb.
    delta=w*k*n
    numerator=rho*n/w*(hb*hb-hb*delta+delta*delta/3)
    transverse=rho*w*n*k*k/3
    return {'sense':sense,'face_lengths':length,'face_areas':area,'face_widths':width,
            'face_motion_levers':ell,'face_masses':mass,'young_modulus':young,
            'section_moments':section_moment,'strip_stiffness':cstrip,
            'face_inertia':jface,'stiffness':c,'bulk_volume_levers':hb,
            'gap_motion_levers':k,'initial_gaps':np.array([.2,.18]),
            'neck_widths':w,'neck_lengths':n,'fluid_density':rho,'fluid_speed':100.,
            'volume_levers':h,'inertance_numerator':numerator,
            'transverse_coefficient':transverse,'impedances':np.array([4.,9.]),
            'delays':np.array([1.,math.sqrt(2)])}


def inertia_at(theta,geometry):
    theta=np.asarray(theta,dtype=float)
    if theta.shape!=(2,) or not np.isfinite(theta).all() or np.max(np.abs(theta))>.25:
        raise ValueError('Two finite face amplitudes with |theta_i|<=.25 required')
    g=geometry['initial_gaps']+geometry['gap_motion_levers']*theta
    if np.any(g<=.05*geometry['initial_gaps']):
        raise ValueError('Outside the positive-gap working branch; no contact bypass')
    n=geometry['inertance_numerator'];t=geometry['transverse_coefficient']
    neck=n/g+t*g
    derivative=geometry['gap_motion_levers']*(-n/g**2+t)
    return geometry['face_inertia']+np.diag(neck),derivative,g


def gap_state(q=0.,sense='closing',bias=1.,pressure_scale=1.,neck_length_scale=1.):
    q=scalar(q,'normalized load perturbation');bias=scalar(bias,'pressure bias')
    scale=scalar(pressure_scale,'pressure normalization',positive=True)
    if abs(q)>.2 or abs(bias)>1.2 or scale>2:
        raise ValueError('Reference requires |q|<=.2, |bias|<=1.2 and 0<P_star<=2')
    g=reference_geometry(sense,neck_length_scale)
    h=g['volume_levers'];r=g['impedances']*h*h
    kline=np.diag(2*r/g['delays']);c=g['stiffness'];p=scale*(bias+q)
    theta=np.linalg.solve(c+kline,p*h)
    theta_q=scale*np.linalg.solve(c+kline,h)
    j,jtheta,gaps=inertia_at(theta,g)
    jq=np.diag(jtheta*theta_q)
    return {'geometry':g,'theta':theta,'theta_q':theta_q,'gaps':gaps,
            'pressure':p,'pressure_scale':scale,'inertia':j,'inertia_q':jq,
            'inertia_theta_diagonal':jtheta,'stiffness':c,'volume_levers':h,
            'radiation_coefficients':r,'static_line_stiffness':kline,
            'equilibrium_hessian':c+kline,'impedances':g['impedances'],'delays':g['delays']}


def scattering(omega,state):
    return junction_response(omega,state['inertia'],state['stiffness'],
                             state['volume_levers'],state['impedances'],
                             inertia_q=state['inertia_q'])


def closed_dynamic_matrix(omega,state):
    w=scalar(omega,'positive mode frequency',positive=True)
    x=w*state['delays']/2;sine=np.sin(x)
    if np.min(np.abs(sine))<1e-10:
        raise ValueError('Line-pole frequency is outside this reduced root solver')
    cot=np.cos(x)/sine;r=state['radiation_coefficients']
    d=state['stiffness']-w*w*state['inertia']+np.diag(w*r*cot)
    dw=-2*w*state['inertia']+np.diag(r*(cot-x/sine**2))
    dq=-w*w*state['inertia_q']
    return d,dw,dq


def closed_modes(state,omega_max=20.):
    """Monotone pole intervals; isolated non-pole, non-endpoint reference roots.

    Exact for this reduced finite-line model, not a resolved neck wave solve.
    Both reactive-inertia and finite-line energies remain in the eigenproblem.
    """
    limit=scalar(omega_max,'mode frequency cap',positive=True)
    if not .01<=limit<=30:
        raise ValueError('Frequency cap restricted to [.01,30]')
    g=state['geometry']
    if limit*np.max(g['neck_lengths'])/g['fluid_speed']>.02:
        raise ValueError('Compact-neck phase criterion exceeded')
    boundaries=[0.,limit]
    for tau in state['delays']:
        boundaries.extend(2*math.pi*n/tau for n in range(1,int(limit*tau/(2*math.pi))+1)
                          if 2*math.pi*n/tau<limit-1e-9)
    poles=[]
    for value in sorted(boundaries):
        if not poles or value-poles[-1]>1e-9:poles.append(value)
    roots=[]
    for left,right in zip(poles[:-1],poles[1:]):
        eps=min(1e-6,(right-left)*1e-5)
        lo,hi=left+eps,right-eps
        for index in range(2):
            def eigenvalue(w):return np.linalg.eigvalsh(closed_dynamic_matrix(w,state)[0])[index]
            if eigenvalue(lo)>0 and eigenvalue(hi)<0:
                w=brentq(eigenvalue,lo,hi,xtol=5e-14,rtol=1e-14)
                if all(abs(w-u)>1e-7 for u in roots):roots.append(w)
    result=[]
    for w in sorted(roots):
        d,dw,dq=closed_dynamic_matrix(w,state);values,vectors=np.linalg.eigh(d)
        order=np.argsort(np.abs(values));v=vectors[:,order[0]]
        if abs(values[order[0]])>1e-8 or abs(values[order[1]])<1e-7:
            raise ValueError('Unresolved or degenerate mode')
        slope=-float(v@dq@v)/float(v@dw@v)
        u=scattering(w,state)['S']@np.diag(np.exp(1j*w*state['delays']))
        errors=np.sort(np.abs(np.linalg.eigvals(u)-1))
        if errors[0]>2e-9 or errors[1]<1e-7:raise ValueError('Full return-map mode check failed')
        result.append({'omega':float(w),'frequency_slope':slope,'gamma':-slope/w,
                       'return_error':float(errors[0])})
    return result


def kinetic_power_check(theta,velocity,force,geometry):
    """d(T+U)/dt=force.velocity, including the variable-metric term."""
    theta=np.asarray(theta,dtype=float);v=np.asarray(velocity,dtype=float)
    f=np.asarray(force,dtype=float)
    if v.shape!=(2,) or f.shape!=(2,) or not np.isfinite(v).all() or not np.isfinite(f).all():
        raise ValueError('Two finite velocity and force components required')
    j,jtheta,_=inertia_at(theta,geometry);c=geometry['stiffness']
    metric_force=.5*jtheta*v*v
    acceleration=np.linalg.solve(j,f-c@theta-metric_force)
    power=v@(j@acceleration+c@theta)+.5*np.sum(jtheta*v**3)
    return {'power_error':float(power-v@f),'metric_force':metric_force,
            'acceleration':acceleration,'omitted_metric_power':float(.5*np.sum(jtheta*v**3))}


def reference_demo():
    print('MOVING-GAP REDUCED MODEL; NOT SDF geometry, EM, gravity or startup validation')
    for sense in ('closing','opening'):
        state=gap_state(sense=sense);g=state['geometry'];modes=closed_modes(state)
        print('\nPattern:',sense,'theta:',state['theta'],'gaps:',state['gaps'])
        print('Bulk volume levers:',g['bulk_volume_levers'],'complete port levers:',state['volume_levers'])
        print('Neck inertia:',np.diag(state['inertia']-g['face_inertia']),'J_q:',np.diag(state['inertia_q']))
        print('Closed modes:',len(modes),'compact phase cap:',20*max(g['neck_lengths'])/g['fluid_speed'])
        for row in modes[:6]:print('omega=%.12g gamma=%.12g' % (row['omega'],row['gamma']))
    modes=closed_modes(gap_state(bias=0.))
    print('\nZero preload, harmonic faces, moving closing gap: first gamma=',modes[0]['gamma'])
    print('Zero-neck-length control: max |gamma|=',max(abs(r['gamma']) for r in closed_modes(gap_state(neck_length_scale=0.))))
    print('Full q-field action, rest/binding energies, neck end corrections and physical tetrahedral geometry remain open.')


if __name__=='__main__':reference_demo()
