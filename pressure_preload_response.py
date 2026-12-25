"""Conservative pressure preload of two elastic faces and two closed wave lines.

q=(P/P_star)-bias is a LOAD parameter, not the previous log-length coordinate.
Both faces retain intrinsic reversible elasticity. Channel geometry is fixed:
this isolates preload/nonlinear elasticity, not aperture opening or valve startup.
No actual SDF geometry, EM spectrum, mass equivalence or drag is derived.
"""
import math
import numpy as np
from scipy.optimize import root, brentq
from conservative_network_bridge import scalar
from elastic_junction_response import reference_branch, junction_response


LAWS={'harmonic':(np.zeros(2),np.zeros(2)),
      'hardening':(np.array([3.,4.]),np.array([10.,15.])),
      'softening':(np.array([-3.,-4.]),np.array([10.,15.]))}


def pressure_state(q=0.,law='hardening',bias=1.,pressure_scale=1.):
    q=scalar(q,'normalized pressure perturbation')
    bias=scalar(bias,'pressure bias')
    scale=scalar(pressure_scale,'pressure normalization',positive=True)
    if abs(q)>.2 or abs(bias)>1.2 or scale>10 or law not in LAWS:
        raise ValueError('Reference requires |q|<=.2, |bias|<=1.2, P_star<=10 and a declared elastic law')
    base=reference_branch()
    j,c,h,z=base['inertia'],base['stiffness'],base['levers'],base['impedances']
    tau=np.array([1.,math.sqrt(2)])
    a4,a6=LAWS[law]
    # Pressure/volume-flux power variables: h=dV/dtheta, Z=pressure/flux.
    r=z*h*h
    kline=np.diag(2*r/tau)
    p=scale*(bias+q)  # Default P_star=1 is a reference normalization, not a prediction.
    def force(theta):
        return (c+kline)@theta+a4*theta**3+a6*theta**5-p*h
    def tangent(theta):
        return c+kline+np.diag(3*a4*theta**2+5*a6*theta**4)
    solution=root(force,np.linalg.solve(c+kline,p*h),jac=tangent,tol=1e-12)
    theta=solution.x
    if not np.isfinite(theta).all() or np.linalg.norm(force(theta))>1e-11:
        raise RuntimeError('Pressure equilibrium did not converge')
    if np.max(np.abs(theta))>.25:
        raise ValueError('Equilibrium outside the declared small-angle working branch')
    cface=c+np.diag(3*a4*theta**2+5*a6*theta**4)
    theta_q=scale*np.linalg.solve(cface+kline,h)
    cq=np.diag((6*a4*theta+20*a6*theta**3)*theta_q)
    eface=.5*theta@c@theta+np.sum(a4*theta**4/4+a6*theta**6/6)
    eline=.5*theta@kline@theta
    return {'q':q,'law':law,'pressure':p,'pressure_scale':scale,'theta':theta,'theta_q':theta_q,
            'base_stiffness':c,'inertia':j,'volume_levers':h,'impedances':z,
            'delays':tau,'radiation_coefficients':r,'static_line_stiffness':kline,
            'face_tangent':cface,'face_tangent_q':cq,
            'equilibrium_hessian':cface+kline,'equilibrium_residual':float(np.linalg.norm(force(theta))),
            'stored_face_energy':float(eface),'stored_line_energy':float(eline),
            'load_potential':float(eface+eline-p*h@theta)}


def scattering(omega,state):
    return junction_response(omega,state['inertia'],state['face_tangent'],
                             state['volume_levers'],state['impedances'],
                             stiffness_q=state['face_tangent_q'])


def closed_dynamic_matrix(omega,state):
    """Exact line elimination away from sin(omega*tau/2)=0.

    D=C_face-omega² J+diag(omega*R*cot(omega*tau/2)).
    On each interval between line poles, D_omega is negative definite;
    each of its two ordered eigenvalues has at most one zero there.
    The zero-frequency LIMIT, not a spurious U(0)=I mode, recovers the
    complete static equilibrium Hessian C_face+diag(2R/tau).
    """
    w=scalar(omega,'positive mode frequency',positive=True)
    tau=state['delays'];r=state['radiation_coefficients'];x=w*tau/2
    sine=np.sin(x)
    if np.min(np.abs(sine))<1e-10:
        raise ValueError('At a line pole: use a full state-space/subspace treatment')
    cot=np.cos(x)/sine
    d=state['face_tangent']-w*w*state['inertia']+np.diag(w*r*cot)
    dw=-2*w*state['inertia']+np.diag(r*(cot-x/sine**2))
    return d,dw,state['face_tangent_q']


def closed_modes(state,omega_max=20.):
    """Finite-band isolated reference modes using monotone pole intervals.

    No blind sign scan or FFT-cap bypass. Frequencies at a line pole and
    degenerate/endpoint modes are outside this implementation's guarantee.
    Each returned root is checked against the FULL unitary return map.
    """
    limit=scalar(omega_max,'frequency limit',positive=True)
    if not .01<=limit<=30:
        raise ValueError('Reference frequency limit must lie in [.01,30]')
    poles=[0.,limit]
    for tau in state['delays']:
        poles.extend(2*math.pi*n/tau for n in range(1,int(limit*tau/(2*math.pi))+1)
                     if 2*math.pi*n/tau<limit-1e-9)
    boundaries=[]
    for p in sorted(poles):
        if not boundaries or p-boundaries[-1]>1e-9:boundaries.append(p)
    frequencies=[]
    for left,right in zip(boundaries[:-1],boundaries[1:]):
        eps=min(1e-6,(right-left)*1e-5)
        lo,hi=left+eps,right-eps
        for index in range(2):
            def eigenvalue(w):
                return np.linalg.eigvalsh(closed_dynamic_matrix(w,state)[0])[index]
            if eigenvalue(lo)>0 and eigenvalue(hi)<0:
                w=brentq(eigenvalue,lo,hi,xtol=5e-14,rtol=1e-14)
                if all(abs(w-u)>1e-7 for u in frequencies):frequencies.append(w)
    result=[]
    for w in sorted(frequencies):
        d,dw,dq=closed_dynamic_matrix(w,state)
        values,vectors=np.linalg.eigh(d)
        order=np.argsort(np.abs(values));v=vectors[:,order[0]]
        if abs(values[order[0]])>1e-8 or abs(values[order[1]])<1e-7:
            raise ValueError('Unresolved or degenerate closed mode')
        slope=-float(v@dq@v)/float(v@dw@v)
        s=scattering(w,state)['S']
        u=s@np.diag(np.exp(1j*w*state['delays']))
        distances=np.sort(np.abs(np.linalg.eigvals(u)-1))
        if distances[0]>2e-9 or distances[1]<1e-7:
            raise ValueError('Return-map mode verification failed or is degenerate')
        result.append({'omega':float(w),'frequency_slope':slope,'gamma':float(-slope/w),
                       'return_error':float(distances[0])})
    return result


def reference_demo():
    print('PRESSURE PRELOAD + CONSERVATIVE CLOSED LINES; NOT SDF startup/EM/gravity validation')
    for law in LAWS:
        state=pressure_state(law=law)
        modes=closed_modes(state)
        print('\nLaw:',law,'theta:',state['theta'],'theta_q:',state['theta_q'])
        print('Static energies: face %.12g line %.12g load_potential %.12g' %
              (state['stored_face_energy'],state['stored_line_energy'],state['load_potential']))
        print('Closed modes in tested band:',len(modes))
        for row in modes[:6]:
            print('omega=%.12g gamma=%.12g' % (row['omega'],row['gamma']))
    state=pressure_state(bias=0.)
    print('\nZero-preload hardening: |C_q|=',np.linalg.norm(state['face_tangent_q']))
    print('No universal mass coupling, physical P_star, q-field dynamics or gap-opening law inferred.')


if __name__=='__main__':reference_demo()
