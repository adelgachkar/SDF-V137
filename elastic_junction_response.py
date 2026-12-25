"""Passive two-flexible-face reference junction, derived from mechanical power.

Frozen connected operating branch only: NOT a startup/gating/impact solution,
SDF geometry, EM solver, mass derivation or moving-probe drag calculation.
The radiation load transfers energy to the two retained channels, not heat.
"""
import math
import numpy as np
from scipy.integrate import solve_ivp
from conservative_network_bridge import scalar, vector
from matter_energy_source import symmetric_matrix


def _parameters(inertia,stiffness,levers,impedances):
    j=symmetric_matrix(inertia,'face inertia',n=2,positive=True)
    c=symmetric_matrix(stiffness,'face stiffness',n=2,positive=True)
    ell=vector(levers,2,'face levers')
    z=vector(impedances,2,'channel impedances')
    if np.any(ell==0) or np.any(z<=0):
        raise ValueError('Both levers must be nonzero and both impedances positive')
    b=np.diag(np.sqrt(z)*ell)
    return j,c,ell,z,b


def junction_response(omega,inertia,stiffness,levers,impedances,
                      inertia_q=None,stiffness_q=None,lever_q=None,impedance_q=None):
    """Real phasors use exp(-i omega t); incoming/outgoing power waves a,b_out.

    Force=sqrt(Z)(a+b_out), velocity=(a-b_out)/sqrt(Z)=L theta_dot.
    A=C-omega² J-i omega B.T B, B=sqrt(Z)L; theta=2 A^-1 B.T a.
    S=I+2i omega B A^-1 B.T. Both S derivatives are analytic.
    For real harmonic input, mean incident power=||a||²/2.
    """
    w=scalar(omega,'frequency',nonnegative=True)
    j,c,ell,z,b=_parameters(inertia,stiffness,levers,impedances)
    jq=np.zeros((2,2)) if inertia_q is None else symmetric_matrix(inertia_q,'inertia derivative',n=2)
    cq=np.zeros((2,2)) if stiffness_q is None else symmetric_matrix(stiffness_q,'stiffness derivative',n=2)
    eq=np.zeros(2) if lever_q is None else vector(lever_q,2,'lever derivative')
    zq=np.zeros(2) if impedance_q is None else vector(impedance_q,2,'impedance derivative')
    bq=np.diag(np.sqrt(z)*(eq+.5*ell*zq/z))
    r=b.T@b
    rq=bq.T@b+b.T@bq
    a=c-w*w*j-1j*w*r
    aw=-2*w*j-1j*r
    aq=cq-w*w*jq-1j*w*rq
    x=np.linalg.solve(a,b.T)
    s=np.eye(2)+2j*w*b@x
    sw=2j*b@x-2j*w*b@np.linalg.solve(a,aw@x)
    sq=2j*w*(bq@x+b@np.linalg.solve(a,bq.T)-b@np.linalg.solve(a,aq@x))
    delay=-1j*s.conj().T@sw
    # Hermitian matrix of mean stored face energy, per incident phasor.
    energy=x.conj().T@(c+w*w*j)@x
    return {'S':s,'S_omega':sw,'S_q':sq,'theta_transfer':2*x,
            'delay_matrix':delay,'energy_matrix':energy,
            'radiation_load':r,'covariance_defect':float(np.linalg.norm(sq-w*sw))}


def reference_branch(q=0.,young_exponent=-3.,impedance_exponent=-1.):
    """Homothetic reference: length/levers~exp(q), fixed face masses.

    Inertia~length²; angular elastic stiffness~Young*length³.
    Young~length^young_exponent and channel Z~length^impedance_exponent.
    Defaults require constant elastic wave speed and fixed segment mass,
    not laws derived for SDF. Propagation delays use fixed channel wave speed.
    q is a background/geometry parameter, NOT the recorded optical phase.
    """
    q=scalar(q,'log geometric scale')
    y=scalar(young_exponent,'Young exponent')
    z=scalar(impedance_exponent,'impedance exponent')
    if abs(q)>.25 or max(abs(y),abs(z))>10:
        raise ValueError('Reference branch restricted to |q|<=.25 and exponent magnitudes<=10')
    j=math.exp(2*q)*np.array([[1.,.05],[.05,1.5]])
    c=math.exp((y+3)*q)*np.array([[3.,.2],[.2,5.]])
    ell=math.exp(q)*np.array([.4,.25])
    impedances=math.exp(z*q)*np.array([4.,9.])
    return {'inertia':j,'stiffness':c,'levers':ell,'impedances':impedances,
            'inertia_q':2*j,'stiffness_q':(y+3)*c,
            'lever_q':ell,'impedance_q':z*impedances}


def open_junction_poles(inertia,stiffness,levers,impedances):
    j,c,_,_,b=_parameters(inertia,stiffness,levers,impedances)
    generator=np.block([[np.zeros((2,2)),np.eye(2)],
                        [-np.linalg.solve(j,c),-np.linalg.solve(j,b.T@b)]])
    return np.linalg.eigvals(generator)


def pulse_balance(duration=70.,points=1401):
    """Independent time-domain input/return check at fixed reference q=0.

    The adaptive integrator, not a proposed physical clock, sets numerical
    steps. Outputs integrate channel power; energy in faces is evaluated
    independently from their actual positions/velocities.
    """
    duration=scalar(duration,'duration',positive=True)
    if duration>500 or isinstance(points,bool) or not isinstance(points,int) or not 2<=points<=20001:
        raise ValueError('Pulse reference limit exceeded')
    p=reference_branch()
    j,c,_,_,b=_parameters(p['inertia'],p['stiffness'],p['levers'],p['impedances'])
    def incoming(t):
        u=t-3.;g=.1*math.exp(-u*u/.5)
        return g*np.array([math.cos(1.7*u),.6*math.sin(2.1*u+.4)])
    def rhs(t,state):
        theta,velocity=state[:2],state[2:4]
        a=incoming(t)
        outgoing=a-b@velocity
        acceleration=np.linalg.solve(j,2*b.T@a-b.T@b@velocity-c@theta)
        return np.r_[velocity,acceleration,a@a,outgoing@outgoing]
    solution=solve_ivp(rhs,(0.,duration),np.zeros(6),method='DOP853',rtol=1e-10,atol=1e-12,
                       t_eval=np.linspace(0,duration,points))
    if not solution.success:
        raise RuntimeError(solution.message)
    theta,velocity=solution.y[:2].T,solution.y[2:4].T
    stored=.5*np.einsum('ni,ij,nj->n',theta,c,theta)+.5*np.einsum('ni,ij,nj->n',velocity,j,velocity)
    ein,eout=solution.y[4],solution.y[5]
    return {'incoming_energy':float(ein[-1]),'outgoing_energy':float(eout[-1]),
            'remaining_face_energy':float(stored[-1]),
            'max_balance_error':float(np.max(np.abs(stored-(ein-eout)))),
            'max_face_angles':np.max(np.abs(theta),axis=0),
            'minimum_stored_energy':float(min(stored))}


def reference_demo():
    print('TWO-ELASTIC-FACE CONNECTED REFERENCE; NOT SDF valve startup, EM or gravity validation')
    p=reference_branch();w=1.7
    r=junction_response(w,**p)
    print('S unitarity defect:',np.linalg.norm(r['S'].conj().T@r['S']-np.eye(2)))
    print('Wigner-Smith delay eigenvalues:',np.linalg.eigvalsh(r['delay_matrix']))
    print('Energy-delay identity defect:',np.linalg.norm(r['delay_matrix']-2*r['energy_matrix']))
    for label,y,z in [('geometric constant-speed reference',-3.,-1.),
                      ('isolated frequencies scale but channel impedance fixed',-3.,0.),
                      ('Young modulus held fixed',0.,-1.)]:
        defects=[junction_response(w,**reference_branch(young_exponent=y,impedance_exponent=z))['covariance_defect']
                 for w in (.2,.8,1.2,1.7,2.3,3.5)]
        print(label+': max |S_q-omega*S_omega|=%.12g' % max(defects))
    q=.08
    a=junction_response(1.7,**reference_branch(q))['S']
    b=junction_response(math.exp(q)*1.7,**reference_branch())['S']
    print('Finite q=.08 scattering rescaling defect:',np.linalg.norm(a-b))
    print('Open-junction pole real parts:',np.sort(open_junction_poles(p['inertia'],p['stiffness'],p['levers'],p['impedances']).real))
    print('Pulse balance:',pulse_balance())
    print('Rest/binding energy, physical background law and q stiffness are not derived.')


if __name__=='__main__':
    reference_demo()
