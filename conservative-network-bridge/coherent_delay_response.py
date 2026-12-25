"""Conditional coherent return-network response to changes in causal delays.

Complex amplitudes and both channel phases are retained. No Markov walk,
phase reset, ADDA geometry or assignment of actual tetrahedral EM modes.
A fixed lossless unitary junction is a reference approximation, not a valve law.
q labels a background perturbation; it is NOT the recorded phase or time itself.
"""
import math
import numpy as np
from scipy.optimize import brentq
from conservative_network_bridge import scalar, vector


def unitary_junction(value):
    s=np.asarray(value,dtype=complex)
    if s.ndim!=2 or s.shape[0]!=s.shape[1] or not 1<=len(s)<=32 or not np.isfinite(s).all():
        raise ValueError('Expected a finite square junction matrix, size 1..32')
    if not np.allclose(s.conj().T@s,np.eye(len(s)),atol=2e-12,rtol=0.):
        raise ValueError('The reference junction must be unitary')
    return s


def coupler(alpha=.37, phase=.23):
    alpha=scalar(alpha,'mixing angle')
    phase=scalar(phase,'junction phase')
    if not 0<alpha<math.pi/2:
        raise ValueError('The two-loop reference requires 0 < alpha < pi/2')
    return np.exp(1j*phase)*np.array([[math.cos(alpha),1j*math.sin(alpha)],
                                  [1j*math.sin(alpha),math.cos(alpha)]])


def return_map(omega,junction,delays):
    omega=scalar(omega,'frequency',nonnegative=True)
    s=unitary_junction(junction)
    tau=vector(delays,len(s),'delays')
    if np.any(tau<=0):
        raise ValueError('All propagation delays must be positive')
    return s@np.diag(np.exp(1j*omega*tau))


def _tangent(s,derivative,name):
    a=np.zeros_like(s) if derivative is None else np.asarray(derivative,dtype=complex)
    if a.shape!=s.shape or not np.isfinite(a).all():
        raise ValueError('Invalid '+name)
    check=s.conj().T@a+a.conj().T@s
    tolerance=2e-11*max(1.,float(np.linalg.norm(a)))
    if np.linalg.norm(check)>tolerance:
        raise ValueError(name+' is not tangent to a unitary junction')
    return a


def mode_response(omega,junction,delays,delay_slopes,junction_q=None,junction_omega=None):
    """Differentiate a simple resonance U v = v, U=S diag(exp(i*omega*tau)).

    Q_w=-i U^dagger d_w U and Q_q=-i U^dagger d_q U.
    d omega/dq = -<Q_q>/<Q_w>. gamma=-omega'/omega.
    q and frequency derivatives of S are optional and must preserve unitarity
    to first order. A vanishing phase-crossing slope is rejected, not pinned.
    """
    omega=scalar(omega,'frequency',positive=True)
    s=unitary_junction(junction)
    tau=vector(delays,len(s),'delays')
    prime=vector(delay_slopes,len(s),'delay derivatives')
    if np.any(tau<=0):
        raise ValueError('Delays must be positive')
    sq=_tangent(s,junction_q,'junction q derivative')
    sw=_tangent(s,junction_omega,'junction frequency derivative')
    d=np.diag(np.exp(1j*omega*tau))
    u=s@d
    values,vectors=np.linalg.eig(u)
    distances=np.abs(values-1.)
    order=np.argsort(distances)
    if distances[order[0]]>2e-9:
        raise ValueError('Input frequency is not a return-map resonance')
    if len(s)>1 and distances[order[1]]<1e-7:
        raise ValueError('Resolve the degenerate resonance subspace first')
    v=vectors[:,order[0]]
    v=v/np.linalg.norm(v)
    uw=sw@d+1j*s@np.diag(tau*np.exp(1j*omega*tau))
    uq=sq@d+1j*omega*s@np.diag(prime*np.exp(1j*omega*tau))
    qw=-1j*u.conj().T@uw
    qq=-1j*u.conj().T@uq
    time=complex(v.conj()@qw@v)
    response=complex(v.conj()@qq@v)
    if abs(time.imag)>2e-10*max(1,abs(time.real)) or abs(response.imag)>2e-10*max(1,abs(response.real)):
        raise ValueError('Phase derivative lost Hermiticity')
    if abs(time.real)<1e-12:
        raise ValueError('Stationary phase crossing needs a separate analysis')
    gamma=response.real/(omega*time.real)
    return {'gamma':float(gamma),'frequency_slope':float(-omega*gamma),
            'phase_frequency_slope':float(time.real),
            'probabilities':np.abs(v)**2,
            'resonance_error':float(distances[order[0]])}


def two_loop_characteristic(omega,delays,alpha=.37,phase=.23):
    """Real characteristic: det(I-U)=2 exp(i z) F, z=phase+omega*sum(tau)/2."""
    tau=vector(delays,2,'loop delays')
    if np.any(tau<=0):
        raise ValueError('Delays must be positive')
    coupler(alpha,phase)  # validate the restricted reference family
    return float(math.cos(phase+omega*sum(tau)/2)-math.cos(alpha)*math.cos(omega*(tau[0]-tau[1])/2))


def two_loop_resonances(delays,alpha=.37,phase=.23,omega_max=25.,scan_step=.01):
    """Finite-band reference roots, NOT a general electromagnetic eigensolver.

    Restrict 0<alpha<pi/2. Distinct eigenphases stay separated on the circle by
    at least 2*alpha, and each phase speed lies between min(tau) and max(tau).
    The conservative step guard therefore resolves the resonance crossings
    for this particular nondispersive two-loop family. No cap is bypassed.
    """
    tau=vector(delays,2,'loop delays')
    if np.any(tau<=0):
        raise ValueError('Delays must be positive')
    coupler(alpha,phase)
    limit=scalar(omega_max,'frequency limit',positive=True)
    step=scalar(scan_step,'frequency scan step',positive=True)
    if step>alpha/(4*max(tau)):
        raise ValueError('Scan step too large for the declared two-loop reference')
    count=int(math.ceil(limit/step))
    if count>200000:
        raise ValueError('Reference scan exceeds 200000 intervals')
    grid=np.linspace(0.,limit,count+1)
    values=np.cos(phase+grid*sum(tau)/2)-math.cos(alpha)*np.cos(grid*(tau[0]-tau[1])/2)
    roots=[]
    def add(root):
        if root>1e-10 and (not roots or abs(root-roots[-1])>1e-8):
            roots.append(float(root))
    for i in range(count):
        if abs(values[i])<1e-14:
            add(grid[i])
        if values[i]*values[i+1]<0:
            add(brentq(lambda w:two_loop_characteristic(w,tau,alpha,phase),
                       grid[i],grid[i+1],xtol=5e-14,rtol=1e-14))
    if abs(values[-1])<1e-14:
        add(grid[-1])
    return np.asarray(roots)


def positive_energy_eta_bound(beta,delta):
    """Structural bound for fixed junction and positive wave energies ONLY.

    If |tau'_e/tau_e-beta|<=delta<beta, all mode gamma lie in that interval,
    and eta of any two positive wave-energy mixtures is at most 2*delta/beta.
    Inert/binding energy or variable junction phases need separate accounting.
    """
    beta=scalar(beta,'common fractional response',positive=True)
    delta=scalar(delta,'response spread',nonnegative=True)
    if delta>=beta:
        raise ValueError('This bound requires delta < beta')
    return 2*delta/beta


def reference_demo():
    tau=np.array([1.,math.sqrt(2)])
    s=coupler()
    roots=two_loop_resonances(tau)
    selected=roots[:6]
    print('COHERENT DELAY REFERENCE: complex amplitudes retained; NOT SDF geometry/EP validation')
    print('Found %d positive reference resonances in (0,25]; reporting first six.' % len(roots))
    for w in selected:
        common=mode_response(w,s,tau,tau)
        partial=mode_response(w,s,tau,[tau[0],0.])
        print('w=%.12g gamma_common=%.12g gamma_one_link=%.12g' % (w,common['gamma'],partial['gamma']))
    q=.07
    shifted=two_loop_resonances(math.exp(q)*tau)
    scaling_error=np.max(np.abs(shifted[:6]*math.exp(q)/selected-1))
    print('Common delay scaling q=.07: max frequency-rescaling error=%.6e' % scaling_error)
    extra=.6
    buffered=two_loop_resonances(tau+extra)[:6]
    fixed_values,scaled_values=[],[]
    for w in buffered:
        junction=np.exp(1j*w*extra)*s
        fixed=mode_response(w,junction,tau,tau,junction_omega=1j*extra*junction)
        scaled=mode_response(w,junction,tau,tau,junction_q=1j*w*extra*junction,
                             junction_omega=1j*extra*junction)
        fixed_values.append(fixed['gamma']);scaled_values.append(scaled['gamma'])
    print('Fixed internal junction delay .6: gamma range %.12g .. %.12g' % (min(fixed_values),max(fixed_values)))
    print('Co-scaled internal junction delay: max |gamma-1|=%.6e' % max(abs(x-1) for x in scaled_values))
    print('If delay-slope spread delta=.02 around beta=1: conditional eta_bound=%.6g' % positive_energy_eta_bound(1.,.02))
    print('Other matter energies, physical q stiffness, vacuum stability, drag and metric remain unresolved.')


if __name__=='__main__':
    reference_demo()
