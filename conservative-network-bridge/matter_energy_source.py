"""Conditional matter source from adiabatic oscillator energies.

NEW q role: a physical internal-background-state CANDIDATE, not the rigid
translation coordinate of the earlier hinge reference. Its actual SDF
identification and the matrix derivatives below remain unspecified.

H_A = p^T M(q)^-1 p/2 + x^T D(q) x/2 + U(q).
E_A = sum_n I_n omega_n(q) + U(q), with fixed nonnegative modal actions.
Q_A = -dE_A/dq, m_A = E_A/c^2. No vacuum mode sum is performed.
This is not a tetrahedral EM spectrum, a quantum-gravity model or an EP test.
"""
import math
import numpy as np
from scipy.linalg import eigh
from conservative_network_bridge import scalar, vector


def symmetric_matrix(value, name, n=None, positive=False):
    if not np.isrealobj(value):
        raise ValueError(name+' must be real')
    a=np.asarray(value,dtype=float)
    if a.ndim!=2 or a.shape[0]!=a.shape[1] or not 1<=len(a)<=32:
        raise ValueError(name+' must be square with size 1..32')
    if n is not None and a.shape!=(n,n):
        raise ValueError(name+' has the wrong size')
    if not np.isfinite(a).all():
        raise ValueError(name+' must be finite')
    tolerance=64*np.finfo(float).eps*float(np.max(np.abs(a)))
    if not np.allclose(a,a.T,rtol=0.,atol=tolerance):
        raise ValueError(name+' must be symmetric')
    a=(a+a.T)/2
    if positive and np.linalg.eigvalsh(a)[0]<=0:
        raise ValueError(name+' must be positive definite')
    return a


def spectrum(mass_matrix, stiffness_matrix):
    m=symmetric_matrix(mass_matrix,'inertia',positive=True)
    d=symmetric_matrix(stiffness_matrix,'stiffness',len(m),positive=True)
    values,modes=eigh(d,m,check_finite=True)
    if np.any(values<=0) or not np.isfinite(values).all():
        raise ValueError('Invalid generalized spectrum')
    return np.sqrt(values),modes,m,d


def adiabatic_energy(mass_matrix, stiffness_matrix, actions, offset=0.):
    omega,_,m,_=spectrum(mass_matrix,stiffness_matrix)
    action=vector(actions,len(m),'modal actions')
    if np.any(action<0):
        raise ValueError('Modal actions must be nonnegative')
    energy=float(action@omega+scalar(offset,'energy offset'))
    if not math.isfinite(energy) or energy<=0:
        raise ValueError('Total body energy must be positive')
    return energy


def source_response(mass_matrix, stiffness_matrix, mass_slope, stiffness_slope,
                    actions, offset=0., offset_slope=0., c_light=1.):
    """Hellmann-Feynman derivatives at q=0; isolated nondegenerate modes only.

    Normalization v_n^T M v_n=1 gives
    omega'_n = v_n^T(D'-omega_n^2 M')v_n/(2 omega_n).
    No assumption Q=g*m is imposed. Generalized charge is computed from energy.
    """
    omega,modes,m,d=spectrum(mass_matrix,stiffness_matrix)
    n=len(m)
    mp=symmetric_matrix(mass_slope,'inertia derivative',n)
    dp=symmetric_matrix(stiffness_slope,'stiffness derivative',n)
    action=vector(actions,n,'modal actions')
    if np.any(action<0):
        raise ValueError('Modal actions must be nonnegative')
    eigen=omega**2
    if n>1 and np.any(np.diff(eigen)<=128*np.finfo(float).eps*np.max(eigen)):
        raise ValueError('Resolve degenerate mode subspaces before assigning separate actions')
    slopes=np.sum(modes*(dp@modes-(mp@modes)*eigen[None,:]),axis=0)/(2*omega)
    energy=float(action@omega+scalar(offset,'energy offset'))
    if not math.isfinite(energy) or energy<=0:
        raise ValueError('Total body energy must be positive')
    eprime=float(action@slopes+scalar(offset_slope,'energy-offset derivative'))
    c=scalar(c_light,'light speed',positive=True)
    charge=-eprime
    mass=energy/c**2
    if not np.isfinite(slopes).all() or not all(map(math.isfinite,(eprime,mass))) or mass<=0:
        raise ValueError('Non-finite or unrepresentable response')
    return {'energy':energy,'energy_slope':eprime,'charge':charge,'mass':mass,
            'g':charge/mass,'fractional_charge':charge/energy,
            'frequencies':omega,'frequency_slopes':slopes,
            'fractional_frequency_slopes':slopes/omega}


def common_scale_response(mass_matrix, stiffness_matrix, actions, beta=.1,
                          offset=0., c_light=1.):
    """CONTROL hypothesis H(q)=f(q)H(0), f(0)=1, f'(0)=-beta.

    Requires M' = beta*M, D' = -beta*D, U'=-beta*U. It is a SUFFICIENT
    response law, not a microscopic derivation or a necessary matrix identity
    (isospectral basis rotations can change matrix entries without changing E).
    """
    beta=scalar(beta,'common sensitivity')
    offset=scalar(offset,'energy offset')
    m=symmetric_matrix(mass_matrix,'inertia',positive=True)
    d=symmetric_matrix(stiffness_matrix,'stiffness',len(m),positive=True)
    return source_response(m,d,beta*m,-beta*d,actions,offset=offset,
                           offset_slope=-beta*offset,c_light=c_light)


def relative_acceleration_difference(g_a,g_b):
    """Conditional eta for two probes in the SAME nonzero background gradient."""
    ga,gb=scalar(g_a,'coupling A'),scalar(g_b,'coupling B')
    denominator=abs(ga)+abs(gb)
    if denominator==0:
        raise ValueError('No response: acceleration comparison is undefined')
    return 2*abs(ga-gb)/denominator


def reference_demo():
    beta=.1
    ell=np.array([.4,.25])
    c=np.array([[3.,.2],[.2,5.]])
    a=2.
    d=c+a*np.outer(ell,ell)
    m=np.array([[1.,.05],[.05,1.5]])
    zero=np.zeros_like(m)
    print('CONDITIONAL ENERGY-RESPONSE PROTOTYPE; q IS NOT THE PREVIOUS RIGID DISPLACEMENT')
    print('All numerical parameters illustrative; c=1; no SDF material constants fitted.')
    # Only intrinsic face stiffness changes; link mismatch stiffness and inertia do not.
    face_a=source_response(m,d,zero,-2*beta*c,[1.,0.])
    face_b=source_response(m,d,zero,-2*beta*c,[0.,1.])
    print('Face stiffness only: g_A=%.12g g_B=%.12g eta=%.12g' %
          (face_a['g'],face_b['g'],relative_acceleration_difference(face_a['g'],face_b['g'])))
    # A concrete GEOMETRIC candidate: ell(q)=exp(-beta*q)*ell(0), C and M fixed.
    geometric_a=source_response(m,d,zero,-2*beta*a*np.outer(ell,ell),[1.,0.])
    geometric_b=source_response(m,d,zero,-2*beta*a*np.outer(ell,ell),[0.,1.])
    print('Leverage geometry only: g_A=%.12g g_B=%.12g eta=%.12g' %
          (geometric_a['g'],geometric_b['g'],relative_acceleration_difference(geometric_a['g'],geometric_b['g'])))
    # Full common Hamiltonian scaling: universal by construction, including offset.
    full_a=common_scale_response(m,d,[1.,0.],beta=beta,offset=.4)
    full_b=common_scale_response(m,d,[0.,1.],beta=beta,offset=1.1)
    print('Common H scaling CONTROL: g_A=%.12g g_B=%.12g eta=%.12g' %
          (full_a['g'],full_b['g'],relative_acceleration_difference(full_a['g'],full_b['g'])))
    # Even a common frequency change fails if a rest/binding sector is unresponsive.
    omega,_,_,_=spectrum(m,d)
    e_modes=float(np.sum(omega))
    no_offset=source_response(m,d,zero,-2*beta*d,[1.,1.])
    inert_offset=source_response(m,d,zero,-2*beta*d,[1.,1.],offset=e_modes)
    print('Unresponsive energy sector: g_A=%.12g g_B=%.12g eta=%.12g' %
          (no_offset['g'],inert_offset['g'],relative_acceleration_difference(no_offset['g'],inert_offset['g'])))
    # Rotation of the modal basis only, NOT a calculation of a Berry phase.
    identity=np.eye(2)
    generator=np.array([[0.,-1.],[1.,0.]])
    rotation=source_response(identity,d,zero,generator@d-d@generator,[1.,0.])
    print('Isospectral rotation only: charge=%.12g (roundoff scale, exact value zero)' % rotation['charge'])
    for name,body in (('A',full_a),('B',full_b)):
        print('Common-scaling body %s: Q=%.12g E=%.12g' % (name,body['charge'],body['energy']))
        print('  Exponential f: local E_second=%.12g; linear f: E_second=0' % (beta**2*body['energy']))
    print('Nonzero monopoles are possible in the declared energy-dependent candidate;')
    print('physical q, response law, vacuum stability, drag, metric and universality are NOT derived.')


if __name__=='__main__':
    reference_demo()
