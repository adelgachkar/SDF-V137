"""Conditional two-flexible-face link and periodic scalar-cell homogenization.

A reference mechanism, NOT SDF geometry, an EM solve, a valve-cycle simulation,
or a derivation of mass coupling. q has a displacement-like normalization in
this mechanical reference only. Both face deformations store elastic energy.
Static condensation is exact for the declared quadratic branch, not a dynamic
elimination valid at arbitrary frequency.
"""
import numpy as np
from conservative_network_bridge import scalar, vector


def _faces(a, levers, torsion, torques):
    a = scalar(a, 'link stiffness', positive=True)
    ell = vector(levers, 2, 'face levers')
    tau = vector(torques, 2, 'face torques')
    if not np.isrealobj(torsion):
        raise ValueError('Face stiffness must be real')
    c = np.asarray(torsion, dtype=float)
    if c.shape != (2, 2) or not np.isfinite(c).all() or not np.allclose(c, c.T, rtol=1e-13, atol=0.):
        raise ValueError('Face stiffness must be finite and symmetric')
    c = (c + c.T)/2
    if np.linalg.eigvalsh(c)[0] <= 0:
        raise ValueError('Both-face elastic stiffness must be positive definite')
    return a, ell, c, tau


def condense_faces(a, levers, torsion, torques=(0., 0.)):
    """Minimize E=a/2*(delta-ell.theta)^2+theta.C.theta/2-tau.theta.

    Returns E_min(delta)=k/2*delta^2-J*delta+constant and the minimizing
    face deformation theta=theta_slope*delta+theta_offset. Cross-face elastic
    coupling is allowed through the off-diagonal entries of C.
    """
    a, ell, c, tau = _faces(a, levers, torsion, torques)
    cinv_ell = np.linalg.solve(c, ell)
    cinv_tau = np.linalg.solve(c, tau)
    # Compliance form avoids subtraction of nearly equal positive stiffnesses.
    k = 1. / (1./a + float(ell @ cinv_ell))
    d = c + a*np.outer(ell, ell)
    slope = np.linalg.solve(d, a*ell)
    offset = np.linalg.solve(d, tau)
    return {'k': k, 'J': k*float(ell @ cinv_tau),
            'constant': -.5*float(tau @ offset),
            'theta_slope': slope, 'theta_offset': offset}


def face_energy(delta, theta, a, levers, torsion, torques=(0., 0.)):
    a, ell, c, tau = _faces(a, levers, torsion, torques)
    delta = scalar(delta, 'relative coordinate')
    theta = vector(theta, 2, 'face deformation')
    return float(.5*a*(delta-ell@theta)**2 + .5*theta@c@theta - tau@theta)


def finite_torque_sources(n, links):
    """A condensed oriented link (i,j,J) produces s_i=-J, s_j=+J.

    Finite fully included internal links give zero total source. These are
    generalized loads, NOT positive masses. Missing boundary reactions must
    not be mistaken for a monopole source produced by internal torques.
    """
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or not 1 <= n <= 256:
        raise ValueError('Invalid finite graph size')
    s = np.zeros(n)
    for i, j, load in links:
        if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or not 0 <= v < n for v in (i, j)) or i == j:
            raise ValueError('Invalid link endpoints')
        load = scalar(load, 'condensed edge load')
        s[i] -= load
        s[j] += load
    return s


def homogenize_scalar_cell(lattice, positions, edges):
    """Exact static periodic corrector for a declared scalar quadratic cell.

    lattice columns: three lattice vectors; positions: N physical 3D positions.
    Edge=(i,j,integer_shift,k), connecting i to j+lattice@integer_shift.
    Each undirected physical edge is listed ONCE. Self-edges across different
    cells are valid. Maximum 64 sites and 512 edges; no SDF topology inferred.

    E_cell(p,chi)=1/2 sum_e k_e*(b_e.p + chi_j-chi_i)^2.
    Gauge chi_0=0; minimize over remaining periodic internal coordinates.
    Returned K is the Hessian of minimized energy PER PHYSICAL CELL VOLUME,
    not the affine bond sum. A singular spatial K is returned, not repaired.
    No local pinning is added to hide a disconnected internal graph.
    """
    if not np.isrealobj(lattice) or not np.isrealobj(positions):
        raise ValueError('Geometry must be real')
    h, r = np.asarray(lattice, dtype=float), np.asarray(positions, dtype=float)
    if h.shape != (3, 3) or not np.isfinite(h).all():
        raise ValueError('Lattice must be finite and 3 by 3')
    volume = abs(float(np.linalg.det(h)))
    if not np.isfinite(volume) or volume <= 0:
        raise ValueError('Lattice volume must be positive')
    if r.ndim != 2 or r.shape[1] != 3 or not 1 <= len(r) <= 64 or not np.isfinite(r).all():
        raise ValueError('Expected 1..64 finite site positions')
    n = len(r)
    edges = list(edges)
    if not 1 <= len(edges) <= 512:
        raise ValueError('Expected 1..512 cell edges')
    b, incidence, weights = np.zeros((len(edges), 3)), np.zeros((len(edges), n)), np.zeros(len(edges))
    adjacency, seen = [set() for _ in range(n)], set()
    for e, (i, j, shift, k) in enumerate(edges):
        if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or not 0 <= v < n for v in (i, j)):
            raise ValueError('Invalid periodic endpoints')
        shift = tuple(shift)
        if len(shift) != 3 or any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) for v in shift):
            raise ValueError('Periodic shift must contain three integers')
        if i == j and shift == (0, 0, 0):
            raise ValueError('Zero self-edge')
        forward, backward = (i,j,shift), (j,i,tuple(-v for v in shift))
        key = min(forward, backward)
        if key in seen:
            raise ValueError('Duplicate periodic undirected edge')
        seen.add(key)
        weights[e] = scalar(k, 'cell edge stiffness', positive=True)
        b[e] = r[j] + h@np.asarray(shift) - r[i]
        incidence[e,i] -= 1
        incidence[e,j] += 1
        adjacency[i].add(j)
        adjacency[j].add(i)
    reached, pending = {0}, [0]
    while pending:
        for j in adjacency[pending.pop()]:
            if j not in reached:
                reached.add(j)
                pending.append(j)
    if len(reached) != n:
        raise ValueError('Periodic quotient graph must be connected')
    corrector = np.zeros((n, 3))
    free = incidence[:, 1:]
    if n > 1:
        corrector[1:] = np.linalg.solve(free.T@(weights[:,None]*free),
                                         -free.T@(weights[:,None]*b))
    relaxed = b + incidence@corrector
    return {'K': relaxed.T@(weights[:,None]*relaxed)/volume,
            'K_affine': b.T@(weights[:,None]*b)/volume,
            'corrector': corrector, 'bond_vectors': b, 'incidence': incidence,
            'weights': weights, 'volume': volume}


def reference_demo():
    print('CONDITIONAL TWO-FACE REFERENCE; NOT TETRAHEDRAL GEOMETRY OR MASS COUPLING')
    link = condense_faces(2., [.4,.25], [[3.,0.],[0.,5.]], [.1,-.05])
    print('k_eff=%.12g J=%.12g' % (link['k'],link['J']))
    print('source on a fully included single link:', finite_torque_sources(2,[(0,1,link['J'])]))
    cube = [(0,0,(1,0,0),link['k']), (0,0,(0,1,0),link['k']), (0,0,(0,0,1),link['k'])]
    uniform = homogenize_scalar_cell(np.eye(3), [[0.,0.,0.]], cube)
    print('one-site cubic K diagonal:',np.diag(uniform['K']))
    edges = [(0,1,(0,0,0),1.),(1,0,(1,0,0),3.),
             (0,0,(0,1,0),1.),(0,0,(0,0,1),1.)]
    relaxed = homogenize_scalar_cell(np.eye(3), [[0.,0.,0.],[.25,0.,0.]], edges)
    print('two-site K_affine diagonal:', np.diag(relaxed['K_affine']))
    print('two-site K_relaxed diagonal:', np.diag(relaxed['K']))
    print('Non-affine correction matters; isotropy and positive mass charge are NOT inferred.')


if __name__ == '__main__':
    reference_demo()
