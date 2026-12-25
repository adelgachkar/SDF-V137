"""Conditional scalar network prototype, NOT a tetrahedral/gravity solver.

E = (1/2) sum_edges k_ij (q_i-q_j)^2 + (1/2) sum_i pin_i q_i^2 - sum_i s_i q_i.
All coefficients/couplings below are assumptions, NOT extracted from SDF.
Graph examples retain reciprocity and explicitly handle the constant zero mode.
Cubic examples use UNIT lattice spacing and zero Dirichlet exterior, NOT an SDF
or quasicrystalline geometry. They never import or execute the optical/ADDA code.
No dynamics, drag, equivalence-principle or GR acceptance is implied.
Run: python -B conservative_network_bridge.py
"""
import math
import numpy as np
from scipy.fft import dstn, idstn


def scalar(value, name, positive=False, nonnegative=False):
    if isinstance(value, (bool, np.bool_)) or not np.isrealobj(value):
        raise ValueError(name + ' must be real')
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise ValueError(name + ' must be a finite scalar') from None
    if not math.isfinite(value) or (positive and value <= 0) or (nonnegative and value < 0):
        raise ValueError('Invalid ' + name)
    return value


def vector(value, n, name):
    if not np.isrealobj(value):
        raise ValueError(name + ' must be real')
    a = np.asarray(value, dtype=float)
    if a.shape != (n,) or not np.isfinite(a).all():
        raise ValueError('Invalid ' + name)
    return a


def graph_operator(n, edges, pinning=None):
    """Small connected undirected graph; each edge appears ONCE; n <= 256."""
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or not 2 <= n <= 256:
        raise ValueError('Graph size must be an integer in 2..256')
    pins = np.zeros(n) if pinning is None else vector(pinning, n, 'pinning')
    if np.any(pins < 0):
        raise ValueError('Pinning must be nonnegative')
    a = np.diag(pins.copy())
    seen, adjacency = set(), [set() for _ in range(n)]
    for i, j, weight in edges:
        if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) for v in (i, j)):
            raise ValueError('Node indices must be integers')
        if i == j or not (0 <= i < n and 0 <= j < n):
            raise ValueError('Invalid edge')
        pair = tuple(sorted((i, j)))
        if pair in seen:
            raise ValueError('Duplicate undirected edge')
        seen.add(pair)
        k = scalar(weight, 'edge stiffness', positive=True)
        a[i, i] += k
        a[j, j] += k
        a[i, j] -= k
        a[j, i] -= k
        adjacency[i].add(j)
        adjacency[j].add(i)
    reached, pending = {0}, [0]
    while pending:
        for j in adjacency[pending.pop()]:
            if j not in reached:
                reached.add(j)
                pending.append(j)
    if len(reached) != n:
        raise ValueError('Graph must be connected')
    return a, pins


def solve_graph(n, edges, sources, pinning=None, anchors=()):
    """Anchors have q=0. Closed gapless graphs require zero net source.

    Compatible closed solutions have mean(q)=0, a gauge choice, not pinning.
    A 1e-12 relative cancellation tolerance handles floating-point source sums.
    """
    a, pins = graph_operator(n, edges, pinning)
    s = vector(sources, n, 'sources')
    anchors = tuple(anchors)
    if len(set(anchors)) != len(anchors) or any(
        isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer)) or not 0 <= i < n
        for i in anchors
    ):
        raise ValueError('Invalid anchors')
    if anchors and np.any(s[list(anchors)] != 0):
        raise ValueError('Sources must not be placed on fixed anchors')
    closed_gapless = not anchors and not np.any(pins > 0)
    if closed_gapless:
        if abs(float(s.sum())) > 1e-12 * max(float(np.abs(s).sum()), np.finfo(float).tiny):
            raise ValueError('Closed gapless graph: nonzero net source has no static equilibrium')
        # Remove ONLY roundoff-sized incompatibility, not a physical background.
        s = s - s.mean()
    fixed = (0,) if closed_gapless else anchors
    free = [i for i in range(n) if i not in fixed]
    q = np.zeros(n)
    if free:
        q[free] = np.linalg.solve(a[np.ix_(free, free)], s[free])
    if closed_gapless:
        q -= q.mean()
    return q, a, s


def energy(q, a, s):
    return float(0.5 * q @ a @ q - s @ q)


def cubic_green(n, stiffness=1., pinning=0.):
    """Unit central source, unit spacing, n^3 interior sites, exterior q=0.

    Exact DST diagonalization of the finite cubic operator, not a new iteration.
    n <= 97 bounds demo memory; this is NOT an extension/bypass of the ADDA FFT
    residual checker, whose original grid cap remains unchanged.
    """
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or n % 2 != 1 or not 9 <= n <= 97:
        raise ValueError('Cubic side must be odd and in 9..97')
    k = scalar(stiffness, 'stiffness', positive=True)
    pin = scalar(pinning, 'pinning', nonnegative=True)
    s = np.zeros((n, n, n))
    s[n // 2, n // 2, n // 2] = 1.
    one = 4 * k * np.sin(np.pi * np.arange(1, n + 1) / (2 * (n + 1))) ** 2
    eigen = one[:, None, None] + one[None, :, None] + one[None, None, :] + pin
    return idstn(dstn(s, type=1, norm='ortho', workers=1) / eigen,
                 type=1, norm='ortho', workers=1)


def cubic_apply(q, stiffness=1., pinning=0.):
    q = np.asarray(q)
    if not np.isrealobj(q) or q.ndim != 3 or len(set(q.shape)) != 1 or not np.isfinite(q).all():
        raise ValueError('Expected a finite real cubic array')
    k = scalar(stiffness, 'stiffness', positive=True)
    pin = scalar(pinning, 'pinning', nonnegative=True)
    out = (6 * k + pin) * q
    for axis in range(3):
        lo, hi = [slice(None)] * 3, [slice(None)] * 3
        lo[axis], hi[axis] = slice(None, -1), slice(1, None)
        out[tuple(lo)] -= k * q[tuple(hi)]
        out[tuple(hi)] -= k * q[tuple(lo)]
    return out


def axis_force(q, radius, probe_coupling=1., probe_mass=1.):
    """Central finite difference of U_interaction=-g_probe*m*q on +x axis.

    Source-induced interaction only; not boundary-image self-energy of a probe.
    """
    if isinstance(radius, (bool, np.bool_)) or not isinstance(radius, (int, np.integer)):
        raise ValueError('Radius must be an integer')
    if q.ndim != 3 or len(set(q.shape)) != 1 or q.shape[0] % 2 != 1:
        raise ValueError('Expected an odd cubic field')
    c = q.shape[0] // 2
    if not 1 <= radius < c:
        raise ValueError('Radius must leave room for the centered difference')
    g = scalar(probe_coupling, 'probe coupling')
    m = scalar(probe_mass, 'probe mass', positive=True)
    return float(g * m * (q[c + radius + 1, c, c] - q[c + radius - 1, c, c]) / 2)


def continuum_force(radius, stiffness=1., pinning=0., source_coupling=1.,
                    probe_coupling=1., source_mass=1., probe_mass=1.):
    """Conditional isotropic continuum: Coulomb-like or screened Yukawa force."""
    r = scalar(radius, 'radius', positive=True)
    k = scalar(stiffness, 'stiffness', positive=True)
    pin = scalar(pinning, 'pinning', nonnegative=True)
    gs = scalar(source_coupling, 'source coupling')
    gp = scalar(probe_coupling, 'probe coupling')
    ms = scalar(source_mass, 'source mass', positive=True)
    mp = scalar(probe_mass, 'probe mass', positive=True)
    inv_length = math.sqrt(pin / k)
    return -gs * gp * ms * mp / (4 * math.pi * k) * math.exp(-r * inv_length) * (1/r**2 + inv_length/r)


def dispersion(wavevector, stiffness=1., pinning=0., inertia=1.):
    """omega(k) of a conservative cubic scalar wave, unit lattice spacing."""
    p = vector(wavevector, 3, 'wavevector')
    k = scalar(stiffness, 'stiffness', positive=True)
    pin = scalar(pinning, 'pinning', nonnegative=True)
    chi = scalar(inertia, 'inertia', positive=True)
    return math.sqrt(float(pin + 4*k*np.sum(np.sin(p/2)**2)) / chi)


def demo():
    print('CONDITIONAL SCALAR CUBIC PROTOTYPE; NOT SDF/GR/ADDA VALIDATION')
    for n, pin in ((33, 0.), (65, 0.), (97, 0.), (97, .04)):
        q = cubic_green(n, pinning=pin)
        rhs = np.zeros_like(q)
        rhs[n//2, n//2, n//2] = 1.
        residual = np.linalg.norm((cubic_apply(q, pinning=pin)-rhs).ravel())
        print('n=%d pin=%.3g residual=%.6e' % (n, pin, residual))
        for r in (4, 8, 12):
            f = axis_force(q, r)
            ref = continuum_force(r, pinning=pin)
            print('  r=%d F_lattice=%+.12g F_cont=%+.12g ratio=%.9g' % (r, f, ref, f/ref))
    print('SPATIAL REFINEMENT: boundary coordinates +/-16, physical r=4; K=g=M=m=1')
    for n, h in ((31, 1.), (63, .5), (95, 1/3)):
        # -Delta_h q = delta_site/h^3 -> q_physical = G_unit/h.
        # One more 1/h comes from the force derivative. No fitted amplitude.
        q = cubic_green(n)
        r_site = int(round(4/h))
        f = axis_force(q, r_site) / h**2
        ref = continuum_force(4)
        print('  n=%d h=%.9g F=%+.12g ratio_to_infinite_continuum=%.9g' % (n,h,f,f/ref))
    eta = 2*abs(1.-1.02)/(1.+1.02)
    print('Assumed g_A=1, g_B=1.02 -> conditional Eotvos eta=%.12g' % eta)
    print('No force/drag/equivalence/metric acceptance flags are set.')


if __name__ == '__main__':
    demo()
