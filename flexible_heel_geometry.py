"""Two explicit AB-heel flexure witnesses, NOT a selected SDF material mode.

X = r*er + z*ez + s_i*xi*(r/rho)**m*n_i, m=2 or 3.
Here xi is a LENGTH, n_i is the original cavity-outward normal, and
s_1=+1, s_2=-1 denote outlet-outward / inlet-inward opening directions.
AB has zero relative displacement AND zero slope in these witnesses. The
latter is a stronger illustrative constraint, not an inferred clamp law.
The other two edges detach from their ORIGINAL reference edge curves.

Ribbon area measures the ruled strips between those curves and the moved
edges, NOT hydraulic throat area, a connected port, or self-avoidance.
In particular pure-normal motion at C5 fails the OPTIONAL fixed T5 envelope.
Actual sidewall motion, radial retreat, contact and anatomical ports remain
unidentified. No mode, mass, stiffness, damping, phase law or trajectory is
inferred, and no network state or wave history is reset.
"""
from dataclasses import dataclass
from numbers import Real
import math
import numpy as np
from tetrahedral_pair_geometry import OpenFan


def _real(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(name + ' must be a finite real scalar')
    try:
        value = float(value)
    except (OverflowError, ValueError):
        raise ValueError(name + ' must be a finite real scalar') from None
    if not math.isfinite(value):
        raise ValueError(name + ' must be a finite real scalar')
    return value


def _side(side):
    if (isinstance(side, (bool, np.bool_)) or
            not isinstance(side, (int, np.integer)) or side not in (1, 2)):
        raise ValueError('side must be integer 1 or 2')
    return 1. if side == 1 else -1.


@dataclass(frozen=True)
class FlexibleWallWork:
    swept_rate: float
    cavity_power: float
    gap_power: float
    mechanical_power: float
    residual: float


@dataclass(frozen=True)
class HeelFaceWitness:
    edge: float
    degree: int

    def __post_init__(self):
        edge = _real(self.edge, 'edge')
        if edge <= 0:
            raise ValueError('positive edge required')
        if (isinstance(self.degree, (bool, np.bool_)) or
                not isinstance(self.degree, (int, np.integer)) or
                self.degree not in (2, 3)):
            raise ValueError('select illustrative witness degree 2 or 3 explicitly')
        object.__setattr__(self, 'edge', edge)
        object.__setattr__(self, 'degree', int(self.degree))
        try:
            area = self.fan.area
        except OverflowError:
            raise ValueError('finite resolved positive reference area required') from None
        if not math.isfinite(area) or area <= 0:
            raise ValueError('finite resolved positive reference area required')

    @property
    def fan(self):
        return OpenFan(self.edge)

    @property
    def pressure_area(self):
        """Integral of psi over the PROJECTED triangle; units length squared."""
        return self.fan.area * (2. / ((self.degree + 1)*(self.degree + 2)))

    def profile(self, u):
        """psi, dpsi/du, d2psi/du2; u is radial fraction in [0,1]."""
        u = _real(u, 'u')
        if not 0 <= u <= 1:
            raise ValueError('u must be in [0,1]; no clipping')
        m = self.degree
        return u**m, m*u**(m-1), m*(m-1)*u**(m-2)

    def point(self, side, u, z, amplitude):
        s = _side(side)
        psi, _, _ = self.profile(u)
        z = _real(z, 'z')
        xi = _real(amplitude, 'amplitude')
        if abs(z) > self.edge*(1-float(u))/2:
            raise ValueError('point outside reference triangular parameter domain')
        er, n, ez = self.fan.basis(side)
        result = self.fan.rho*float(u)*er + z*ez + s*xi*psi*n
        if not np.all(np.isfinite(result)):
            raise FloatingPointError('surface point not numerically resolved')
        return result

    def normal(self, side, u, amplitude):
        """Cavity-outward unit normal of this supplied graph, not a solution."""
        s = _side(side)
        _, derivative, _ = self.profile(u)
        xi = _real(amplitude, 'amplitude')
        er, n, _ = self.fan.basis(side)
        slope = s*xi*derivative/self.fan.rho
        if not math.isfinite(slope):
            raise FloatingPointError('surface slope not numerically resolved')
        return (n-slope*er)/math.hypot(1., slope)

    def ribbon_area(self, amplitude):
        """Two geometric edge strips; NOT an inferred hydraulic aperture."""
        xi = _real(amplitude, 'amplitude')
        return _real((2./(self.degree+1))*self.edge*abs(xi), 'ribbon area')

    def swept_rate(self, side, speed):
        """Wall-normal volume-rate contribution, NOT through-port flow."""
        return _real(_side(side)*self.pressure_area*_real(speed, 'speed'),
                     'swept rate')

    def pressure_force(self, side, inside_pressure, gap_pressure):
        dp = (_real(inside_pressure, 'inside pressure') -
              _real(gap_pressure, 'gap pressure'))
        return _real(_side(side)*self.pressure_area*dp, 'pressure force')

    def pressure_work(self, side, inside_pressure, gap_pressure, speed):
        """Reciprocal wall work only; no physical elastic potential supplied."""
        pc = _real(inside_pressure, 'inside pressure')
        pg = _real(gap_pressure, 'gap pressure')
        rate = self.swept_rate(side, speed)
        cavity = _real(-pc*rate, 'cavity power')
        gap = _real(pg*rate, 'gap power')
        mechanical = _real((pc-pg)*rate, 'mechanical power')
        residual = math.fsum((cavity, gap, mechanical))
        return FlexibleWallWork(rate, cavity, gap, mechanical, residual)
