"""Exact open-fan geometry and conditional flap kinematics, not a cavity solver.

Length is a declared geometric scale. No constitutive coefficient, phase window,
pressure waveform, electromagnetic constant or successful cycle is fitted here.
Angles q use a right-handed rotation about AB (+z). F2 belongs to tetrahedron 5.
"""
from dataclasses import dataclass
from itertools import combinations
from collections import Counter
import math
import numpy as np


@dataclass(frozen=True)
class OpenFan:
    ell: float = 1.0

    def __post_init__(self):
        if not math.isfinite(self.ell) or self.ell <= 0:
            raise ValueError('ell must be finite and positive')

    @property
    def theta(self): return math.acos(1/3)

    @property
    def delta(self): return 2*math.pi-5*self.theta

    @property
    def rho(self): return math.sqrt(3)*self.ell/2

    @property
    def area(self): return math.sqrt(3)*self.ell**2/4

    @property
    def pressure_moment(self): return self.ell**3/8

    @property
    def tetrahedron_volume(self): return self.ell**3/(6*math.sqrt(2))

    @property
    def cells(self):
        return [('A','B',f'C{i}',f'C{i+1}') for i in range(5)]

    def vertices(self):
        v={'A':np.array([0.,0.,self.ell/2]),
           'B':np.array([0.,0.,-self.ell/2])}
        for j in range(6):
            b=self.delta/2+j*self.theta
            v[f'C{j}']=self.rho*np.array([math.cos(b),math.sin(b),0.])
        return v

    def incidence(self):
        edges=set(); faces=Counter()
        for c in self.cells:
            edges.update(tuple(sorted(e)) for e in combinations(c,2))
            faces.update(tuple(sorted(f)) for f in combinations(c,3))
        return edges,faces

    def beta(self, side):
        if side not in (1,2): raise ValueError('side must be 1 or 2')
        return self.delta/2 if side==1 else -self.delta/2

    @staticmethod
    def sign(side):
        if side not in (1,2): raise ValueError('side must be 1 or 2')
        return -1 if side==1 else 1

    def basis(self,side,q=0.):
        b=self.beta(side)+q
        er=np.array([math.cos(b),math.sin(b),0.])
        et=np.array([-math.sin(b),math.cos(b),0.])
        return er, self.sign(side)*et, np.array([0.,0.,1.])

    def corners(self,side,q=0.):
        er,_,_=self.basis(side,q)
        return np.array([[0,0,self.ell/2],[0,0,-self.ell/2],self.rho*er])

    def point(self,side,r,z,q=0.,amplitude=0.):
        er,n,ez=self.basis(side,q)
        w,_,_=self.bubble(r,z,amplitude)
        return r*er+z*ez+w*n

    def bubble(self,r,z,amplitude):
        """Boundary-zero shape witness a*lambda_A*lambda_B*lambda_C.

        This is a counterexample to geometric uniqueness, not an assigned motion.
        Returns w, partial_r(w), partial_z(w).
        """
        u=r/self.rho
        w=amplitude*u*((1-u)**2/4-(z/self.ell)**2)
        wr=amplitude/self.rho*((1-4*u+3*u*u)/4-(z/self.ell)**2)
        wz=-2*amplitude*u*z/self.ell**2
        return w,wr,wz

    def normal(self,side,r=0.,z=0.,q=0.,amplitude=0.):
        er,n,ez=self.basis(side,q)
        _,wr,wz=self.bubble(r,z,amplitude)
        return (n-wr*er-wz*ez)/math.sqrt(1+wr*wr+wz*wz)

    def rim_separation(self,u,q):
        return 2*self.rho*u*abs(math.sin(q/2))

    def angular_gap(self,q1=0.,q2=0.): return self.delta+q1-q2

    def matched_face_distance(self,r,q1=0.,q2=0.):
        return 2*r*abs(math.sin(self.angular_gap(q1,q2)/2))

    def torque(self,side,pressure):
        """Uniform differential pressure, traction = pressure * outward normal."""
        return self.sign(side)*pressure*self.pressure_moment

    def swept_flux(self,side,qdot):
        """Integral of wall normal velocity; NOT the through-port fluid flux."""
        return self.sign(side)*self.pressure_moment*qdot

    def uniform_sheet_inertia(self,mass):
        """Conditional uniform thin sheet, about AB; no sheet mass supplied."""
        return mass*self.ell**2/8

    def triangle_quadrature(self,side,q=0.):
        a,b,c=self.corners(side,q)
        return [(2*a/3+b/6+c/6,self.area/3),
                (a/6+2*b/3+c/6,self.area/3),
                (a/6+b/6+2*c/3,self.area/3)]


def one_open_face(a1,a2,tol=1e-12):
    """Historical strict-interlock branch predicate, not the full current model.

    Excludes the author's later both-open tipping/contact state. Retained to
    reproduce the earlier conditional checks, not to reject that transition.
    """
    return a1>=-tol and a2>=-tol and abs(a1*a2)<=tol


def summary():
    f=OpenFan(); v=f.vertices(); edges,faces=f.incidence()
    print('Open fan: vertices=%d edges=%d faces=%d internal_faces=%d boundary_faces=%d'%(
        len(v),len(edges),len(faces),sum(n==2 for n in faces.values()),sum(n==1 for n in faces.values())))
    print('theta_deg=%.12f delta_deg=%.12f'%(math.degrees(f.theta),math.degrees(f.delta)))
    print('tip_gap/ell=%.12f face_area/ell^2=%.12f torque_coefficient/ell^3=%.12f'%(
        math.dist(v['C0'],v['C5']),f.area,f.pressure_moment))
    print('F1 outward normal:',f.normal(1))
    print('F2 outward normal:',f.normal(2))
    print('No constitutive response or successful valve cycle has been simulated.')


if __name__=='__main__': summary()
