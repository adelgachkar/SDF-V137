"""Reciprocal five-cavity / two-flap reduced network on a fixed geometry branch.

Each cavity retains its own uniform-pressure mode. Supplied compliance is NOT
computed from a full tetrahedron. Connections, impedances, delays, initial waves,
actual deformation coupling and inertia must come from the physical model.
Midpoint integration preserves quadratic energy; it is NOT exact continuous
motion or a contact/valve-switch solver. Packet delays require steps*dt to be
the independently supplied physical one-way delay. No topology is selected here.
"""
from dataclasses import dataclass
from collections import deque
import math
import numpy as np
from cavity_wave_handoff import BidirectionalDelay


def _vector(value,size,name):
    if np.iscomplexobj(value):raise ValueError(f'{name} requires real time-domain samples, not phasors')
    v=np.asarray(value,dtype=float)
    if v.shape!=(size,) or not np.all(np.isfinite(v)):
        raise ValueError(f'{name} must be a finite vector of length {size}')
    return v.copy()


def reference_opening_coupling(pressure_moment):
    """Conditional full-face reference branch: F=(K*p1,-K*p5).

    Not an assertion of the actual hinge or wall-admissible deformation mode.
    """
    if not math.isfinite(pressure_moment) or pressure_moment<=0:
        raise ValueError('positive finite pressure moment required')
    G=np.zeros((5,2));G[0,0]=pressure_moment;G[4,1]=-pressure_moment
    return G


@dataclass(frozen=True)
class CavityConnection:
    left: int
    right: int
    impedance: float
    delay_steps: int
    initial_right: tuple=()
    initial_left: tuple=()
    # Initial packet values are POWER-normalized pressure/sqrt(Z).


@dataclass(frozen=True)
class NetworkStep:
    incoming: np.ndarray
    outgoing: np.ndarray
    midpoint_pressures: np.ndarray
    midpoint_velocities: np.ndarray
    pressure_drive: np.ndarray
    incoming_wave_energy: float
    outgoing_wave_energy: float
    external_work: float
    energy_before: float
    energy_after: float


class FiveCavityWaveNetwork:
    def __init__(self,compliances,inertia,coupling,connections,dt,
                 pressures,velocities,coordinates):
        self.C=_vector(compliances,5,'compliances')
        self.p=_vector(pressures,5,'pressures')
        self.v=_vector(velocities,2,'velocities')
        self.q=_vector(coordinates,2,'coordinates')
        if np.iscomplexobj(inertia) or np.iscomplexobj(coupling):
            raise ValueError('real inertia and volume coupling required')
        self.M=np.asarray(inertia,dtype=float).copy()
        self.G=np.asarray(coupling,dtype=float).copy()
        if np.any(self.C<=0) or not math.isfinite(dt) or dt<=0:
            raise ValueError('positive compliance and timestep required')
        if self.M.shape!=(2,2) or not np.all(np.isfinite(self.M)) or not np.array_equal(self.M,self.M.T):
            raise ValueError('finite symmetric 2x2 inertia required')
        try:np.linalg.cholesky(self.M)
        except np.linalg.LinAlgError as error:raise ValueError('positive definite inertia required') from error
        if self.G.shape!=(5,2) or not np.all(np.isfinite(self.G)):
            raise ValueError('finite 5x2 volume/coordinate coupling required')
        self.dt=dt;self.connections=tuple(connections);self.lines=[]
        self.P=np.zeros((5,2*len(self.connections)));Z=[]
        for j,c in enumerate(self.connections):
            if not all(isinstance(i,(int,np.integer)) and not isinstance(i,(bool,np.bool_)) and 0<=i<5 for i in (c.left,c.right)):
                raise ValueError('integer cavity indices in 0..4 required')
            if not math.isfinite(c.impedance) or c.impedance<=0:
                raise ValueError('positive finite path impedance required')
            line=BidirectionalDelay(c.delay_steps,dt)
            for name in ('right','left'):
                initial=getattr(c,'initial_'+name)
                if len(initial):setattr(line,name,deque(_vector(initial,int(c.delay_steps),'initial '+name)))
            self.lines.append(line)
            self.P[c.left,2*j]=1.;self.P[c.right,2*j+1]=1.
            Z.extend((c.impedance,c.impedance))
        self.Z=np.asarray(Z);self.sqrtZ=np.sqrt(self.Z)
        self.H=np.zeros((7,7));self.H[:5,:5]=np.diag(self.C);self.H[5:,5:]=self.M
        W=(self.P/self.Z[None,:])@self.P.T
        self.A=np.block([[-W,-self.G],[self.G.T,np.zeros((2,2))]])

    @property
    def cavity_energy(self):return .5*float(self.p@(self.C*self.p))
    @property
    def mechanical_energy(self):return .5*float(self.v@self.M@self.v)
    @property
    def wave_energy(self):return sum(line.energy for line in self.lines)
    @property
    def stored_energy(self):return self.cavity_energy+self.mechanical_energy+self.wave_energy
    @property
    def isolated_cavity_stiffness(self):
        """G^T C^-1 G if port flows vanish; not an additional spring."""
        return self.G.T@(self.G/self.C[:,None])

    def arrivals(self):
        a=[]
        for c,line in zip(self.connections,self.lines):
            root=math.sqrt(c.impedance)
            a.extend((line.left[0]*root,line.right[0]*root))
        return np.asarray(a)

    def step(self,volume_sources=None,other_forces=None):
        """Fixed-branch midpoint/packet step, not a contact-event integrator.

        other_forces EXCLUDES G.T@p already included here. Gap forces, if not
        explicitly stored in a larger fluid model, belong to external work.
        Coordinates are advanced without projecting or switching constraints;
        this method alone must not be interpreted as a physical valve cycle.
        """
        u=np.zeros(5) if volume_sources is None else _vector(volume_sources,5,'sources')
        f=np.zeros(2) if other_forces is None else _vector(other_forces,2,'forces')
        a=self.arrivals();h=self.dt
        x0=np.concatenate((self.p,self.v))
        source=np.concatenate((2*self.P@(a/self.Z)+u,f))
        x1=np.linalg.solve(self.H-h*self.A/2,(self.H+h*self.A/2)@x0+h*source)
        return self._commit_midpoint(x1,a,u,f)

    def _commit_midpoint(self,x1,a,u,f):
        """Commit an already checked trial; sustained ideal contact does no work.

        Contact trials must enforce J*v_mid=0 and check geometry before calling.
        This helper never chooses or projects a contact/impact outcome.
        """
        before=self.stored_energy;h=self.dt
        x0=np.concatenate((self.p,self.v))
        mid=(x0+x1)/2;p=mid[:5];v=mid[5:]
        b=self.P.T@p-a
        external=h*float(p@u+v@f)
        for j,(c,line) in enumerate(zip(self.connections,self.lines)):
            root=math.sqrt(c.impedance)
            line.step(b[2*j]/root,b[2*j+1]/root)
        self.p=x1[:5].copy();self.v=x1[5:].copy();self.q=self.q+h*v
        return NetworkStep(a,b,p,v,self.G.T@p,
            h*float(np.sum(a*a/self.Z)),h*float(np.sum(b*b/self.Z)),
            external,before,self.stored_energy)
