"""Variable-duration lossless wave packets and causal five-cavity substeps.

Transport is exact for the supplied piecewise-constant packet field, not for an
unknown continuous substrate wave. New outgoing packets still approximate the
node/mechanical dynamics by midpoint integration. No amplitude interpolation,
physical delay rounding, impact law, or exact collision-time solver is added.
"""
from collections import deque
from dataclasses import dataclass
import math
import numpy as np
from five_cavity_wave_network import FiveCavityWaveNetwork,CavityConnection,NetworkStep
from cavity_network_contact import contact_network_step,ContactNetworkStep


class DurationDelay:
    """Two directions ordered by arrival, with (duration, pressure/sqrt(Z))."""
    def __init__(self,delay,initial_right=(),initial_left=()):
        if not math.isfinite(delay) or delay<=0:raise ValueError('positive physical one-way delay required')
        self.delay=float(delay)
        self.right=self._profile(initial_right)
        self.left=self._profile(initial_left)

    def _profile(self,profile):
        if len(profile)==0:return deque([(self.delay,0.)])
        out=deque()
        for duration,amplitude in profile:
            if np.iscomplexobj(amplitude):raise ValueError('real time-domain wave samples required')
            if not math.isfinite(duration) or duration<=0 or not math.isfinite(amplitude):
                raise ValueError('positive durations and finite amplitudes required')
            out.append((float(duration),float(amplitude)))
        total=math.fsum(t for t,_ in out)
        if not math.isclose(total,self.delay,rel_tol=32*np.finfo(float).eps,abs_tol=0.):
            raise ValueError('initial profile durations must cover the supplied one-way delay')
        return out

    @property
    def energy(self):
        return math.fsum(t*w*w for direction in (self.right,self.left) for t,w in direction)

    @property
    def front_limit(self):return min(self.delay,self.right[0][0],self.left[0][0])

    @property
    def arrivals(self):return self.left[0][1],self.right[0][1]

    def validate_step(self,duration,in_left,in_right):
        if not math.isfinite(duration) or duration<=0 or duration>self.front_limit:
            raise ValueError('substep must end no later than the next stored wave front')
        if np.iscomplexobj(in_left) or np.iscomplexobj(in_right) or not all(math.isfinite(x) for x in (in_left,in_right)):
            raise ValueError('finite real outgoing amplitudes required')

    @staticmethod
    def _shift(direction,h,incoming):
        duration,outgoing=direction.popleft()
        if duration>h:direction.appendleft((duration-h,outgoing))
        # Only IDENTICAL neighboring values can merge without changing the field.
        if direction and direction[-1][1]==incoming:
            old,_=direction.pop();direction.append((math.fsum((old,h)),float(incoming)))
        else:direction.append((h,float(incoming)))
        return outgoing

    def advance(self,duration,in_left,in_right):
        self.validate_step(duration,in_left,in_right)
        out_right=self._shift(self.right,duration,in_left)
        out_left=self._shift(self.left,duration,in_right)
        return out_left,out_right


@dataclass(frozen=True)
class TimedCavityConnection:
    left: int
    right: int
    impedance: float
    delay: float
    initial_right: tuple=()
    initial_left: tuple=()


@dataclass(frozen=True)
class TimedNetworkStep:
    start: float
    end: float
    duration: float
    remaining_requested: float
    contact: ContactNetworkStep


class FractionalCavityNetwork(FiveCavityWaveNetwork):
    """Stage-13 contact guards plus non-integer physical transport delays.

    Use step(duration,...), NOT the legacy external contact_network_step entry.
    Each accepted substep stops at a wave front, the numerical cap, or the user
    horizon. A collision still rejects the WHOLE candidate substep atomically.
    Reattempting a shorter prefix recomputes pressure/motion and outgoing waves;
    it never installs the old dense interpolation as a physical event state.
    """
    def __init__(self,compliances,inertia,coupling,connections,max_step,
                 pressures,velocities,coordinates):
        connections=tuple(connections)
        # Reuse validation and the same pressure/mechanical matrices. The legacy
        # one-cell queues are temporary construction objects, not initial fields.
        placeholders=[CavityConnection(c.left,c.right,c.impedance,1) for c in connections]
        super().__init__(compliances,inertia,coupling,placeholders,max_step,pressures,velocities,coordinates)
        self.connections=connections
        self.lines=[DurationDelay(c.delay,c.initial_right,c.initial_left) for c in connections]
        self.max_step=max_step;self.time=0.;self._accepting=False

    @property
    def front_limit(self):return min((line.front_limit for line in self.lines),default=math.inf)

    def arrivals(self):
        out=[]
        for c,line in zip(self.connections,self.lines):
            root=math.sqrt(c.impedance);left,right=line.arrivals
            out.extend((left*root,right*root))
        return np.asarray(out)

    def step(self,duration,normals=(),offsets=(),volume_sources=None,other_forces=None,tolerance=1e-11):
        if not math.isfinite(duration) or duration<=0:raise ValueError('positive requested duration required')
        h=min(duration,self.max_step,self.front_limit);start=self.time
        if not math.isfinite(start+h) or start+h<=start:
            raise FloatingPointError('clock cannot resolve the requested positive substep')
        old_dt=self.dt;self.dt=h;self._accepting=True
        try:
            result=contact_network_step(self,normals,offsets,volume_sources,other_forces,tolerance)
        finally:
            self.dt=old_dt;self._accepting=False
        return TimedNetworkStep(start,self.time,h,duration-h,result)

    def _commit_midpoint(self,x1,a,u,f):
        if not self._accepting:raise ValueError('use the causal step(duration,...) interface')
        before=self.stored_energy;h=self.dt
        x0=np.concatenate((self.p,self.v));mid=(x0+x1)/2;p=mid[:5];v=mid[5:]
        b=self.P.T@p-a;q1=self.q+h*v;external=h*float(p@u+v@f)
        if not np.all(np.isfinite(x1)) or not np.all(np.isfinite(q1)) or not np.all(np.isfinite(b)) or not math.isfinite(before+external):
            raise FloatingPointError('nonfinite trial rejected before state/transport mutation')
        for j,(c,line) in enumerate(zip(self.connections,self.lines)):
            root=math.sqrt(c.impedance)
            line.validate_step(h,b[2*j]/root,b[2*j+1]/root)
        for j,(c,line) in enumerate(zip(self.connections,self.lines)):
            root=math.sqrt(c.impedance)
            line.advance(h,b[2*j]/root,b[2*j+1]/root)
        self.p=x1[:5].copy();self.v=x1[5:].copy();self.q=q1;self.time+=h
        return NetworkStep(a,b,p,v,self.G.T@p,
            h*float(np.sum(a*a/self.Z)),h*float(np.sum(b*b/self.Z)),
            external,before,self.stored_energy)
