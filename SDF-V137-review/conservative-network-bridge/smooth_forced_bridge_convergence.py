"""Same smooth mechanical force across meshes of the existing linear bridge.

No mesh-dependent modal input, response fitting, damping, source projection,
state reset or change to the existing bridge. All circulation modes remain.
Exact-in-time harmonic Duhamel kernels separate time integration from spatial
self-convergence; external work is independently quadrature-integrated.
This does NOT repair the previously unconverged sharp pressure-contrast case,
resolve actual 3-D inlet inertia, or validate SDF/EM/gravity.
"""
import json
from dataclasses import dataclass
import numpy as np
from numpy.polynomial.legendre import leggauss
import distributed_moving_receiver_bridge as bridge


@dataclass(frozen=True)
class Pulse:
    amplitude: float = 1e-4
    duration: float = 1.
    start: float = 0.

    def __post_init__(self):
        for name in ('amplitude','duration','start'):
            value=bridge.base._real(getattr(self,name),name)
            object.__setattr__(self,name,value)
        if self.duration<=0 or self.start<0:raise ValueError('Positive duration and nonnegative start required')

    def force(self,times):
        t=np.asarray(times,dtype=float)
        if not np.isfinite(t).all():raise ValueError('Finite force evaluation times required')
        x=(t-self.start)/self.duration
        inside=(x>0)&(x<1)
        return self.amplitude*np.where(inside,np.sin(np.pi*np.clip(x,0.,1.))**4,0.)


def harmonic_kernel(omega,frequency,time):
    """Rest response to cos(frequency*t), including exact/near resonance and w=0."""
    w=np.asarray(omega,dtype=float);t=np.asarray(time,dtype=float)
    if not np.isfinite(w).all() or np.any(w<0) or not np.isfinite(t).all() or np.any(t<0):
        raise ValueError('Nonnegative finite frequencies and times required')
    nu=bridge.base._real(frequency,'forcing frequency')
    if nu<0:raise ValueError('Nonnegative forcing frequency required')
    plus=(w+nu)*t/2;minus=(w-nu)*t/2
    sp=np.sinc(plus/np.pi);sm=np.sinc(minus/np.pi)
    displacement=.5*t*t*sp*sm
    velocity=.5*t*(np.cos(plus)*sm+np.cos(minus)*sp)
    return displacement,velocity


def _times(times):
    t=np.asarray(times,dtype=float)
    if t.ndim!=1 or len(t)==0 or not np.isfinite(t).all() or np.any(t<0) or np.any(np.diff(t)<=0):
        raise ValueError('A nonempty strictly increasing finite nonnegative time vector is required')
    return t


def prepare(model,initial=None):
    initial=bridge.initial_state(model) if initial is None else bridge.initial_state(
        model,initial['q'],initial['v'],initial['initial_pressures'],initial['clamped'])
    if initial['clamped']:raise ValueError('Mechanical force protocol requires the free two-face system')
    q=bridge._vector(model,initial['q']);v=bridge._vector(model,initial['v'])
    active,lam,modes=bridge._spectral(model,False)
    return {'model':model,'initial':initial,'lam':lam,'omega':np.sqrt(lam),'modes':modes,
            'z0':modes.T@model['M']@q,'v0':modes.T@model['M']@v,
            'constant_load':modes.T@bridge.load(model,initial['initial_pressures']),
            'mechanical_load':modes[0].copy()}


def pulse_kernel(omega,times,pulse):
    """Analytic finite pulse followed by undamped free continuation; no phase reset."""
    t=_times(times)[:,None];w=np.asarray(omega,dtype=float)[None,:]
    local=np.clip(t-pulse.start,0.,pulse.duration)
    displacement=np.zeros(np.broadcast_shapes(local.shape,w.shape));velocity=np.zeros_like(displacement)
    for coefficient,frequency in ((3/8,0.),(-1/2,2*np.pi/pulse.duration),(1/8,4*np.pi/pulse.duration)):
        q,v=harmonic_kernel(w,frequency,local)
        displacement+=coefficient*q;velocity+=coefficient*v
    after=np.maximum(t-pulse.start-pulse.duration,0.)
    angle=w*after;c=np.cos(angle);sinc_t=after*np.sinc(angle/np.pi)
    q=c*displacement+sinc_t*velocity
    v=-w*np.sin(angle)*displacement+c*velocity
    return pulse.amplitude*q,pulse.amplitude*v


def modal_state(prepared,times,pulse):
    t=_times(times);w=prepared['omega'][None,:];tt=t[:,None]
    c=np.cos(w*tt);sinc_t=tt*np.sinc(w*tt/np.pi)
    constant_q,constant_v=harmonic_kernel(w,0.,tt)
    drive_q,drive_v=pulse_kernel(prepared['omega'],t,pulse)
    z=c*prepared['z0']+sinc_t*prepared['v0']+constant_q*prepared['constant_load']+drive_q*prepared['mechanical_load']
    zd=-w*np.sin(w*tt)*prepared['z0']+c*prepared['v0']+constant_v*prepared['constant_load']+drive_v*prepared['mechanical_load']
    zdd=-prepared['lam']*z+prepared['constant_load']+pulse.force(t)[:,None]*prepared['mechanical_load']
    return z,zd,zdd


def mechanical_velocity(prepared,times,pulse):
    return modal_state(prepared,times,pulse)[1]@prepared['modes'][0]


def external_work(prepared,times,pulse,order=8):
    """Integrate F*eta_dot separately from energy, piecewise on requested intervals."""
    t=_times(times)
    if isinstance(order,bool) or not isinstance(order,int) or not 2<=order<=64:raise ValueError('Quadrature order must be integer 2..64')
    x,w=leggauss(order);nodes=[];weights=[];owners=[]
    for i,(left,right) in enumerate(zip(np.r_[0.,t[:-1]],t)):
        a=max(left,pulse.start);b=min(right,pulse.start+pulse.duration)
        if b>a:
            nodes.extend((a+b)/2+(b-a)*x/2);weights.extend((b-a)*w/2);owners.extend([i]*order)
    if not nodes:return np.zeros(len(t))
    nodes=np.asarray(nodes);weights=np.asarray(weights)
    power=pulse.force(nodes)*mechanical_velocity(prepared,nodes,pulse)
    return np.cumsum(np.bincount(owners,weights=weights*power,minlength=len(t)))


def relative_error(value,reference):
    a=np.asarray(value,dtype=float);b=np.asarray(reference,dtype=float)
    if a.shape!=b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('Comparable finite arrays required')
    absolute=float(np.max(abs(a-b)));scale=float(np.max(abs(b)))
    return {'absolute':absolute,'relative':absolute/scale if scale else (0. if absolute==0 else None),'scale':scale}


def wrapped_phase_difference(first,second):
    return float(abs(np.angle(np.exp(1j*(first-second)))))


def phase_readout(prepared,pulse,order=128):
    """Fixed Fourier probe at 2pi/T on [start+T,start+2T], not a fitted mode."""
    if isinstance(order,bool) or not isinstance(order,int) or not 8<=order<=512:raise ValueError('Phase quadrature order must be integer 8..512')
    x,w=leggauss(order);begin=pulse.start+pulse.duration
    t=begin+pulse.duration*(x+1)/2
    z=modal_state(prepared,t,pulse)[0];eta=z@prepared['modes'][0]
    coefficient=np.sum(w*eta*np.exp(-2j*np.pi*(t-begin)/pulse.duration))/2
    amplitude=float(abs(coefficient));scale=float(np.max(abs(eta)))
    valid=amplitude>1e-8*scale if scale else False
    return {'real':float(coefficient.real),'imag':float(coefficient.imag),'amplitude':amplitude,
            'phase':float(np.angle(coefficient)) if valid else None}


def simulate(prepared,times,pulse):
    t=_times(times);model=prepared['model'];initial=prepared['initial'];z,zd,zdd=modal_state(prepared,t,pulse)
    modes=prepared['modes'];q=z@modes.T;v=zd@modes.T;a=zdd@modes.T;force=pulse.force(t)
    p0=bridge._pressures(initial['initial_pressures']);pressures=[];port_pressures=[]
    potential=.5*model['solid_stiffness']*q[:,0]**2;content=np.zeros(len(t))
    max_strain=0.
    for e,line in enumerate(model['lines']):
        p=p0[e]-(q@model['strains'][e].T)*line['bulk_modulus']/line['J']
        pressures.append(p);port_pressures.append((p*line['weights'])@model['inlet_basis'][e])
        potential+=.5*np.sum(line['weights']*line['J']*p*p/line['bulk_modulus'],axis=1)
        content+=np.sum(line['weights']*line['J']*p/line['bulk_modulus'],axis=1)
        max_strain=max(max_strain,float(np.max(abs(p/line['bulk_modulus']))))
    ports=np.column_stack(port_pressures);flows=v@model['injection_map'].T
    energy=.5*np.einsum('ti,ij,tj->t',v,model['M'],v)+potential
    work=external_work(prepared,t,pulse,8);work_refined=external_work(prepared,t,pulse,16)
    initial_energy=bridge.energy(model,initial['q'],initial['v'],p0)
    energy_scale=max(initial_energy,float(np.max(abs(energy-initial_energy))),float(np.max(abs(work_refined))))
    error=float(np.max(abs(energy-initial_energy-work_refined)))
    quadrature_error=float(np.max(abs(work-work_refined)))
    gap_port_zero=a@(model['density']*model['gap_trace'].T@model['gap_potentials']).T
    pressure_offset=ports[:,-1]-gap_port_zero[:,-1]
    gap_ports=gap_port_zero+pressure_offset[:,None]
    gap_wall_pressure=a@(model['density']*model['gap_source']@model['gap_potentials'])+model['gap_wall_flux']*pressure_offset
    port_power=np.sum(ports*flows,axis=1)
    gap_rate=np.einsum('ti,ij,tj->t',v,model['M_gap'],a)
    gap_power=gap_wall_pressure*v[:,0]-np.sum(gap_ports*flows,axis=1)
    fluid_mass_row=model['M'][0].copy();fluid_mass_row[0]-=model['solid_mass']
    fluid_stiffness_row=model['K'][0].copy();fluid_stiffness_row[0]-=model['solid_stiffness']
    fluid_force=-(a@fluid_mass_row+q@fluid_stiffness_row-bridge.load(model,p0)[0])
    mechanics_force=model['solid_mass']*a[:,0]+model['solid_stiffness']*q[:,0]-force
    critical=bridge.base.face_integrals(model['edge'],model['degree'])['critical_squeeze']
    content_expected=sum(p*line['volume']/line['bulk_modulus'] for p,line in zip(p0,model['lines']))
    return {'time':t,'q':q,'v':v,'a':a,'force':force,'eta':q[:,0],'eta_velocity':v[:,0],
            'fluid_force':fluid_force,'port_power':port_power,'half_edge_flux':np.sum(flows[:,:model['n']//2],axis=1),
            'energy':energy,'work':work_refined,'initial_energy':initial_energy,
            'energy_work_relative':error/energy_scale if energy_scale else (0. if error==0 else None),
            'work_refinement_relative':quadrature_error/energy_scale if energy_scale else (0. if quadrature_error==0 else None),
            'pressure_match_absolute':float(np.max(abs(ports-gap_ports))),
            'pressure_scale':float(np.max(abs(ports))),
            'gap_power_identity_absolute':float(np.max(abs(gap_rate-gap_power))),
            'mechanical_force_identity_absolute':float(np.max(abs(fluid_force-mechanics_force))),
            'content_identity_absolute':float(np.max(abs(content-model['net_compression_area']*q[:,0]-content_expected))),
            'relative_squeeze_peak':float(np.max(abs(q[:,0]))/critical),'relative_pressure_peak':max_strain}


OBSERVABLES=('eta','eta_velocity','fluid_force','port_power','half_edge_flux')
SPACE_TOLERANCE=.01
PHASE_TOLERANCE=.01
ENERGY_WORK_TOLERANCE=1e-8


def compare(coarse,fine,coarse_phase,fine_phase):
    if not np.array_equal(coarse['time'],fine['time']):raise ValueError('Same physical observation times required; no phase alignment')
    errors={name:relative_error(coarse[name],fine[name]) for name in OBSERVABLES}
    p1=coarse_phase['phase'];p2=fine_phase['phase']
    phase_error=wrapped_phase_difference(p1,p2) if p1 is not None and p2 is not None else None
    passed=all(item['relative'] is not None and item['relative']<=SPACE_TOLERANCE for item in errors.values())
    passed=passed and phase_error is not None and phase_error<=PHASE_TOLERANCE
    return {'errors':errors,'phase_error':phase_error,'spatial_readouts_pass':bool(passed)}


def study(degree=2):
    """PREDECLARED protocol: no physical/eigenvector/threshold tuning per mesh."""
    pulse=Pulse();times=np.linspace(0.,2.,513);traces=[];phases=[];rows=[];prepared_last=None
    for n in (4,8,16,32):
        model=bridge.build_bridge(n=n,degree=degree);prepared=prepare(model)
        trace=simulate(prepared,times,pulse);phase=phase_readout(prepared,pulse,128)
        phase_refined=phase_readout(prepared,pulse,256)
        phase_refinement=wrapped_phase_difference(phase['phase'],phase_refined['phase']) if phase['phase'] is not None and phase_refined['phase'] is not None else None
        summary={key:trace[key] for key in ('energy_work_relative','work_refinement_relative','pressure_match_absolute',
                 'pressure_scale','gap_power_identity_absolute','mechanical_force_identity_absolute','content_identity_absolute',
                 'relative_squeeze_peak','relative_pressure_peak')}
        summary.update(n=n,size=model['size'],circulation_modes=int(np.sum(prepared['lam']==0)),phase=phase,
                       phase_quadrature_change=phase_refinement,peaks={key:float(np.max(abs(trace[key]))) for key in OBSERVABLES})
        rows.append(summary);traces.append(trace);phases.append(phase);prepared_last=prepared
    comparisons=[dict(coarse_n=n,fine_n=2*n,**compare(traces[i],traces[i+1],phases[i],phases[i+1]))
                 for i,n in enumerate((4,8,16))]
    # More samples check peak observation, NOT time-stepping: propagation above is analytic.
    sampled=simulate(prepared_last,np.linspace(0.,2.,1025),pulse)
    peak_sampling={key:abs(float(np.max(abs(sampled[key])))-rows[-1]['peaks'][key])/float(np.max(abs(sampled[key])))
                   if np.max(abs(sampled[key])) else 0. for key in OBSERVABLES}
    energy_ok=all(row['energy_work_relative'] is not None and row['energy_work_relative']<=ENERGY_WORK_TOLERANCE
                  and row['work_refinement_relative'] is not None and row['work_refinement_relative']<=ENERGY_WORK_TOLERANCE for row in rows)
    phase_ok=all(row['phase_quadrature_change'] is not None and row['phase_quadrature_change']<=1e-8 for row in rows)
    return {'degree':degree,'force_amplitude':pulse.amplitude,'pulse_duration':pulse.duration,'pulse_start':pulse.start,
            'observation_interval':[0.,2.],'observation_count':513,'meshes':[4,8,16,32],
            'space_relative_tolerance':SPACE_TOLERANCE,'phase_tolerance_radians':PHASE_TOLERANCE,
            'energy_work_tolerance':ENERGY_WORK_TOLERANCE,'rows':rows,'comparisons':comparisons,
            'peak_sampling_change_513_to_1025':peak_sampling,
            'protocol_pass':bool(comparisons[-1]['spatial_readouts_pass'] and energy_ok and phase_ok),
            'scope':'Only this prescribed smooth force and time window in the unchanged linear ideal-port reference; sharp initial contrast remains unvalidated.'}


if __name__=='__main__':print(json.dumps({'studies':[study(2),study(3)]},indent=2,allow_nan=False))
