"""Intrinsic paired-face compliance: known static reference and causal dynamics.

This adds diagnostics, NOT a capacitor, damping, a phase law or a mesh extension.
The unchanged connected reference has one assumed paired-face coordinate eta.
The incompressible gap stores no compressive energy; only the two compressible
receivers enter the static fluid capacitance. All circulation modes are kept.
"""
import json
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg import solve
import receiver_axial_refinement as refined

pulse=refined.pulse
bridge=refined.bridge
volume=bridge.carrier.volume


def allocation_plan(gap_n=32,receiver_n=64,port_n=32,memory_budget=512*1024**2):
    old=refined.allocation_plan(gap_n,receiver_n,port_n,memory_budget)
    n=old['coordinates'];s=n+old['circulation_modes']
    extra=8*(6*s*s+6*n*n+4*128*n)
    estimate=old['working_set_policy_bytes']+extra
    if estimate>memory_budget:
        raise ValueError('Compliance diagnostic working-set policy exceeds budget before assembly')
    return dict(old,diagnostic_workspace_bytes=extra,working_set_policy_bytes=estimate,
                note='Conservative planning heuristic, not an OS-enforced or Windows memory guarantee.')


def build_reference(gap_n=32,receiver_n=64,port_n=32,**kwargs):
    budget=kwargs.get('memory_budget',512*1024**2)
    plan=allocation_plan(gap_n,receiver_n,port_n,budget)
    model=refined.build_refined_receiver(gap_n,receiver_n,port_n,**kwargs)
    model['compliance_allocation']=plan
    return model


def static_reference(model,quadrature_order=32):
    """Continuum variational minimum within the declared slender frozen geometry.

    C_r=sum(V_e/B_e), p=H*eta/C_r, K_eff=K_s+H^2/C_r.
    Receiver Z fields can realize uniform p with sealed bases and opposite tips;
    distributed port volumes sum to H_g*eta. No compressibility is assigned to
    the gap and no source mean or physical pressure mean is subtracted.
    """
    b=volume.volume_budget(model['edge'],model['degree'],model['closure_fraction'],
        [line['area'] for line in model['lines']],quadrature_order)
    cr=sum(v/line['bulk_modulus'] for v,line in zip(b['receiver_volumes'],model['lines']))
    h=b['net_compression_area'];ks=model['solid_stiffness'];kf=h*h/cr;ke=ks+kf
    return dict(receiver_volume_compliance=float(cr),net_compression_area=float(h),
        intrinsic_pair_stiffness=float(ks),fluid_stiffness=float(kf),effective_stiffness=float(ke),
        displacement_per_generalized_force=float(1/ke),pressure_per_eta=float(h/cr),
        pressure_equivalent_volume_compliance=float(h*h/ke),
        face_only_volume_compliance=float(h*h/ks),quadrature_order=quadrature_order,
        pressure_equivalence='Defined work-dual variables P=F/H and V=H*eta, not an electrical voltage or a new pressure drive.')


def static_shape(model):
    """Minimum-energy shape eta=1; normalization is NOT a finite closure.

    The circulation gauge only selects a static representative. It does not
    remove circulating velocities from the dynamic state space.
    """
    k=model['K'];loops=model['loop_basis'][1:];n=len(k)-1;m=loops.shape[1]
    saddle=np.zeros((n+m,n+m));saddle[:n,:n]=k[1:,1:]
    saddle[:n,n:]=loops;saddle[n:,:n]=loops.T
    rhs=np.r_[-k[1:,0],np.zeros(m)]
    answer=solve(saddle,rhs,assume_a='sym')
    shape=np.r_[1.,answer[:n]];effective=float(shape@k@shape)
    pressure=[]
    for line,strain in zip(model['lines'],model['strains']):
        pressure.append(-line['bulk_modulus']*(strain@shape)/line['J'])
    expected=static_reference(model)
    pstar=expected['pressure_per_eta'];storage=0.;excess=0.
    for line,p in zip(model['lines'],pressure):
        w=line['weights']*line['J']/line['bulk_modulus']
        storage+=.5*float(w@(p*p));excess+=float(w@((p-pstar)**2))
    residual=k@shape;residual[0]-=effective
    return dict(shape=shape,pressures=pressure,effective_stiffness=effective,
        compliance=1/effective,force_residual_absolute=float(np.max(abs(residual))),
        receiver_energy=storage,pressure_nonuniformity_energy_twice=excess,
        known_reference=expected,stiffness_excess=effective-expected['effective_stiffness'],
        identity_residual_absolute=abs(effective-expected['effective_stiffness']-excess),
        stiffness_relative_error=(effective-expected['effective_stiffness'])/expected['effective_stiffness'])


def energy_split(model,q,velocity):
    """Exact mean-compression/fluctuation split at zero initial pressure content.

    Underlying identity: sum int(J*p/B)=H*eta. No acoustic fluctuation or
    circulating kinetic energy is removed by identifying a static capacitance.
    """
    q=bridge._vector(model,q);v=bridge._vector(model,velocity)
    reference=static_reference(model);mean=reference['pressure_per_eta']*q[0]
    fluctuation=0.;content=0.
    for line,strain in zip(model['lines'],model['strains']):
        pressure=-line['bulk_modulus']*(strain@q)/line['J']
        weights=line['weights']*line['J']/line['bulk_modulus']
        fluctuation+=.5*float(weights@((pressure-mean)**2))
        content+=float(weights@pressure)
    kinetic=.5*float(v@model['M']@v)
    quasistatic=.5*reference['effective_stiffness']*q[0]**2
    total=bridge.energy(model,q,v)
    return dict(kinetic=kinetic,quasistatic_pair_and_mean_compression=quasistatic,
        acoustic_pressure_fluctuation=fluctuation,total=total,
        reconstruction_residual=total-kinetic-quasistatic-fluctuation,
        content_residual=content-reference['net_compression_area']*q[0])


def prepare_response(model):
    prepared=pulse.prepare(model)
    b=prepared['mechanical_load'];zero=prepared['lam']==0
    # A force on eta is compatible with the EXACT geometric circulation kernel.
    if np.max(abs(model['loop_basis'][0]))!=0:
        raise ValueError('Face force is not orthogonal to the declared circulation kernel')
    if np.linalg.norm(b[zero])>1e-9*max(1.,np.linalg.norm(b)):
        raise RuntimeError('Spurious force participation in circulation modes')
    return prepared


def _frequencies(omega):
    a=np.asarray(omega,dtype=float)
    if a.ndim!=1 or not len(a) or not np.isfinite(a).all() or np.any(a<0):
        raise ValueError('Nonempty finite nonnegative frequency vector required')
    return a


def frequency_response(prepared,omega,pole_tolerance=1e-9):
    """Undamped particular response eta/F; no i*epsilon or hidden damping.

    The scalar force-to-eta transfer uses the PROVEN zero coupling to the
    circulation kernel, not roundoff-sized numerical coefficients divided by
    omega^2. This changes no state, mode or circulating velocity. At zero
    frequency select the static quotient representative. This is not an
    attracting steady state or the total response after startup.
    """
    w=_frequencies(omega)
    if isinstance(pole_tolerance,bool) or not np.isfinite(pole_tolerance) or not 0<pole_tolerance<1:
        raise ValueError('Pole tolerance must lie strictly between zero and one')
    lam=prepared['lam'];b=prepared['mechanical_load'];positive=lam>0;values=[];distances=[]
    for frequency in w:
        if frequency==0:
            values.append(float(np.sum(b[positive]**2/lam[positive])));distances.append(1.)
        else:
            den=lam[positive]-frequency**2
            distance=float(np.min(abs(den)/(lam[positive]+frequency**2)))
            if distance<=pole_tolerance:
                raise ValueError('At or too close to an undamped pole; no regularization')
            # e_eta^T N = 0 is exact geometry, NOT a modal threshold or filter.
            values.append(float(np.sum(b[positive]**2/den)));distances.append(distance)
    return dict(omega=w,displacement_per_force=np.asarray(values),pole_distance=np.asarray(distances))


def causal_kernel(prepared,times):
    """Rest causal displacement Green function and its first two derivatives.

    Blocked evaluation, including sin(w*t)/w -> t for EVERY zero mode. Neither
    the carrier state nor the phase is restarted between observation blocks.
    """
    t=np.asarray(times,dtype=float)
    if t.ndim!=1 or not len(t) or not np.isfinite(t).all() or np.any(t<0):
        raise ValueError('Nonempty finite nonnegative lag vector required')
    omega=prepared['omega'];b2=prepared['mechanical_load']**2;h=[];hd=[];hdd=[]
    for begin in range(0,len(t),128):
        tt=t[begin:begin+128,None];angle=tt*omega
        h.append((tt*np.sinc(angle/np.pi))@b2)
        hd.append(np.cos(angle)@b2)
        hdd.append((-np.sin(angle)*omega)@b2)
    return dict(time=t,displacement_kernel=np.concatenate(h),
        velocity_kernel=np.concatenate(hd),acceleration_kernel=np.concatenate(hdd))


def convolution_response(prepared,times,force,panels=64,order=16):
    """Independent quadrature of Green kernel against the UNCHANGED sin^4 pulse."""
    t=pulse._times(times)
    for value,name,allowed in ((panels,'panels',range(1,257)),(order,'order',range(2,33))):
        if isinstance(value,bool) or not isinstance(value,int) or value not in allowed:
            raise ValueError('Invalid convolution '+name)
    x,w=leggauss(order);out=[]
    for target in t:
        end=min(target,force.start+force.duration)
        if end<=force.start:out.append(0.);continue
        cuts=np.linspace(force.start,end,panels+1)
        s=((cuts[:-1,None]+cuts[1:,None])/2+(cuts[1:,None]-cuts[:-1,None])*x/2).ravel()
        weights=((cuts[1:,None]-cuts[:-1,None])*w/2).ravel()
        h=causal_kernel(prepared,target-s)['displacement_kernel']
        out.append(float(weights@(h*force.force(s))))
    return np.asarray(out)


def impulse_state(prepared,times,impulse=1e-8):
    """Green-function check with explicitly specified initial momentum, not cycle drive."""
    t=pulse._times(times);j=bridge.base._real(impulse,'impulse');omega=prepared['omega']
    b=prepared['mechanical_load'];modes=prepared['modes'];q=[];v=[]
    for begin in range(0,len(t),128):
        tt=t[begin:begin+128,None];angle=tt*omega
        q.append((j*tt*np.sinc(angle/np.pi)*b)@modes.T)
        v.append((j*np.cos(angle)*b)@modes.T)
    return np.concatenate(q),np.concatenate(v)


def study(degree=2):
    rows=[];finest=None;prepared=None
    for nr in (8,16,32,64):
        model=build_reference(32,nr,8,degree=degree)
        static=static_shape(model);coarse_ref=static_reference(model,16)
        rows.append(dict(gap_n=32,port_n=8,receiver_n=nr,coordinates=model['size'],
            stiffness=static['effective_stiffness'],relative_error=static['stiffness_relative_error'],
            exact_pressure=static['known_reference']['pressure_per_eta'],
            nonuniform_pressure_energy_twice=static['pressure_nonuniformity_energy_twice'],
            stiffness_excess=static['stiffness_excess'],
            identity_residual_absolute=static['identity_residual_absolute'],
            static_force_residual_absolute=static['force_residual_absolute'],
            reference_quadrature_change=abs(coarse_ref['effective_stiffness']-static['known_reference']['effective_stiffness'])))
    # Dynamics use EXACTLY the previous finest (gap32, receiver64, ports32) geometry.
    finest=build_reference(32,64,32,degree=degree)
    full_static=static_shape(finest)
    prepared=prepare_response(finest);lam=prepared['lam'];b=prepared['mechanical_load'];pos=lam>0
    compliance_weights=b[pos]**2/lam[pos]
    # Identification for reporting ONLY, never for response evaluation or modal filtering.
    visible=np.flatnonzero(compliance_weights>1e-8*np.sum(compliance_weights))
    selected=int(visible[0]);pole=float(np.sqrt(lam[pos][selected]));maximum=float(prepared['omega'].max())
    frequencies=np.asarray([0.,.5*pole,.9*pole,.99*pole,1.01*pole,1.1*pole,1000*maximum])
    response=frequency_response(prepared,frequencies)
    direct=[];unit=np.eye(finest['size'])[0]
    for frequency in frequencies[1:]:
        direct.append(float(solve(finest['K']-frequency**2*finest['M'],unit,assume_a='sym')[0]))
    target=np.array([0.,.2,.7,1.,1.4,2.]);force=pulse.Pulse()
    conv=convolution_response(prepared,target,force,64,16)
    conv_check=convolution_response(prepared,target,force,128,16)
    analytic=pulse.modal_state(prepared,target,force)[0]@b
    scale=float(np.max(abs(analytic)))
    times=np.linspace(0,2,129);q,v=impulse_state(prepared,times)
    energies=np.array([bridge.energy(finest,x,y) for x,y in zip(q,v)])
    initial_energy=.5e-16*float(unit@solve(finest['M'],unit,assume_a='pos'))
    return dict(degree=degree,static_rows=rows,reference=static_reference(finest),
        dynamic_grids=dict(gap_n=32,receiver_n=64,port_n=32),
        static_port_8_to_32_relative=abs(full_static['effective_stiffness']-rows[-1]['stiffness'])/full_static['effective_stiffness'],
        static_orders=[float(np.log2(rows[i]['stiffness_excess']/rows[i+1]['stiffness_excess']))
                       for i in range(len(rows)-1)],
        face_participating_pole=pole,maximum_frequency=maximum,
        pole_identification_relative_weight_threshold=1e-8,
        pole_identification_is_not_a_modal_filter=True,
        harmonic_samples=[dict(omega=float(w),ratio_to_pole=float(w/pole),
            compliance=float(h),ratio_to_static=float(h/response['displacement_per_force'][0]))
            for w,h in zip(frequencies,response['displacement_per_force'])],
        direct_frequency_relative_error=float(np.max(abs(np.asarray(direct)-response['displacement_per_force'][1:]))/
                                            np.max(abs(response['displacement_per_force'][1:]))),
        high_frequency_effective_inverse_mass=float(np.sum(b*b)),
        high_frequency_asymptotic_ratio=float(-frequencies[-1]**2*response['displacement_per_force'][-1]/np.sum(b*b)),
        convolution_to_analytic_relative=float(np.max(abs(conv-analytic))/scale),
        convolution_refinement_relative=float(np.max(abs(conv-conv_check))/scale),
        impulse_energy_relative=float(np.max(abs(energies-initial_energy))/initial_energy),
        circulation_modes=int(np.sum(~pos)),positive_modes=int(np.sum(pos)),
        allocation=finest['compliance_allocation'],
        physical_subject_phase_law_derived=False,
        old_transient_one_percent_criterion_reclassified=False,
        full_joint_convergence_demonstrated=False,optical_stage64_started=False,
        scope='Known STATIC continuum minimum in the declared linear geometry; finite-space dynamic Green function, not physical SDF validation.')


if __name__=='__main__':
    print(json.dumps(dict(studies=[study(2),study(3)]),indent=2,allow_nan=False))
