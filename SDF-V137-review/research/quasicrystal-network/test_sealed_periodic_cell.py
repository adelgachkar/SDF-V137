"""Repeated bounded-rate sweeps: cell phase, not state reset, accumulates."""
import unittest
import numpy as np
from scipy.integrate import solve_ivp
from test_forced_content_budget import state,sealed_tents
from test_constrained_delay_energy import geometry,histories
from test_sealed_rotating_force_bound import supplied_modes,unequal_mass_control,quadratic_integral,chirp
from constrained_delay_energy import content_energy
from forced_content_budget import content_center
from sealed_periodic_cell import sealed_periodic_cell,stroboscopic_bounds,resonant_sweep_cell


def cell(a,T=None,turns=(1,1),eta=(0.,0.),D=(0j,0j),err=(0.,0.),P=(.01,.01),mu=None,muerr=None,lo=None,hi=None,R=None,w=None,phi=None):
    ww,pp=supplied_modes(a.geometry);w=ww if w is None else w;phi=pp if phi is None else phi
    if T is None:T=2*np.pi/w[0]
    if R is None:R=np.eye(9)
    n=len(R);z=np.zeros(n)
    return sealed_periodic_cell(a,w,phi,T,turns,eta,D,err,P,z if mu is None else mu,z if muerr is None else muerr,z if lo is None else lo,z if hi is None else hi,R,'nodes')


def sweep(a,F=.0001,curvature=.001):
    w,phi=supplied_modes(a.geometry);T=2*np.pi/w[0];s=resonant_sweep_cell(T,w[0],F,curvature)
    out=cell(a,T,D=[s.integral_center,0.],err=[s.integral_error,0.],P=[s.prefix_cap,0.])
    return out,s


def exact_sweep_integral(s):
    return .5*s.amplitude*(quadratic_integral(s.curvature,s.linear_rate-s.frequency,s.period)+quadratic_integral(s.curvature,s.linear_rate+s.frequency,s.period).conjugate())


def original_cycle_ode(a,T,source,times):
    """Original p/v/q equations with repeated source, retaining each endpoint."""
    t=a.geometry.tangent;times=np.asarray(times);N=int(np.ceil(times[-1]/T));answer=np.zeros((len(times),9));initial=a.physical_state.copy()
    for n in range(N):
        left=n*T;right=min((n+1)*T,float(times[-1]))
        def rhs(s,x):
            src=source(s-left)
            return np.r_[(src[:5]-t.G@x[5:7])/t.C,np.linalg.solve(t.M,t.G.T@x[:5]-t.geometric_tangent@x[7:]+src[5:]),x[5:7]]
        run=solve_ivp(rhs,(left,right),initial,method='DOP853',rtol=2e-10,atol=1e-13,max_step=.2,dense_output=True)
        assert run.success
        mask=(times>=left)&(times<=right);answer[mask]=run.sol(times[mask]).T;initial=run.y[:,-1]
    return answer


def modal(a,x):
    at=content_energy(a.geometry,x[:5],x[5:7],x[7:],[]);w,phi=supplied_modes(a.geometry);M=a.geometry.tangent.M
    return phi.T@M@x[5:7]+1j*w*(phi.T@M@(x[7:]-at.center_state[7:]))


class PeriodicCellTests(unittest.TestCase):
    def test_01_analytic_sweep_disk_contains_independent_fresnel_integral(self):
        a=state(sealed_tents(),zero=True);e,s=sweep(a);D=exact_sweep_integral(s)
        self.assertLessEqual(abs(D-s.integral_center),s.integral_error)
        self.assertEqual(e.modal_status,('secular_growth','compatible_zero_cell'))
        self.assertIsNone(e.global_envelope)

    def test_02_repeated_carrier_has_bounded_rate_and_continuous_force(self):
        a=state(sealed_tents());_,s=sweep(a)
        self.assertAlmostEqual(s.curvature*s.period**2+s.linear_rate*s.period,-2*np.pi,delta=3e-15)
        self.assertAlmostEqual(np.cos(0.),np.cos(-2*np.pi),delta=1e-15)
        rates=s.linear_rate+2*s.curvature*np.linspace(0.,s.period,101)
        self.assertTrue(np.all(rates>=s.phase_rate_lower));self.assertTrue(np.all(rates<=s.phase_rate_upper))
        self.assertLess(s.phase_rate_upper,0.)
        from sealed_weighted_modulation import shifted_chirp_weight
        for n in (1,2,10):
            r=(n+.5)*s.period
            cost=shifted_chirp_weight(s.curvature,s.linear_rate+s.frequency,r)*2*abs(s.curvature)*n*s.period
            self.assertGreater(cost,1.) # Does not enter the finite weighted-tail class of49/50.

    def test_03_repetition_can_exceed_the_unlimited_single_sweep_bound(self):
        a=state(sealed_tents(),zero=True);e,s=sweep(a);D=exact_sweep_integral(s);n=20
        one=chirp(a,[s.curvature],[s.linear_rate],[(s.amplitude,0.)])
        self.assertGreater(abs(n*D),one.envelope.primitive_caps[0])
        self.assertGreater(n*(abs(s.integral_center)-s.integral_error),one.envelope.primitive_caps[0])
        samples=stroboscopic_bounds(e,[0,1,n])
        self.assertTrue(np.all(samples.energy_lower[1:]>0.))
        self.assertLessEqual(samples.energy_lower[-1],.5*abs(n*D)**2)

    def test_04_original_ode_repeats_source_without_resetting_actual_state(self):
        a=state(sealed_tents());e,s=sweep(a);w,phi=supplied_modes(a.geometry);force=a.geometry.tangent.M@phi[:,0]*s.amplitude
        source=lambda tau:np.r_[np.zeros(5),force*np.cos(s.curvature*tau*tau+s.linear_rate*tau)]
        ts=np.arange(6)*s.period;x=original_cycle_ode(a,s.period,source,ts);D=exact_sweep_integral(s);W0=modal(a,a.physical_state)
        for n,z in enumerate(x):np.testing.assert_allclose(modal(a,z),W0+[n*D,0.],atol=3e-12)
        b=stroboscopic_bounds(e,range(6))
        for n,z in enumerate(x):
            E=content_energy(a.geometry,z[:5],z[5:7],z[7:],[]).excess_energy
            self.assertGreaterEqual(E,b.energy_lower[n]-3e-17);self.assertLessEqual(E,b.energy_upper[n]+3e-17)

    def test_05_unit_cycle_multiplier_and_zero_cell_do_not_mean_zero_intracycle_response(self):
        a=state(sealed_tents(),zero=True);w,_=supplied_modes(a.geometry);F=.0001;T=2*np.pi/w[0];P=2*F/w[0]
        e=cell(a,T,P=[P,0.]);self.assertIsNotNone(e.global_envelope)
        source=lambda tau:np.r_[np.zeros(5),F,0.];ts=np.linspace(0.,2*T,401);x=original_cycle_ode(a,T,source,ts)
        self.assertGreater(np.max(np.abs(x[:,7])),.001)
        np.testing.assert_allclose(x[-1],0.,atol=3e-12)
        self.assertTrue(np.all(np.abs(x)<=e.global_envelope.uniform_absolute_cap+3e-12))

    def test_06_detuned_cell_has_all_prefix_not_just_sample_time_bounds(self):
        a=state(sealed_tents(),zero=True);w,_=supplied_modes(a.geometry);T=7.;F=.0001;D=F*(-np.expm1(-1j*w*T))/(1j*w);D[1]=0.
        eta=2*w*T/np.pi;e=cell(a,T,turns=(None,None),eta=eta,D=D,P=[F*T,0.])
        self.assertEqual(e.modal_status,('bounded_detuned','bounded_detuned'))
        x=original_cycle_ode(a,T,lambda tau:np.r_[np.zeros(5),F,0.],np.linspace(0.,20*T,401))
        self.assertTrue(np.all(np.abs(x)<=e.global_envelope.uniform_absolute_cap+3e-12))

    def test_07_small_detuning_is_not_rounded_to_exact_resonance(self):
        a=state(sealed_tents(),zero=True);w,_=supplied_modes(a.geometry);delta=1e-4;T=(2*np.pi+delta)/w[0]
        e=cell(a,T,turns=(None,None),eta=[delta/2,delta/2],D=[.001,0.],P=[.002,0.])
        self.assertEqual(e.modal_status[0],'bounded_detuned')
        s=stroboscopic_bounds(e,[1,10,100000]);self.assertAlmostEqual(abs(s.modal_state_centers[1,0]),.01,delta=1e-8)
        self.assertLessEqual(abs(s.modal_state_centers[-1,0]),e.global_primitive_caps[0])

    def test_08_disk_containing_zero_is_unresolved_not_automatically_stable(self):
        a=state(sealed_tents(),zero=True);e=cell(a,D=[1e-6,0.],err=[2e-6,0.],P=[3e-6,0.])
        self.assertEqual(e.modal_status[0],'unresolved_cell');self.assertIsNone(e.global_envelope)
        b=stroboscopic_bounds(e,[100]);self.assertEqual(b.energy_lower[0],0.);self.assertGreater(b.energy_upper[0],0.)

    def test_09_tiny_nonzero_cell_is_not_thresholded_to_compatible_zero(self):
        e=cell(state(sealed_tents(),zero=True),D=[1e-30,0.],P=[2e-30,0.])
        self.assertEqual(e.modal_status[0],'secular_growth');self.assertIsNone(e.global_envelope)
        self.assertGreater(stroboscopic_bounds(e,[10]).energy_lower[0],0.)

    def test_10_bounded_modal_cycles_can_have_linear_content_center_drift(self):
        a=state(sealed_tents(),zero=True);w,phi=supplied_modes(a.geometry);T=2*np.pi/w[0];gamma=.0002;u=a.geometry.tangent.G@phi[:,0]*gamma
        mu=content_center(a.geometry,u*T);e=cell(a,T,P=[w[0]*gamma*T,0.],mu=mu,lo=np.minimum(mu,0.),hi=np.maximum(mu,0.))
        self.assertEqual(e.modal_status[0],'compatible_zero_cell');self.assertEqual(e.center_status[7],'linear_drift');self.assertIsNone(e.global_envelope)
        self.assertIsNotNone(e.global_excess_energy_cap)
        ts=np.arange(4)*T;x=original_cycle_ode(a,T,lambda tau:np.r_[u,0.,0.],ts);b=stroboscopic_bounds(e,range(4))
        np.testing.assert_allclose(x[:,7],gamma*ts,atol=3e-12)
        np.testing.assert_allclose(x,b.center_lower,atol=3e-12)

    def test_11_center_error_including_zero_is_not_certified_drift_or_no_drift(self):
        a=state(sealed_tents());mu=np.zeros(9);er=np.zeros(9);er[7]=.001
        e=cell(a,mu=mu,muerr=er,lo=-er,hi=er)
        self.assertEqual(e.center_status[7],'unresolved_drift');self.assertIsNone(e.global_envelope)
        b=stroboscopic_bounds(e,[2]);self.assertAlmostEqual(b.center_upper[0,7]-b.center_lower[0,7],.004)

    def test_12_only_declared_center_readouts_enter_the_global_claim(self):
        a=state(sealed_tents(),zero=True);R=np.zeros((1,9));R[0,5]=1.
        e=cell(a,R=R,P=[.001,0.])
        self.assertIsNotNone(e.global_envelope);self.assertEqual(e.global_envelope.uniform_absolute_cap.shape,(1,))

    def test_13_complex_cycle_phase_and_actual_initial_phase_are_preserved(self):
        a=state(sealed_tents());D=np.array([.001j,.0005-.0003j]);e=cell(a,D=D)
        b=stroboscopic_bounds(e,[0,1,4]);W0=modal(a,a.physical_state)
        np.testing.assert_allclose(b.modal_state_centers,W0+np.array([0,1,4])[:,None]*D,atol=3e-18)
        self.assertAlmostEqual(b.energy_lower[0],a.excess_energy,delta=3e-20)

    def test_14_same_cell_error_is_coherent_not_independent_random_noise(self):
        a=state(sealed_tents(),zero=True);e=cell(a,D=[.001,0.],err=[.00001,0.])
        s=stroboscopic_bounds(e,[1,100]);self.assertAlmostEqual(s.modal_error_radii[1,0],.001)
        self.assertAlmostEqual(s.modal_error_radii[1,0],100*s.modal_error_radii[0,0])

    def test_15_mode_sign_and_order_keep_global_envelope_and_energy(self):
        a=state(unequal_mass_control());w,phi=supplied_modes(a.geometry);T=2*np.pi/w[0]
        x=cell(a,T,turns=(1,None),eta=[0.,1.],D=[0.,.001j],P=[.002,.002])
        y=cell(a,T,turns=(None,1),eta=[1.,0.],D=[-.001j,0.],P=[.002,.002],w=w[::-1],phi=phi[:,::-1]@np.diag([-1.,1.]))
        np.testing.assert_allclose(x.global_envelope.uniform_absolute_cap,y.global_envelope.uniform_absolute_cap,atol=3e-17)
        np.testing.assert_allclose(stroboscopic_bounds(x,[1,3]).energy_upper,stroboscopic_bounds(y,[1,3]).energy_upper,atol=3e-18)

    def test_16_mixed_resonant_and_nonresonant_supplied_modes(self):
        a=state(unequal_mass_control());w,_=supplied_modes(a.geometry);e=cell(a,2*np.pi/w[0],turns=(1,None),eta=[0.,1.],D=[.001,0.])
        self.assertEqual(e.modal_status,('secular_growth','bounded_detuned'));self.assertIsNone(e.global_envelope)

    def test_17_zero_cell_contract_preserves_nonzero_actual_center_and_free_energy(self):
        a=state(sealed_tents());e=cell(a,P=[0.,0.]);b=stroboscopic_bounds(e,[0,2,10])
        np.testing.assert_allclose(b.center_lower,np.tile(a.center_state,(3,1)),atol=3e-18)
        np.testing.assert_allclose(b.energy_lower,a.excess_energy,atol=3e-20)
        self.assertIs(e.initial.initial_analysis,a)

    def test_18_invalid_declarations_contracts_and_sample_indices_rejected(self):
        a=state(sealed_tents())
        for turns in ((True,1),(1.,1),(0,1),(2,1),(1,)):
            with self.assertRaises(ValueError):cell(a,turns=turns)
        for eta in ([1.,0.],[-1.,0.],[np.nan,0.]):
            with self.assertRaises(ValueError):cell(a,eta=eta)
        with self.assertRaises(ValueError):cell(a,turns=(None,None),eta=[0.,0.])
        with self.assertRaises(ValueError):cell(a,D=[.01,0.],err=[.001,0.],P=[.01,.01])
        with self.assertRaises(ValueError):cell(a,err=[-1.,0.])
        with self.assertRaises(ValueError):cell(a,mu=np.ones(9))
        w,_=supplied_modes(a.geometry)
        with self.assertRaises(FloatingPointError):resonant_sweep_cell(2*np.pi/w[0],w[0],1e-250,1e-250)
        for indices in ([],[True],[1.],[-1],[2**53+1]):
            with self.assertRaises(ValueError):stroboscopic_bounds(cell(a),indices)

    def test_19_connected_histories_and_frequency_repairs_are_not_admitted(self):
        g=geometry();a=content_energy(g,np.zeros(5),np.zeros(2),np.zeros(2),histories(g,.001,-.001));saved=[h.right.copy() for h in a.histories]
        with self.assertRaises(ValueError):sealed_periodic_cell(a,[1.,1.],np.eye(2),1.,(None,None),[.1,.1],[0.,0.],[0.,0.],[0.,0.],np.zeros(9),np.zeros(9),np.zeros(9),np.zeros(9),np.eye(9),'nodes')
        for h,x in zip(a.histories,saved):np.testing.assert_array_equal(h.right,x)
        self.assertAlmostEqual(a.excess_energy,8e-6,delta=3e-20)
        aa=state(sealed_tents());w,phi=supplied_modes(aa.geometry)
        with self.assertRaises(ValueError):cell(aa,w=w*1.01,phi=phi)

    def test_20_homogeneity_and_readonly_evidence(self):
        a=state(sealed_tents());aa=content_energy(a.geometry,3*a.physical_state[:5],3*a.physical_state[5:7],3*a.physical_state[7:],[])
        x=cell(a,D=[.001,0.],err=[.00001,0.]);y=cell(aa,D=[.003,0.],err=[.00003,0.],P=[.03,.03])
        bx=stroboscopic_bounds(x,[1,3]);by=stroboscopic_bounds(y,[1,3])
        np.testing.assert_allclose(by.energy_lower,9*bx.energy_lower,atol=3e-19)
        np.testing.assert_allclose(by.modal_state_centers,3*bx.modal_state_centers,atol=3e-18)
        for z in (x.cycle_integral_centers,x.cycle_prefix_caps,bx.modal_state_centers,bx.energy_lower):
            with self.assertRaises(ValueError):z.flat[0]=2.


if __name__=='__main__':unittest.main(verbosity=2)
