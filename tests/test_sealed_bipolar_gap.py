"""Fixed detuning versus exact cancellation, near resonance and clock jitter."""
import unittest
from types import SimpleNamespace
import numpy as np
from test_forced_content_budget import state,sealed_tents
from test_constrained_delay_energy import geometry,histories
from test_sealed_rotating_force_bound import supplied_modes,unequal_mass_control
from test_sealed_periodic_cell import cell as periodic,exact_sweep_integral,modal
from test_sealed_bipolar_cell import bipolar,signed_ode
from constrained_delay_energy import content_energy
from forced_content_budget import content_center
from sealed_bipolar_cell import bipolar_stroboscopic_bounds
from sealed_bipolar_gap import sealed_bipolar_gap,gap_stroboscopic_bounds,even_turn_gap


def gap_cell(a,T=None,half=(None,None),eta=(1.9,1.9),D=(0j,0j),err=(0.,0.),P=(.01,.01),mu=None,muerr=None,lo=None,hi=None,E=(0.,0.),elo=None,ehi=None,R=None,w=None,phi=None):
    ww,pp=supplied_modes(a.geometry);w=ww if w is None else w;phi=pp if phi is None else phi
    if T is None:T=(2*np.pi+.2)/w[0]
    if R is None:R=np.eye(9)
    z=np.zeros(len(R))
    return sealed_bipolar_gap(a,w,phi,T,half,eta,D,err,P,z if mu is None else mu,z if muerr is None else muerr,z if lo is None else lo,z if hi is None else hi,E,z if elo is None else elo,z if ehi is None else ehi,R,'nodes')


def detuned_sweep(a,delta=.2,F=.0001,curvature=.001):
    w,_=supplied_modes(a.geometry);T=(2*np.pi+delta)/w[0]
    # Both rotating branches of the baseline F*cos(omega*t), no RWA.
    D0=F*(T/2-np.expm1(-2j*w[0]*T)/(4j*w[0]));error=abs(F*curvature)*T**3/6
    s=SimpleNamespace(period=T,frequency=w[0],amplitude=F,curvature=curvature,linear_rate=-w[0]-curvature*T)
    e=gap_cell(a,T,eta=[even_turn_gap(.25)]*2,D=[D0,0.],err=[error,0.],P=[abs(F)*T,0.])
    return e,s


class BipolarGapTests(unittest.TestCase):
    def test_01_exact_even_half_turns_reproduce_stage52_with_shared_errors_and_mismatch(self):
        a=state(sealed_tents());w,_=supplied_modes(a.geometry);T=2*np.pi/w[0]
        args=dict(D=[.001+.0002j,0.],err=[.0003,0.],E=[.00001,0.])
        old=bipolar(a,T,**args);new=gap_cell(a,T,half=(2,2),eta=(0.,0.),**args)
        np.testing.assert_allclose(old.global_primitive_caps,new.global_primitive_caps,atol=3e-18)
        np.testing.assert_allclose(old.global_envelope.uniform_absolute_cap,new.global_envelope.uniform_absolute_cap,atol=3e-18)
        x=bipolar_stroboscopic_bounds(old,[0,1,2,13,100]);y=gap_stroboscopic_bounds(new,[0,1,2,13,100])
        for key in ('modal_state_centers','modal_error_radii','energy_lower','center_upper'):np.testing.assert_array_equal(getattr(x,key),getattr(y,key))

    def test_02_exact_odd_half_turns_reproduce_stage52_growth_and_uncertainty(self):
        a=state(sealed_tents());w,_=supplied_modes(a.geometry);T=np.pi/w[0];args=dict(D=[.001j,0.],err=[.0002,0.],E=[.00003,0.])
        old=bipolar(a,T,half=(1,1),**args);new=gap_cell(a,T,half=(1,1),eta=(0.,0.),**args)
        self.assertEqual(old.pair_cell.modal_status,new.modal_status)
        x=bipolar_stroboscopic_bounds(old,[0,1,2,13]);y=gap_stroboscopic_bounds(new,[0,1,2,13])
        np.testing.assert_array_equal(x.modal_state_centers,y.modal_state_centers)
        np.testing.assert_array_equal(x.energy_lower,y.energy_lower)
        self.assertIsNone(new.global_envelope)

    def test_03_full_turn_neighborhood_has_no_artificial_pair_period_pole(self):
        a=state(sealed_tents());w,_=supplied_modes(a.geometry);caps=[]
        for delta in (-1e-6,0.,1e-6):
            e=gap_cell(a,(2*np.pi+delta)/w[0],D=[.001,0.],err=[.0001,0.]);caps.append(e.global_primitive_caps[0])
        np.testing.assert_array_equal(caps,np.repeat(.01+2*.0011/1.9,3))

    def test_04_detuned_chirp_disk_includes_independent_fresnel_integral(self):
        a=state(sealed_tents(),zero=True);e,s=detuned_sweep(a);D=exact_sweep_integral(s)
        self.assertLessEqual(abs(D-e.cycle_integral_centers[0]),e.cycle_integral_errors[0])
        self.assertEqual(e.modal_status,('bounded_phase_gap','bounded_phase_gap'))
        self.assertGreater(e.phase_gap_lower[0],1.98)

    def test_05_original_ode_with_nonzero_initial_state_stays_inside_global_envelope(self):
        a=state(sealed_tents());e,s=detuned_sweep(a);ts=np.unique(np.r_[np.linspace(0.,6*s.period,601),np.arange(7)*s.period])
        source=lambda tau:np.r_[np.zeros(5),s.amplitude*np.cos(s.curvature*tau*tau+s.linear_rate*tau),0.]
        x=signed_ode(a,s.period,source,ts)
        self.assertTrue(np.all(np.abs(x)<=e.global_envelope.uniform_absolute_cap+3e-12))
        samples=gap_stroboscopic_bounds(e,range(7))
        for n in range(7):
            actual=modal(a,x[np.searchsorted(ts,n*s.period)])
            self.assertTrue(np.all(abs(actual-samples.modal_state_centers[n])<=samples.modal_error_radii[n]+3e-12))
        self.assertGreater(np.linalg.norm(x[np.searchsorted(ts,2*s.period)]-a.physical_state),1e-6)

    def test_06_detuned_samples_match_fresnel_accumulation_and_original_state_not_a_reset(self):
        a=state(sealed_tents());e,s=detuned_sweep(a);D=exact_sweep_integral(s);n=12;angle=e.initial.frequencies[0]*s.period
        S=sum((-np.exp(-1j*angle))**k for k in range(n));W0=modal(a,a.physical_state)[0]
        expected=np.exp(1j*n*angle)*(W0+S*D);sample=gap_stroboscopic_bounds(e,[n])
        self.assertLessEqual(abs(expected-sample.modal_state_centers[0,0]),sample.modal_error_radii[0,0]+3e-17)
        self.assertGreater(abs(expected-W0),1e-5)

    def test_07_signed_centers_remain_parity_bounded_away_from_exact_half_turns(self):
        a=state(sealed_tents());mu=np.zeros(9);mu[7]=.002;err=np.zeros(9);err[7]=.0002;hi=np.zeros(9);hi[7]=.0022
        e=gap_cell(a,mu=mu,muerr=err,hi=hi);s=gap_stroboscopic_bounds(e,[0,1,2,100])
        np.testing.assert_array_equal(s.center_lower[[0,2,3]],np.tile(a.center_state,(3,1)))
        self.assertAlmostEqual(s.center_lower[1,7]-a.center_state[7],.0018)
        self.assertAlmostEqual(s.center_upper[1,7]-a.center_state[7],.0022)
        self.assertLess(e.pair_center_prefix_lower[7],0.) # Interval correlation is safely enclosed.

    def test_08_analytic_fixed_phase_window_gap_covers_each_declared_constant_reference(self):
        a=state(sealed_tents());w,_=supplied_modes(a.geometry);Delta=.25;eta=even_turn_gap(Delta)
        for delta in (-Delta,-.2,0.,.2,Delta):
            theta=2*np.pi+delta
            # Endpoint float checks may lose an ulp; choose a strictly smaller analytic contract.
            e=gap_cell(a,theta/w[0],eta=[eta*.999]*2)
            self.assertTrue(all(c is not None for c in e.global_primitive_caps))
        self.assertEqual(even_turn_gap(0.),2.)
        self.assertAlmostEqual(eta,2*np.cos(.125))

    def test_09_near_odd_half_turn_is_detuned_not_rounded_into_resonance(self):
        a=state(sealed_tents(),zero=True);w,_=supplied_modes(a.geometry);eps=.001;T=(np.pi+eps)/w[0];F=.0001;z=np.exp(-1j*w[0]*T);D=F*(1-z)/(1j*w[0]);eta=.99*2*np.sin(eps/2)
        e=gap_cell(a,T,eta=[eta]*2,D=[D,0.],P=[F*T,0.]);s=gap_stroboscopic_bounds(e,[10,100,1000,3142,6283])
        self.assertEqual(e.modal_status[0],'bounded_phase_gap')
        self.assertGreater(s.energy_lower[3],1.)
        self.assertLess(s.energy_upper[-1],s.energy_lower[3]/10000)
        self.assertTrue(np.all(s.energy_upper<=e.global_excess_energy_cap+3e-12))

    def test_10_near_resonant_short_prefix_tracks_secular_growth_without_proving_infinite_growth(self):
        a=state(sealed_tents(),zero=True);w,_=supplied_modes(a.geometry);eps=1e-5;T=(np.pi+eps)/w[0];D=.001j
        e=gap_cell(a,T,eta=[np.sin(eps/2)]*2,D=[D,0.]);s=gap_stroboscopic_bounds(e,[1,10,100])
        expected=.5*(np.array([1,10,100])*.001)**2
        np.testing.assert_allclose(s.energy_upper,expected,rtol=1e-6)
        self.assertIsNotNone(e.global_excess_energy_cap)

    def test_11_common_error_uses_geometric_sum_not_n_or_sqrt_n(self):
        a=state(sealed_tents(),zero=True);e=gap_cell(a,D=[.001,0.],err=[.0002,0.]);ns=[1,2,101];s=gap_stroboscopic_bounds(e,ns)
        q=-np.exp(-1j*e.initial.frequencies[0]*e.base_period)
        exact=np.array([abs(sum(q**k for k in range(n)))*.0002 for n in ns])
        np.testing.assert_allclose(s.modal_error_radii[:,0],exact,atol=3e-17)
        self.assertLess(s.modal_error_radii[-1,0],.001)

    def test_12_physical_volume_control_has_moving_center_and_bounded_modal_response(self):
        a=state(sealed_tents(),zero=True);w,phi=supplied_modes(a.geometry);T=(2*np.pi+.2)/w[0];gamma=.0002;u=a.geometry.tangent.G@phi[:,0]*gamma;mu=content_center(a.geometry,u*T)
        D=gamma*np.expm1(-1j*w[0]*T);e=gap_cell(a,T,D=[D,0.],P=[w[0]*gamma*T,0.],mu=mu,lo=np.minimum(mu,0.),hi=np.maximum(mu,0.))
        ts=np.arange(7)*T;x=signed_ode(a,T,lambda tau:np.r_[u,0.,0.],ts);s=gap_stroboscopic_bounds(e,range(7))
        for n,z in enumerate(x):
            np.testing.assert_allclose(modal(a,z),s.modal_state_centers[n],atol=3e-12)
            center=content_energy(a.geometry,z[:5],z[5:7],z[7:],[]).center_state
            np.testing.assert_allclose(center,s.center_lower[n],atol=3e-12)
        self.assertTrue(np.all(np.abs(x)<=e.global_envelope.uniform_absolute_cap+3e-12))

    def test_13_unequal_mass_mixed_exact_and_gap_modes_permute_covariantly(self):
        a=state(unequal_mass_control());w,phi=supplied_modes(a.geometry);T=np.pi/w[0]
        e=gap_cell(a,T,half=(1,None),eta=(0.,.9),D=[0.,.001j]);f=gap_cell(a,T,half=(None,1),eta=(.9,0.),D=[-.001j,0.],w=w[::-1],phi=phi[:,::-1]@np.diag([-1.,1.]))
        np.testing.assert_allclose(e.global_envelope.uniform_absolute_cap,f.global_envelope.uniform_absolute_cap,atol=3e-17)
        np.testing.assert_allclose(gap_stroboscopic_bounds(e,[1,2,13]).energy_upper,gap_stroboscopic_bounds(f,[1,2,13]).energy_upper,atol=3e-17)

    def test_14_additive_residual_budget_and_scoped_signed_readouts_remain_independent(self):
        a=state(sealed_tents());R=np.zeros((2,9));R[0,7]=-2.;R[1,5]=1.
        base=gap_cell(a,R=R,D=[.001,0.]);e=gap_cell(a,R=R,D=[.001,0.],E=[.00001,0.],elo=[-.0003,0.],ehi=[.0004,0.])
        self.assertEqual(e.global_envelope.uniform_absolute_cap.shape,(2,))
        self.assertAlmostEqual(e.global_primitive_caps[0]-base.global_primitive_caps[0],.00001)
        self.assertAlmostEqual(e.global_envelope.center_readout_lower[0]-base.global_envelope.center_readout_lower[0],-.0003)
        self.assertAlmostEqual(e.global_envelope.center_readout_upper[0]-base.global_envelope.center_readout_upper[0],.0004)

    def test_15_positive_gap_each_step_does_not_bound_a_variable_phase_product(self):
        delta=.2;q=np.array([-np.exp(-1j*delta),-np.exp(1j*delta)]);N=2000
        weights=np.r_[1.,np.cumprod(np.tile(q,N))[:-1]];S=np.sum(weights)
        self.assertGreater(np.min(abs(1-q)),1.98)
        self.assertAlmostEqual(abs(S-N*(1-np.exp(-1j*delta))),0.,delta=3e-10)
        self.assertGreater(abs(S),100.)

    def test_16_real_zero_mean_unequal_clock_pair_can_resonate_despite_local_phase_gaps(self):
        a=state(sealed_tents(),zero=True);w,_=supplied_modes(a.geometry);T0=2*np.pi/w[0];delta=.2;Tp=(2*np.pi+delta)/w[0];Tm=(2*np.pi-delta)/w[0];F=.0001;r=Tp/Tm
        D=F*(1+r)*(1-np.exp(-1j*delta))/(1j*w[0]);pair=periodic(a,2*T0,turns=(2,2),D=[D,0.],P=[2*F*Tp,0.])
        self.assertEqual(pair.modal_status[0],'secular_growth')
        self.assertAlmostEqual(F*Tp-r*F*Tm,0.,delta=3e-18)
        self.assertGreater(min(abs(1+np.exp(-1j*w[0]*Tp)),abs(1+np.exp(-1j*w[0]*Tm))),1.98)
        source=lambda t:np.r_[np.zeros(5),F if t%(2*T0)<Tp else -r*F,0.]
        ns=np.arange(5);switches=[2*k*T0+Tp for k in range(4)];ts=np.unique(np.r_[np.arange(9)*T0,switches])
        x=signed_ode(a,T0,lambda tau:np.zeros(7),ts,residual=source,extra_breaks=switches)
        for n in ns:np.testing.assert_allclose(modal(a,x[np.searchsorted(ts,2*n*T0)]),[n*D,0.],rtol=0.,atol=1e-10)

    def test_17_exact_odd_zero_tiny_and_unresolved_disks_are_not_merged(self):
        a=state(sealed_tents(),zero=True);w,_=supplied_modes(a.geometry);T=np.pi/w[0]
        for D,err,status in ((0.,0.,'compatible_zero_cell'),(1e-30,0.,'secular_growth'),(0.,1e-6,'unresolved_cell')):
            e=gap_cell(a,T,half=(1,1),eta=(0.,0.),D=[D,0.],err=[err,0.])
            self.assertEqual(e.modal_status[0],status)

    def test_18_connected_histories_are_not_dropped_for_a_phase_gap_certificate(self):
        g=geometry();a=content_energy(g,np.zeros(5),np.zeros(2),np.zeros(2),histories(g,.001,-.001));saved=[h.right.copy() for h in a.histories]
        with self.assertRaises(ValueError):sealed_bipolar_gap(a,[1.,1.],np.eye(2),1.,(None,None),[1.,1.],[0.,0.],[0.,0.],[0.,0.],np.zeros(9),np.zeros(9),np.zeros(9),np.zeros(9),[0.,0.],np.zeros(9),np.zeros(9),np.eye(9),'nodes')
        for h,z in zip(a.histories,saved):np.testing.assert_array_equal(h.right,z)
        self.assertAlmostEqual(a.excess_energy,8e-6,delta=3e-20)

    def test_19_homogeneity_readonly_and_exact_initial_state_with_future_uncertainty(self):
        a=state(sealed_tents());aa=content_energy(a.geometry,3*a.physical_state[:5],3*a.physical_state[5:7],3*a.physical_state[7:],[])
        x=gap_cell(a,D=[.001,0.],err=[.0001,0.],E=[.00001,0.],elo=-np.ones(9)*.001,ehi=np.ones(9)*.002)
        y=gap_cell(aa,D=[.003,0.],err=[.0003,0.],P=[.03,.03],E=[.00003,0.],elo=-np.ones(9)*.003,ehi=np.ones(9)*.006)
        np.testing.assert_allclose(y.global_envelope.uniform_absolute_cap,3*x.global_envelope.uniform_absolute_cap,atol=3e-17)
        self.assertAlmostEqual(y.global_excess_energy_cap,9*x.global_excess_energy_cap,delta=3e-18)
        s=gap_stroboscopic_bounds(x,[0]);np.testing.assert_array_equal(s.center_lower[0],a.center_state)
        np.testing.assert_array_equal(s.modal_error_radii[0],[0.,0.])
        np.testing.assert_allclose(s.modal_state_centers[0],modal(a,a.physical_state),atol=3e-18)
        for arr in (x.phase_gap_lower,x.cycle_integral_centers,x.pair_center_prefix_lower,s.modal_state_centers):
            with self.assertRaises(ValueError):arr.flat[0]=2.

    def test_20_invalid_gaps_windows_exact_turns_cycles_and_contracts_are_rejected(self):
        a=state(sealed_tents());w,_=supplied_modes(a.geometry)
        for eta in ((0.,1.),(-1.,1.),(2.1,1.),(2.,2.),(True,1.)):
            with self.assertRaises(ValueError):gap_cell(a,eta=eta)
        for h in ((True,2),(2.,2),(-1,2),(2,)):
            with self.assertRaises(ValueError):gap_cell(a,half=h,eta=(0.,0.))
        with self.assertRaises(ValueError):gap_cell(a,half=(2,2),eta=(0.,0.))
        with self.assertRaises(ValueError):gap_cell(a,2*np.pi/w[0],half=(2,2),eta=(1.,1.))
        for Delta in (-.1,np.pi,np.inf,True,[.1,.2]):
            with self.assertRaises(ValueError):even_turn_gap(Delta)
        for ns in ([],[True],[1.],[-1],[2**53+1]):
            with self.assertRaises(ValueError):gap_stroboscopic_bounds(gap_cell(a),ns)
        with self.assertRaises(ValueError):gap_cell(a,D=[.1,0.])
        with self.assertRaises(ValueError):gap_cell(a,E=[-.1,0.])
        with self.assertRaises(ValueError):gap_cell(a,elo=np.ones(9))


if __name__=='__main__':unittest.main(verbosity=2)
