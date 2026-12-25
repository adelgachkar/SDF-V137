"""Whole-source sign pairing: selective cancellation, shifted resonance."""
import unittest
import numpy as np
from scipy.integrate import solve_ivp
from test_forced_content_budget import state,sealed_tents
from test_constrained_delay_energy import geometry,histories
from test_sealed_rotating_force_bound import supplied_modes,unequal_mass_control
from test_sealed_periodic_cell import sweep,exact_sweep_integral,modal
from constrained_delay_energy import content_energy
from forced_content_budget import content_center
from sealed_bipolar_cell import sealed_bipolar_cell,bipolar_stroboscopic_bounds


def bipolar(a,T=None,half=(2,2),D=(0j,0j),err=(0.,0.),P=(.01,.01),mu=None,muerr=None,lo=None,hi=None,E=(0.,0.),elo=None,ehi=None,R=None,w=None,phi=None):
    ww,pp=supplied_modes(a.geometry);w=ww if w is None else w;phi=pp if phi is None else phi
    if T is None:T=2*np.pi/w[0]
    if R is None:R=np.eye(9)
    z=np.zeros(len(R))
    return sealed_bipolar_cell(a,w,phi,T,half,D,err,P,z if mu is None else mu,z if muerr is None else muerr,z if lo is None else lo,z if hi is None else hi,E,z if elo is None else elo,z if ehi is None else ehi,R,'nodes')


def signed_ode(a,T,base_source,times,residual=None,extra_breaks=()):
    """Original p/v/q ODE; split SOURCE changes, retain physical state."""
    t=a.geometry.tangent;times=np.asarray(times);end=float(times[-1]);N=int(np.ceil(end/T));breaks=sorted({0.,end,*(n*T for n in range(1,N) if n*T<end),*(r for r in extra_breaks if 0<r<end)})
    initial=a.physical_state.copy();answer=np.zeros((len(times),9))
    for left,right in zip(breaks[:-1],breaks[1:]):
        n=int(np.floor((left+right)/(2*T)))
        def rhs(s,x):
            src=(-1.)**n*base_source(s-n*T)
            if residual is not None:src=src+residual(s)
            return np.r_[(src[:5]-t.G@x[5:7])/t.C,np.linalg.solve(t.M,t.G.T@x[:5]-t.geometric_tangent@x[7:]+src[5:]),x[5:7]]
        run=solve_ivp(rhs,(left,right),initial,method='DOP853',rtol=2e-10,atol=1e-13,max_step=.2,dense_output=True)
        assert run.success
        mask=(times>=left)&(times<=right);answer[mask]=run.sol(times[mask]).T;initial=run.y[:,-1]
    return answer


def sweep_pair(a):
    old,s=sweep(a);new=bipolar(a,s.period,D=[s.integral_center,0.],err=[s.integral_error,0.],P=[s.prefix_cap,0.])
    return old,new,s


class BipolarCellTests(unittest.TestCase):
    def test_01_matching_sign_pair_cancels_resonant_full_turn_cell_even_with_shared_error(self):
        a=state(sealed_tents(),zero=True);old,new,s=sweep_pair(a)
        self.assertEqual(old.modal_status[0],'secular_growth')
        self.assertEqual(new.pair_cell.modal_status[0],'compatible_zero_cell')
        np.testing.assert_array_equal(new.pair_cell.cycle_integral_centers,[0.,0.])
        np.testing.assert_array_equal(new.pair_cell.cycle_integral_errors,[0.,0.])
        self.assertIsNotNone(new.global_envelope)

    def test_02_original_ode_pair_cancels_at_even_boundaries_not_between_them(self):
        a=state(sealed_tents(),zero=True);_,e,s=sweep_pair(a);ts=np.unique(np.r_[np.linspace(0.,6*s.period,601),np.arange(7)*s.period]);F=np.array([s.amplitude,0.])
        source=lambda tau:np.r_[np.zeros(5),F*np.cos(s.curvature*tau*tau+s.linear_rate*tau)]
        x=signed_ode(a,s.period,source,ts)
        self.assertTrue(np.all(np.abs(x)<=e.global_envelope.uniform_absolute_cap+3e-12))
        for n in (0,2,4,6):np.testing.assert_allclose(x[np.searchsorted(ts,n*s.period)],0.,atol=3e-12)
        self.assertGreater(np.max(np.abs(x[:,5])),1e-4)

    def test_03_actual_nonzero_initial_state_energy_and_phase_survive_pairing(self):
        a=state(sealed_tents());_,e,_=sweep_pair(a);b=bipolar_stroboscopic_bounds(e,[0,1,2,3,20]);W0=modal(a,a.physical_state)
        for i in (0,2,4):
            np.testing.assert_allclose(b.modal_state_centers[i],W0,atol=3e-18)
            np.testing.assert_array_equal(b.modal_error_radii[i],[0.,0.])
            self.assertAlmostEqual(b.energy_lower[i],a.excess_energy,delta=3e-20)
        self.assertIs(e.pair_cell.initial.initial_analysis,a)

    def test_04_zero_mean_bipolar_half_period_square_force_is_resonant(self):
        a=state(sealed_tents(),zero=True);w,_=supplied_modes(a.geometry);T=np.pi/w[0];F=.0001;D=-2j*F/w[0]
        e=bipolar(a,T,half=(1,1),D=[D,0.],P=[F*T,0.]);self.assertEqual(e.pair_cell.modal_status[0],'secular_growth')
        ts=np.arange(11)*T;x=signed_ode(a,T,lambda tau:np.r_[np.zeros(5),F,0.],ts);n=np.arange(11)
        np.testing.assert_allclose(x[:,7],(-1.)**(n+1)*2*n*F/w[0]**2,atol=3e-11)
        np.testing.assert_allclose(x[:,5],0.,atol=3e-12)
        b=bipolar_stroboscopic_bounds(e,range(11))
        for i,z in enumerate(x):self.assertAlmostEqual(content_energy(a.geometry,z[:5],z[5:7],z[7:],[]).excess_energy,b.energy_lower[i],delta=3e-14)
        self.assertGreater(b.energy_lower[-1],0.) # The prescribed (+F,-F) pair has zero mean force.

    def test_05_odd_half_turn_retains_cell_uncertainty_instead_of_cancelling_it(self):
        a=state(sealed_tents(),zero=True);w,_=supplied_modes(a.geometry);e=bipolar(a,np.pi/w[0],half=(1,1),D=[.001,0.],err=[.0001,0.])
        self.assertAlmostEqual(e.pair_cell.cycle_integral_centers[0],.002)
        self.assertAlmostEqual(e.pair_cell.cycle_integral_errors[0],.0002)
        self.assertIsNone(e.global_envelope)

    def test_06_full_source_pairing_removes_unsigned_center_drift(self):
        a=state(sealed_tents(),zero=True);w,phi=supplied_modes(a.geometry);T=2*np.pi/w[0];gamma=.0002;u=a.geometry.tangent.G@phi[:,0]*gamma;mu=content_center(a.geometry,u*T)
        e=bipolar(a,T,P=[w[0]*gamma*T,0.],mu=mu,lo=np.minimum(mu,0.),hi=np.maximum(mu,0.))
        b=bipolar_stroboscopic_bounds(e,range(7));ts=np.arange(7)*T;x=signed_ode(a,T,lambda tau:np.r_[u,0.,0.],ts)
        np.testing.assert_allclose(x[:,7],(np.arange(7)%2)*gamma*T,atol=3e-12)
        np.testing.assert_allclose(x,b.center_lower,atol=3e-12)
        self.assertEqual(e.pair_cell.center_status[7],'zero_drift')

    def test_07_signed_center_intervals_cancel_shared_unknown_increment_at_pairs(self):
        a=state(sealed_tents());mu=np.zeros(9);er=np.zeros(9);mu[7]=.002;er[7]=.0002;lo=np.zeros(9);hi=np.zeros(9);hi[7]=.0022
        e=bipolar(a,mu=mu,muerr=er,lo=lo,hi=hi);b=bipolar_stroboscopic_bounds(e,[1,2])
        self.assertAlmostEqual(b.center_upper[0,7]-b.center_lower[0,7],.0004)
        self.assertEqual(b.center_upper[1,7],a.center_state[7]);self.assertEqual(b.center_lower[1,7],a.center_state[7])
        self.assertLessEqual(e.pair_cell.center_prefix_lower[7],0.)

    def test_08_shared_cell_error_does_not_turn_into_independent_pair_error(self):
        e=bipolar(state(sealed_tents(),zero=True),D=[.001,0.],err=[.001,0.])
        b=bipolar_stroboscopic_bounds(e,[1,2,101,102])
        np.testing.assert_array_equal(b.modal_error_radii[:,0],[.001,0.,.001,0.])
        self.assertIsNotNone(e.global_excess_energy_cap)

    def test_09_finite_actual_pulse_mismatch_fits_an_independent_all_prefix_budget(self):
        a=state(sealed_tents(),zero=True);_,base,s=sweep_pair(a);E=.00001;e=bipolar(a,s.period,D=[s.integral_center,0.],err=[s.integral_error,0.],P=[s.prefix_cap,0.],E=[E,0.])
        ts=np.unique(np.r_[np.linspace(0.,4*s.period,401),np.arange(5)*s.period]);F=np.array([s.amplitude,0.]);source=lambda tau:np.r_[np.zeros(5),F*np.cos(s.curvature*tau*tau+s.linear_rate*tau)]
        residual=lambda t:np.r_[np.zeros(5),E if t<1. else 0.,0.]
        x=signed_ode(a,s.period,source,ts,residual,extra_breaks=[1.])
        self.assertTrue(np.all(np.abs(x)<=e.global_envelope.uniform_absolute_cap+3e-12))
        self.assertAlmostEqual(e.global_primitive_caps[0]-base.global_primitive_caps[0],E,delta=3e-18)
        self.assertLessEqual(abs(modal(a,x[-1])[0]),E+3e-12)

    def test_10_arbitrarily_small_persistent_bias_is_not_a_finite_all_future_budget(self):
        a=state(sealed_tents(),zero=True);_,e,s=sweep_pair(a);D=exact_sweep_integral(s);eps=.001;n=10000
        # Coefficients (+1+eps,-1+eps) leave 2eps of the SAME source per pair.
        actual_rotating=n*eps*D
        self.assertGreater(abs(actual_rotating),e.global_primitive_caps[0])
        self.assertGreater(abs(2*eps*D),0.)

    def test_11_center_mismatch_budget_is_not_inferred_from_modal_budget(self):
        a=state(sealed_tents());lo=np.zeros(9);hi=np.zeros(9);lo[7]=-.0003;hi[7]=.0004
        base=bipolar(a);e=bipolar(a,elo=lo,ehi=hi)
        self.assertEqual(e.global_excess_energy_cap,base.global_excess_energy_cap)
        self.assertAlmostEqual(e.global_envelope.center_readout_lower[7]-base.global_envelope.center_readout_lower[7],-.0003)
        self.assertAlmostEqual(e.global_envelope.center_readout_upper[7]-base.global_envelope.center_readout_upper[7],.0004)

    def test_12_finite_residual_cannot_remove_genuine_asymptotic_growth(self):
        a=state(sealed_tents(),zero=True);w,_=supplied_modes(a.geometry);e=bipolar(a,np.pi/w[0],half=(1,1),D=[.001,0.],err=[.0001,0.],E=[.1,0.])
        b=bipolar_stroboscopic_bounds(e,[1,1000])
        self.assertEqual(b.energy_lower[0],0.);self.assertGreater(b.energy_lower[1],0.)
        self.assertAlmostEqual(b.modal_error_radii[1,0],.2)

    def test_13_zero_cell_still_retains_free_half_turn_phase(self):
        a=state(sealed_tents());w,_=supplied_modes(a.geometry);e=bipolar(a,np.pi/w[0],half=(1,1),P=[0.,0.]);b=bipolar_stroboscopic_bounds(e,[0,1,2])
        W=modal(a,a.physical_state)
        np.testing.assert_allclose(b.modal_state_centers,[W,-W,W],atol=3e-18)
        np.testing.assert_allclose(b.energy_lower,a.excess_energy,atol=3e-20)

    def test_14_tiny_nonzero_and_unresolved_odd_cells_remain_distinct(self):
        a=state(sealed_tents(),zero=True);w,_=supplied_modes(a.geometry);T=np.pi/w[0]
        x=bipolar(a,T,half=(1,1),D=[1e-30,0.],P=[2e-30,0.]);y=bipolar(a,T,half=(1,1),D=[0.,0.],err=[1e-6,0.])
        self.assertEqual(x.pair_cell.modal_status[0],'secular_growth')
        self.assertEqual(y.pair_cell.modal_status[0],'unresolved_cell')

    def test_15_unequal_mass_and_mode_permutation_preserve_phase_selective_bounds(self):
        a=state(unequal_mass_control());w,phi=supplied_modes(a.geometry);T=3*np.pi/w[0]
        x=bipolar(a,T,half=(3,2),D=[0.,.001j]);y=bipolar(a,T,half=(2,3),D=[-.001j,0.],w=w[::-1],phi=phi[:,::-1]@np.diag([-1.,1.]))
        self.assertIsNotNone(x.global_envelope)
        np.testing.assert_allclose(x.global_envelope.uniform_absolute_cap,y.global_envelope.uniform_absolute_cap,atol=3e-17)
        np.testing.assert_allclose(bipolar_stroboscopic_bounds(x,[1,2,3]).energy_upper,bipolar_stroboscopic_bounds(y,[1,2,3]).energy_upper,atol=3e-18)

    def test_16_only_declared_signed_readouts_are_certified(self):
        a=state(sealed_tents());R=np.zeros((2,9));R[0,7]=-2.;R[1,5]=1.
        e=bipolar(a,R=R,mu=[-.001,0.],lo=[-.001,0.],hi=[0.,0.])
        self.assertEqual(e.global_envelope.uniform_absolute_cap.shape,(2,))
        b=bipolar_stroboscopic_bounds(e,[0,2]);np.testing.assert_allclose(b.center_lower,np.tile(R@a.center_state,(2,1)),atol=3e-18)

    def test_17_invalid_half_turns_and_future_contracts_are_rejected(self):
        a=state(sealed_tents())
        for h in ((True,2),(2.,2),(0,2),(-1,2),(2,)):
            with self.assertRaises(ValueError):bipolar(a,half=h)
        with self.assertRaises(ValueError):bipolar(a,T=7.)
        for E in ([-1.,0.],[np.inf,0.],[True,0.]):
            with self.assertRaises(ValueError):bipolar(a,E=E)
        with self.assertRaises(ValueError):bipolar(a,elo=np.ones(9))
        with self.assertRaises(ValueError):bipolar(a,D=[.1,0.],P=[.01,0.])
        for ns in ([],[True],[1.],[-1],[2**53+1]):
            with self.assertRaises(ValueError):bipolar_stroboscopic_bounds(bipolar(a),ns)

    def test_18_connected_wave_history_cannot_be_cleared_for_pairing(self):
        g=geometry();a=content_energy(g,np.zeros(5),np.zeros(2),np.zeros(2),histories(g,.001,-.001));saved=[h.right.copy() for h in a.histories]
        with self.assertRaises(ValueError):sealed_bipolar_cell(a,[1.,1.],np.eye(2),1.,(2,2),[0.,0.],[0.,0.],[0.,0.],np.zeros(9),np.zeros(9),np.zeros(9),np.zeros(9),[0.,0.],np.zeros(9),np.zeros(9),np.eye(9),'nodes')
        for h,z in zip(a.histories,saved):np.testing.assert_array_equal(h.right,z)
        self.assertAlmostEqual(a.excess_energy,8e-6,delta=3e-20)

    def test_19_homogeneity_and_readonly(self):
        a=state(sealed_tents());aa=content_energy(a.geometry,3*a.physical_state[:5],3*a.physical_state[5:7],3*a.physical_state[7:],[])
        x=bipolar(a,D=[.001,0.],err=[.0001,0.],E=[.00001,0.]);y=bipolar(aa,D=[.003,0.],err=[.0003,0.],P=[.03,.03],E=[.00003,0.])
        np.testing.assert_allclose(y.global_envelope.uniform_absolute_cap,3*x.global_envelope.uniform_absolute_cap,atol=3e-17)
        self.assertAlmostEqual(y.global_excess_energy_cap,9*x.global_excess_energy_cap,delta=3e-18)
        b=bipolar_stroboscopic_bounds(x,[1,2]);
        for z in (x.base_integral_centers,x.base_integral_errors,x.mismatch_primitive_caps,b.modal_state_centers,b.energy_lower):
            with self.assertRaises(ValueError):z.flat[0]=2.

    def test_20_future_mismatch_uncertainty_does_not_change_the_retained_initial_state(self):
        a=state(sealed_tents());lo=-np.ones(9);hi=np.ones(9);e=bipolar(a,E=[1.,1.],elo=lo,ehi=hi);b=bipolar_stroboscopic_bounds(e,[0])
        np.testing.assert_allclose(b.modal_state_centers[0],modal(a,a.physical_state),atol=3e-18)
        np.testing.assert_array_equal(b.modal_error_radii[0],[0.,0.])
        np.testing.assert_array_equal(b.center_lower[0],a.center_state)
        np.testing.assert_array_equal(b.center_upper[0],a.center_state)
        self.assertAlmostEqual(b.energy_lower[0],a.excess_energy,delta=3e-20)


if __name__=='__main__':unittest.main(verbosity=2)
