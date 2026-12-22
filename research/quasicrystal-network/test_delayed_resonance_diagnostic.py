"""Analytic pole controls, exact return phase and observable/forcing separation."""
from dataclasses import replace
import math
import unittest
import numpy as np
from scipy.linalg import expm
from scipy.integrate import quad
from quadratic_wave_transport import QuadraticGaussNetwork,QuadraticCavityConnection
from analytic_wave_continuation import lift_quadratic_snapshot
from delayed_resonance_diagnostic import build_harmonic_branch,diagnose_harmonic_response,energy_readout_bounds
from certified_contact_arrival import ArrivalResolutionRequired


def state(delay=None,G=None,M=None,C=None):
    if G is None:G=np.zeros((5,2))
    edges=[] if delay is None else [QuadraticCavityConnection(0,4,1.,delay)]
    m=QuadraticGaussNetwork(np.ones(5) if C is None else C,np.eye(2) if M is None else M,G,edges,.1,np.zeros(5),[0.,0.],[.1,.2])
    return lift_quadratic_snapshot(m)


def pressure(index=0):
    row=np.zeros((1,9));row[0,index]=1.;return row


def oscillator_model(omega=1.):
    G=np.zeros((5,2));G[0,0]=1.
    return build_harmonic_branch(state(G=G),omega)


def oscillator_burst(time):
    model=oscillator_model();n=len(model.D);K=np.zeros((n+2,n+2));K[:n,:n]=model.D
    K[0,n]=1.;K[n,n+1]=-1.;K[n+1,n]=1.
    z=np.zeros(n+2);z[n]=1.
    return (expm(time*K)@z)[:n]


class DelayedResonanceTests(unittest.TestCase):
    def test_01_port_loading_is_lossless_not_an_added_damper(self):
        m=build_harmonic_branch(state(.73),.8)
        np.testing.assert_allclose(m.D+m.D.T,-2*m.B@m.B.T,atol=2e-15)
        np.testing.assert_allclose(m.returning.conj().T@m.returning,np.eye(2),atol=2e-15)
    def test_02_operator_equations_match_manual_pressure_and_wave_balance(self):
        m=build_harmonic_branch(state(.73),.8);n=len(m.D)
        x=np.arange(n+2,dtype=float)+1j*np.arange(n+2,dtype=float)[::-1]
        y=x[:n];w=x[n:];b=m.B.T@y-w
        expected=np.concatenate((1j*.8*y-m.D@y-2*m.B@w,w-m.returning@b))
        np.testing.assert_allclose(m.matrix@x,expected,atol=3e-15)
    def test_03_node_scattering_is_unitary_at_real_frequency(self):
        m=build_harmonic_branch(state(.73),1.3);S=m.node_scattering()
        np.testing.assert_allclose(S.conj().T@S,np.eye(2),atol=3e-15)
    def test_04_closed_unit_oscillator_has_a_numerical_pole_candidate(self):
        m=oscillator_model();d=diagnose_harmonic_response(m,[1.,0.,0.,0.,0.])
        self.assertEqual(d.status,'singular_driven_candidate');self.assertIsNone(d.particular_response)
        self.assertGreater(d.relative_forcing_obstruction,.1)
    def test_05_detuned_closed_oscillator_has_the_known_harmonic_response(self):
        w=.7;m=oscillator_model(w);d=diagnose_harmonic_response(m,[1.,0.,0.,0.,0.],observable=pressure(),observable_name='pressure proxy')
        self.assertEqual(d.status,'unique_harmonic_response')
        self.assertAlmostEqual(abs(d.particular_observable[0,]-(1j*w/(1-w*w))),0.,places=13)
        self.assertLess(d.relative_equation_residual,1e-14)
    def test_06_delayed_control_has_an_independent_analytic_null_vector(self):
        m=build_harmonic_branch(state(math.pi/2),1.);z=np.zeros(9,dtype=complex)
        z[0]=1.;z[4]=-1.;z[7]=(1+1j)/2;z[8]=-(1+1j)/2
        self.assertLess(np.linalg.norm(m.matrix@z),1e-14)
    def test_07_resonant_antisymmetric_forcing_gets_no_fake_bounded_solution(self):
        m=build_harmonic_branch(state(math.pi/2),1.)
        d=diagnose_harmonic_response(m,[1.,0.,0.,0.,-1.],observable=pressure(),observable_name='local pressure')
        self.assertEqual(d.status,'singular_driven_candidate');self.assertIsNone(d.particular_response)
        self.assertIsNone(d.particular_observable);self.assertGreater(d.observable_mode_coupling,.1)
        self.assertLess(d.left_null_residual,1e-13);self.assertLess(d.right_null_residual,1e-13)
    def test_08_same_pole_with_symmetric_forcing_is_compatible_but_nonunique(self):
        m=build_harmonic_branch(state(math.pi/2),1.)
        d=diagnose_harmonic_response(m,[1.,0.,0.,0.,1.],observable=pressure(),observable_name='local pressure')
        self.assertEqual(d.status,'singular_compatible_candidate');self.assertIsNotNone(d.particular_response)
        self.assertEqual(d.right_null_candidates.shape[1],1)
        self.assertGreater(d.observable_mode_coupling,.1);self.assertLess(d.relative_equation_residual,1e-13)
    def test_09_zero_forcing_does_not_remove_the_homogeneous_mode(self):
        d=diagnose_harmonic_response(build_harmonic_branch(state(math.pi/2),1.))
        self.assertEqual(d.status,'singular_compatible_candidate')
        self.assertEqual(d.relative_forcing_obstruction,0.)
        self.assertEqual(d.right_null_candidates.shape[1],1)
    def test_10_spatial_pressure_sum_can_hide_a_local_resonant_mode(self):
        m=build_harmonic_branch(state(math.pi/2),1.);row=pressure();row[0,4]=1.
        total=diagnose_harmonic_response(m,[1.,0.,0.,0.,-1.],observable=row,observable_name='pressure sum, not stress')
        local=diagnose_harmonic_response(m,[1.,0.,0.,0.,-1.],observable=pressure(),observable_name='local pressure')
        self.assertLess(total.observable_mode_coupling,1e-13);self.assertGreater(local.observable_mode_coupling,.1)
        self.assertEqual(total.status,local.status)
    def test_11_harmonic_source_phase_is_retained_not_converted_to_real_samples(self):
        m=build_harmonic_branch(state(1.),.8);u=np.array([1.,0.,0.,0.,-.4])
        a=diagnose_harmonic_response(m,u);b=diagnose_harmonic_response(m,1j*u)
        np.testing.assert_allclose(b.particular_response,1j*a.particular_response,atol=2e-14)
    def test_12_nonzero_frequency_coordinate_readout_is_v_over_iomega(self):
        m=oscillator_model(.7);d=diagnose_harmonic_response(m,[1.,0.,0.,0.,0.],observable=np.eye(9),observable_name='node p,v,q, not stress')
        x=d.particular_observable
        np.testing.assert_allclose(x[7:9],x[5:7]/(.7j),atol=1e-14)
        self.assertAlmostEqual(abs(x[0]-.7j*x[5]),0.,places=13)
    def test_13_full_coupling_and_nondiagonal_inertia_keep_power_identity(self):
        G=np.array([[1.,.2],[.1,.3],[.2,-.1],[-.2,.1],[-.5,.7]])
        s=state(.73,G=G,M=[[2.,.2],[.2,1.]],C=[.8,1.1,.9,1.3,1.])
        m=build_harmonic_branch(s,.9);S=m.node_scattering()
        np.testing.assert_allclose(S.conj().T@S,np.eye(2),atol=2e-14)
        d=diagnose_harmonic_response(m,[.1,0.,0.,0.,-.02],[.03,.01j])
        self.assertEqual(d.status,'unique_harmonic_response');self.assertLess(abs(d.harmonic_power_balance_residual),1e-13)
    def test_14_explicit_constraints_only_reduce_the_supplied_tangent_space(self):
        G=np.zeros((5,2));G[0,0]=1.;G[4,1]=1.;s=state(G=G)
        for held in ([1],[0,1]):
            m=build_harmonic_branch(s,.7,np.eye(2),held)
            d=diagnose_harmonic_response(m,[1.,0.,0.,0.,.2],observable=np.eye(9),observable_name='conditional branch coordinates')
            self.assertEqual(len(m.D),7-len(held))
            for index in held:
                self.assertEqual(d.particular_observable[5+index],0.)
                self.assertEqual(d.particular_observable[7+index],0.)
    def test_15_return_phase_uses_one_way_delay_not_double_delay(self):
        delay=.73;omega=.8;m=build_harmonic_branch(state(delay),omega)
        self.assertAlmostEqual(abs(m.returning[0,1]-np.exp(-1j*omega*delay)),0.,places=14)
        self.assertGreater(abs(m.returning[0,1]-np.exp(-2j*omega*delay)),.1)
    def test_16_detuned_delay_agrees_with_independent_scalar_formula(self):
        w=1.;tau=1.;m=build_harmonic_branch(state(tau),w)
        d=diagnose_harmonic_response(m,[1.,0.,0.,0.,-1.],observable=pressure(),observable_name='local pressure')
        exact=1/(1j*(w-1/math.tan(w*tau/2)))
        self.assertAlmostEqual(abs(d.particular_observable[0]-exact),0.,places=13)
    def test_17_invalid_static_or_complex_frequency_is_not_silently_changed(self):
        s=state()
        for w in (0.,-1.,math.inf,math.nan,1+0j):
            with self.assertRaises(ValueError):build_harmonic_branch(s,w)
    def test_18_invalid_or_dependent_constraint_geometry_is_not_repaired(self):
        s=state()
        with self.assertRaises(ValueError):build_harmonic_branch(s,1.,[[0.,0.]],[0])
        with self.assertRaises(ValueError):build_harmonic_branch(s,1.,np.eye(2),[True])
        with self.assertRaises(ArrivalResolutionRequired):build_harmonic_branch(s,1.,[[1.,0.],[2.,0.]],[0,1])
    def test_19_model_and_diagnostic_arrays_are_immutable_copies(self):
        m=oscillator_model(.7);d=diagnose_harmonic_response(m,[1.,0.,0.,0.,0.])
        with self.assertRaises(ValueError):m.matrix[0,0]=0.
        with self.assertRaises(ValueError):d.particular_response[0]=0.
    def test_20_stress_is_never_inferred_from_a_missing_or_unlabelled_readout(self):
        m=oscillator_model(.7)
        with self.assertRaises(ValueError):diagnose_harmonic_response(m,observable=pressure())
        with self.assertRaises(ValueError):diagnose_harmonic_response(m,observable_name='stress')
        with self.assertRaises(ValueError):diagnose_harmonic_response(m,observable=np.eye(5),observable_name='stress')
        d=diagnose_harmonic_response(m)
        self.assertIsNone(d.observable_name);self.assertIsNone(d.observable_mode_coupling)
        self.assertFalse(hasattr(d,'no_stress_resonance'))
    def test_21_near_pole_large_response_is_not_regularized_by_added_damping(self):
        amplitudes=[]
        for delta in (1e-4,1e-5):
            w=1+delta;m=build_harmonic_branch(state(math.pi/2),w)
            d=diagnose_harmonic_response(m,[1.,0.,0.,0.,-1.],observable=pressure(),observable_name='local pressure')
            self.assertEqual(d.status,'unique_harmonic_response')
            exact=1/(1j*(w-1/math.tan(w*math.pi/4)))
            self.assertLess(abs(d.particular_observable[0]-exact)/abs(exact),1e-10)
            amplitudes.append(abs(d.particular_observable[0]))
        self.assertGreater(amplitudes[1]/amplitudes[0],9.9)
    def test_22_time_domain_resonant_control_has_the_analytic_secular_growth(self):
        for cycles in (1,2,4):
            t=2*math.pi*cycles;y=oscillator_burst(t)
            p=(math.sin(t)+t*math.cos(t))/2;v=t*math.sin(t)/2
            self.assertAlmostEqual(y[0],p,places=11);self.assertAlmostEqual(y[5],v,places=11)
            self.assertAlmostEqual(.5*np.dot(y,y),.5*(math.pi*cycles)**2,places=10)
    def test_23_a_finite_resonant_burst_can_end_with_bounded_but_amplified_energy(self):
        y=oscillator_burst(8*math.pi);D=oscillator_model().D;energy=.5*y@y
        after=expm(13.1*D)@y
        self.assertAlmostEqual(.5*after@after,energy,places=10)
        self.assertGreater(energy,70.)
    def test_24_zero_mean_periodic_source_still_does_positive_resonant_work(self):
        t=4*math.pi
        mean_source=quad(lambda s:math.cos(s),0.,t)[0]
        work=quad(lambda s:.5*(math.sin(s)+s*math.cos(s))*math.cos(s),0.,t)[0]
        self.assertAlmostEqual(mean_source,0.,places=12)
        self.assertAlmostEqual(work,.5*(2*math.pi)**2,places=11)
        self.assertGreater(work,0.)
    def test_25_candidate_rank_is_reported_with_residuals_not_as_an_exact_pole_proof(self):
        d=diagnose_harmonic_response(build_harmonic_branch(state(math.pi/2),1.),[1.,0.,0.,0.,-1.])
        self.assertGreater(d.rank_cutoff,0.)
        self.assertLess(d.singular_values[-1],d.rank_cutoff/8)
        self.assertFalse(d.rank_margin_unresolved)
        self.assertIn('candidate',d.status)
        close=diagnose_harmonic_response(build_harmonic_branch(state(math.pi/2),1+1e-12),[1.,0.,0.,0.,-1.])
        self.assertEqual(close.status,'numerical_rank_unresolved');self.assertIsNone(close.particular_response)
    def test_26_initial_pressure_and_history_do_not_masquerade_as_harmonic_stability(self):
        a=state(.73);b=replace(a,p=np.array([.2,0.,0.,0.,-.2]),q=np.array([.7,.8]))
        first=build_harmonic_branch(a,.8);second=build_harmonic_branch(b,.8)
        np.testing.assert_array_equal(first.matrix,second.matrix)
        np.testing.assert_array_equal(a.p,np.zeros(5))
    def test_27_nonorthogonal_coordinate_change_preserves_physical_response(self):
        G=np.zeros((5,2));G[0,0]=1.;a=state(G=G)
        S=np.array([[1.,1.],[0.,1.]]);inv=np.linalg.inv(S)
        b=replace(a,M=inv.T@a.M@inv,G=a.G@inv,v=S@a.v,q=S@a.q)
        u=[.2,0.,0.,0.,0.];f=np.array([.2,.1]);w=.7
        x=diagnose_harmonic_response(build_harmonic_branch(a,w),u,f,observable=np.eye(9),observable_name='physical p,v,q').particular_observable
        y=diagnose_harmonic_response(build_harmonic_branch(b,w),u,inv.T@f,observable=np.eye(9),observable_name='transformed p,v,q').particular_observable
        np.testing.assert_allclose(y[:5],x[:5],atol=2e-14)
        np.testing.assert_allclose(y[5:7],S@x[5:7],atol=2e-14)
        np.testing.assert_allclose(y[7:9],S@x[7:9],atol=2e-14)

    def test_28_finite_energy_bounds_pressure_without_claiming_no_resonance(self):
        s=state(.73);s=replace(s,p=np.array([.2,0.,0.,0.,0.]))
        bound=energy_readout_bounds(s,pressure())
        self.assertAlmostEqual(bound[0],.2,places=14)
        row=pressure();row[0,6]=.3
        s=replace(s,v=np.array([.1,.2]))
        mixed=energy_readout_bounds(s,row)[0]
        actual=abs(s.p[0]+.3*s.v[1])
        self.assertGreaterEqual(mixed,actual)
        with self.assertRaises(ValueError):energy_readout_bounds(s,row,energy_budget=0.)
    def test_29_coordinate_stress_cannot_borrow_a_missing_strain_energy(self):
        s=state();row=np.zeros((1,9));row[0,7]=1.
        with self.assertRaises(ValueError):energy_readout_bounds(s,row)
        with self.assertRaises(ValueError):energy_readout_bounds(s,pressure(),energy_budget=-1.)
        self.assertEqual(energy_readout_bounds(s,pressure())[0],0.)


if __name__=='__main__':unittest.main(verbosity=2)
