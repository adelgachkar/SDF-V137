"""All-phase bounds: Gram identities, independent integrals and exact controls."""
import unittest
import numpy as np
from test_constrained_delay_energy import geometry,histories
from test_forced_content_budget import state,sealed_tents
from test_periodic_content_certificate import U,F,quadrature_residual
from constrained_delay_energy import content_energy,content_readout_bounds,wave_history
from periodic_content_certificate import (periodic_reference,periodic_readout_certificate,
    harmonic_window_statistics,harmonic_interval_moments)
from phase_robust_content import phase_energy_model,phase_residual_energy,phase_robust_readout_bound


class PhaseRobustTests(unittest.TestCase):
    def test_01_zero_source_recovers_free_bound_for_every_phase(self):
        a=state();r=periodic_reference(a.geometry,.7,np.zeros(5),np.zeros(2));m=phase_energy_model(a,r)
        b=phase_robust_readout_bound(m,np.eye(9),'nodes');old=content_readout_bounds(a,np.eye(9),'nodes')
        np.testing.assert_allclose(b.uniform_absolute_cap,np.abs(old.center)+old.radius,atol=3e-17)
        for theta in (0.,.4,2.,5.):self.assertAlmostEqual(phase_residual_energy(m,theta),a.excess_energy,delta=2e-19)

    def test_02_gram_is_constructed_as_a_positive_factor_not_energy_differences(self):
        a=state();m=phase_energy_model(a,periodic_reference(a.geometry,.7,U,F))
        np.testing.assert_allclose(m.gram,m.factor.T@m.factor,atol=0.)
        np.testing.assert_allclose(m.gram,m.gram.T,atol=0.)
        for v in (np.array([1.,2.,3.]),np.array([-.7,.1,.5])):
            self.assertGreaterEqual(np.linalg.norm(m.factor@v)**2,0.)

    def test_03_quadratic_phase_identity_matches_stage35_complete_histories(self):
        a=state();r=periodic_reference(a.geometry,.7,U,F);m=phase_energy_model(a,r)
        for theta in (0.,.1,.9,2.7,5.8):
            old=periodic_readout_certificate(a,r,np.eye(9),'nodes',initial_time=theta/.7)
            self.assertAlmostEqual(phase_residual_energy(m,theta),old.residual_excess_energy,delta=3e-19)

    def test_04_nonuniform_history_factor_matches_independent_quadrature(self):
        g=geometry(edges=((0,1),(2,3)),impedance=.5);old=state(g);x=old.physical_state
        profiles=tuple(wave_history(g.tangent,j,tau*np.array([.1,.2,.3,.4]),
            .001*np.array([1.,-.2,.4,-1.]),.001*np.array([.2,-.3,.7,.4])*(j+1))
            for j,tau in enumerate(g.tangent.delays))
        a=content_energy(g,x[:5],x[5:7],x[7:],profiles);r=periodic_reference(g,.7,U,F);m=phase_energy_model(a,r)
        for theta in (.2,1.3,3.1):
            _,E=quadrature_residual(a,r,theta/.7)
            self.assertAlmostEqual(phase_residual_energy(m,theta),E,delta=3e-19)

    def test_05_initial_column_has_original_excess_energy(self):
        a=state();m=phase_energy_model(a,periodic_reference(a.geometry,.7,U,F))
        self.assertAlmostEqual(m.initial_excess_energy,a.excess_energy,delta=2e-19)
        self.assertAlmostEqual(.5*np.linalg.norm(m.factor[:,0])**2,a.excess_energy,delta=2e-19)

    def test_06_initial_content_center_is_not_removed_from_output(self):
        a=state(geometry(edges=((0,1),(2,3)),impedance=.5));r=periodic_reference(a.geometry,.7,U,F)
        m=phase_energy_model(a,r);b=phase_robust_readout_bound(m,np.eye(9),'nodes')
        np.testing.assert_allclose(m.initial_content,a.content,atol=4e-18)
        np.testing.assert_allclose(b.constant_center,a.center_state,atol=3e-17)

    def test_07_analytic_ceiling_covers_arbitrary_initial_state_phases(self):
        a=state();m=phase_energy_model(a,periodic_reference(a.geometry,.7,U,F))
        # Samples check implementation, not the proof or a grid-based maximum.
        for theta in np.linspace(0.,2*np.pi,101):
            self.assertLessEqual(phase_residual_energy(m,float(theta)),m.uniform_excess_ceiling+3e-19)

    def test_08_zero_initial_excess_has_exact_gram_eigenvalue_maximum(self):
        a=state(zero=True);m=phase_energy_model(a,periodic_reference(a.geometry,.7,U,F))
        self.assertEqual(m.initial_excess_energy,0.);self.assertEqual(m.cross_norm,0.)
        self.assertAlmostEqual(phase_residual_energy(m,m.reference_energy_peak_phase),m.uniform_excess_ceiling,delta=2e-20)
        self.assertAlmostEqual(m.uniform_excess_ceiling,m.reference_gram_eigenvalues[-1]/2,delta=0.)

    def test_09_zero_phase_underestimates_unknown_phase_reference_energy(self):
        g=sealed_tents();a=state(g,zero=True);m=phase_energy_model(a,periodic_reference(g,.7,np.zeros(5),[.0001,0.]))
        self.assertAlmostEqual(phase_residual_energy(m,np.pi/2)/phase_residual_energy(m,0.),.7**2/(1/24),places=12)
        self.assertAlmostEqual(phase_residual_energy(m,np.pi/2),m.uniform_excess_ceiling,delta=3e-23)

    def test_10_exact_sealed_all_phase_trajectories_respect_common_cap(self):
        g=sealed_tents();a=state(g,zero=True);w=.7;w0=1/np.sqrt(24);A=.0001;d=A/(w0*w0-w*w)
        m=phase_energy_model(a,periodic_reference(g,w,np.zeros(5),[A,0.]));b=phase_robust_readout_bound(m,np.eye(9),'nodes')
        times=np.linspace(0.,1000.,1001)
        for theta in np.linspace(0.,2*np.pi,13):
            q1=d*(np.cos(w*times+theta)-np.cos(theta)*np.cos(w0*times)+(w/w0)*np.sin(theta)*np.sin(w0*times))
            v1=d*(-w*np.sin(w*times+theta)+w0*np.cos(theta)*np.sin(w0*times)+w*np.sin(theta)*np.cos(w0*times))
            q=np.column_stack((q1,np.zeros(len(times))));v=np.column_stack((v1,np.zeros(len(times))))
            p=-q@g.tangent.G.T/g.tangent.C[None,:];actual=np.column_stack((p,v,q))
            self.assertTrue(np.all(np.abs(actual)<=b.uniform_absolute_cap+3e-17))

    def test_11_explicit_quarter_period_witness_exceeds_zero_phase_only_cap(self):
        g=sealed_tents();a=state(g,zero=True);w=.7;w0=1/np.sqrt(24);A=.0001;d=A/(w0*w0-w*w)
        r=periodic_reference(g,w,np.zeros(5),[A,0.]);old=periodic_readout_certificate(a,r,np.eye(9),'nodes')
        robust=phase_robust_readout_bound(phase_energy_model(a,r),np.eye(9),'nodes')
        t=np.pi/(2*w0);actual=d*(-np.sin(w*t)+(w/w0)*np.sin(w0*t))
        self.assertGreater(abs(actual),old.uniform_absolute_cap[7])
        self.assertLessEqual(abs(actual),robust.uniform_absolute_cap[7])
        self.assertAlmostEqual(robust.uniform_absolute_cap[7],abs(d)*(1+w/w0),delta=3e-18)

    def test_12_common_reference_rephasing_does_not_change_unknown_phase_cap(self):
        a=state();factor=np.exp(.8j)
        x=phase_energy_model(a,periodic_reference(a.geometry,.7,U,F))
        y=phase_energy_model(a,periodic_reference(a.geometry,.7,U*factor,F*factor))
        bx=phase_robust_readout_bound(x,np.eye(9),'nodes');by=phase_robust_readout_bound(y,np.eye(9),'nodes')
        np.testing.assert_allclose(bx.uniform_absolute_cap,by.uniform_absolute_cap,atol=4e-17)
        self.assertAlmostEqual(x.uniform_excess_ceiling,y.uniform_excess_ceiling,delta=3e-19)

    def test_13_unknown_phase_is_one_scalar_not_independent_random_port_phases(self):
        a=state();m=phase_energy_model(a,periodic_reference(a.geometry,.7,U,F))
        with self.assertRaises(ValueError):phase_residual_energy(m,[.1,.2])

    def test_14_opposed_wave_contents_do_not_erase_initial_energy(self):
        g=geometry();zero=state(g,zero=True)
        a=content_energy(g,np.zeros(5),np.zeros(2),np.zeros(2),histories(g,.001,-.001))
        r=periodic_reference(g,.7,U,F);x=phase_energy_model(a,r);y=phase_energy_model(zero,r)
        np.testing.assert_allclose(x.initial_content,y.initial_content,atol=1e-18)
        self.assertGreater(x.initial_excess_energy,y.initial_excess_energy)

    def test_15_zero_excess_nonzero_initial_center_remains_in_bound(self):
        g=sealed_tents();p=np.array([0.,0.,.02,0.,0.])
        a=content_energy(g,p,np.zeros(2),np.zeros(2),());m=phase_energy_model(a,periodic_reference(g,.7,np.zeros(5),[.0001,0.]))
        b=phase_robust_readout_bound(m,np.eye(9),'nodes')
        self.assertEqual(m.initial_excess_energy,0.);self.assertAlmostEqual(b.uniform_absolute_cap[2],.02)

    def test_16_unknown_source_phase_requires_content_center_amplitude(self):
        g=sealed_tents();a=state(g,zero=True);u=np.array([0.,0.,.01,0.,0.]);w=.7
        m=phase_energy_model(a,periodic_reference(g,w,u,np.zeros(2)))
        b=phase_robust_readout_bound(m,np.eye(9),'nodes')
        self.assertEqual(m.uniform_excess_ceiling,0.)
        self.assertAlmostEqual(b.content_phase_amplitude[2],.01/w)
        self.assertAlmostEqual(b.uniform_absolute_cap[2],2*.01/w)
        # theta=pi/2, t=pi/w attains that pressure cap with zero excess energy.
        actual=.01/w*(np.sin(np.pi+np.pi/2)-np.sin(np.pi/2))
        self.assertAlmostEqual(abs(actual),b.uniform_absolute_cap[2])

    def test_17_models_readonly_and_real_history_not_reset(self):
        a=state();p=a.physical_state.copy();h=a.histories[0].right.copy();m=phase_energy_model(a,periodic_reference(a.geometry,.7,U,F))
        np.testing.assert_array_equal(a.physical_state,p);np.testing.assert_array_equal(a.histories[0].right,h)
        for value in (m.factor,m.gram,m.initial_center_state,m.reference_gram_eigenvalues):
            with self.assertRaises(ValueError):value.flat[0]=9.

    def test_18_invalid_scalar_phase_is_rejected(self):
        a=state();m=phase_energy_model(a,periodic_reference(a.geometry,.7,U,F))
        for value in (np.nan,np.inf,.2j,True):
            with self.assertRaises(ValueError):phase_residual_energy(m,value)

    def test_19_incompatible_geometry_or_nonpositive_analysis_is_rejected(self):
        a=state();r=periodic_reference(geometry(),.7,U,F)
        with self.assertRaises(ValueError):phase_energy_model(a,r)
        bad=state(geometry(pressure=.15))
        with self.assertRaises(ValueError):phase_energy_model(bad,r)

    def test_20_explicit_real_readout_name_and_shape_required(self):
        a=state();m=phase_energy_model(a,periodic_reference(a.geometry,.7,U,F))
        with self.assertRaises(ValueError):phase_robust_readout_bound(m,np.eye(8),'nodes')
        with self.assertRaises(ValueError):phase_robust_readout_bound(m,np.eye(9),'')

    def test_21_shared_window_basis_reconstructs_scalar_moments(self):
        w=.7;s=.4;h=.3;b=.2+.7j;B=b*np.exp(-1j*w*(s+h/2));sinc,vc,vs=harmonic_window_statistics(w,h)
        mean,var=harmonic_interval_moments(b,w,s,h)
        self.assertAlmostEqual(mean,B.real*sinc,delta=0.)
        self.assertAlmostEqual(var,B.real**2*vc+B.imag**2*vs,delta=0.)

    def test_22_small_window_factor_keeps_nonzero_variance_without_clipping(self):
        _,vc,vs=harmonic_window_statistics(.7,1e-5)
        self.assertGreater(vc,0.);self.assertGreater(vs,0.)
        self.assertAlmostEqual(vc/(.7*1e-5/2)**4,1/45,delta=1e-12)

    def test_23_rephasing_rotates_gram_quadratures_instead_of_averaging(self):
        a=state();psi=.8;r=periodic_reference(a.geometry,.7,U,F)
        s=periodic_reference(a.geometry,.7,U*np.exp(1j*psi),F*np.exp(1j*psi));x=phase_energy_model(a,r);y=phase_energy_model(a,s)
        T=np.eye(3);T[1:,1:]=[[np.cos(psi),-np.sin(psi)],[np.sin(psi),np.cos(psi)]]
        np.testing.assert_allclose(y.gram,T.T@x.gram@T,atol=2e-19)
        self.assertAlmostEqual(phase_residual_energy(y,.4),phase_residual_energy(x,.4+psi),delta=2e-19)

    def test_24_energy_peak_is_diagnostic_not_a_change_to_source_frequency_or_phase(self):
        a=state(zero=True);r=periodic_reference(a.geometry,.7,U,F);source=r.source_phasor.copy()
        m=phase_energy_model(a,r)
        self.assertEqual(r.frequency,.7);np.testing.assert_array_equal(r.source_phasor,source)
        self.assertGreaterEqual(m.reference_energy_peak_phase,0.);self.assertLess(m.reference_energy_peak_phase,2*np.pi)


if __name__=='__main__':unittest.main(verbosity=2)
