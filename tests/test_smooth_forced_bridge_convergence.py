"""Exact-time forcing checks and honest, fixed-threshold spatial diagnostics."""
import copy
import unittest
import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.linalg import cho_factor, cho_solve
import smooth_forced_bridge_convergence as m


class SmoothForcedBridgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model=m.bridge.build_bridge(n=4)
        cls.prepared=m.prepare(cls.model)
        cls.times=np.linspace(0.,2.,129)
        cls.pulse=m.Pulse()
        cls.trace=m.simulate(cls.prepared,cls.times,cls.pulse)

    def test_compact_force_and_endpoint_smoothness(self):
        pulse=m.Pulse(start=.2)
        np.testing.assert_array_equal(pulse.force(np.array([0.,.2,1.2,2.])),0.)
        self.assertAlmostEqual(float(pulse.force(.7)),1e-4,places=15)
        self.assertLess(float(pulse.force(.2+1e-4)),1e-17)

    def test_zero_frequency_harmonic_kernel(self):
        t=np.array([0.,.1,1.])
        q,v=m.harmonic_kernel(0.,0.,t)
        np.testing.assert_allclose(q,.5*t*t,atol=1e-16)
        np.testing.assert_allclose(v,t,atol=1e-16)

    def test_exact_resonance_kernel_without_dividing_by_detuning(self):
        w=2*np.pi;t=np.linspace(0.,1.,17)
        q,v=m.harmonic_kernel(w,w,t)
        np.testing.assert_allclose(q,t*np.sin(w*t)/(2*w),atol=1e-15)
        np.testing.assert_allclose(v,.5*t*np.cos(w*t)+np.sin(w*t)/(2*w),atol=1e-15)

    def test_near_resonance_matches_independent_duhamel_quadrature(self):
        w=2*np.pi;nu=w*(1+1e-12);t=.37
        q,v=m.harmonic_kernel(w,nu,t)
        qr=quad(lambda s:np.sin(w*(t-s))/w*np.cos(nu*s),0,t,epsabs=1e-14)[0]
        vr=quad(lambda s:np.cos(w*(t-s))*np.cos(nu*s),0,t,epsabs=1e-14)[0]
        self.assertAlmostEqual(float(q),qr,places=13);self.assertAlmostEqual(float(v),vr,places=13)

    def test_finite_pulse_matches_direct_convolution_before_and_after_end(self):
        pulse=m.Pulse(amplitude=.3,start=.1);times=np.array([.05,.4,1.1,1.4]);frequencies=np.array([0.,2.,2*np.pi,4*np.pi])
        q,v=m.pulse_kernel(frequencies,times,pulse)
        for i,t in enumerate(times):
            for j,w in enumerate(frequencies):
                end=min(t,pulse.start+pulse.duration)
                qr=quad(lambda s:(t-s)*np.sinc(w*(t-s)/np.pi)*float(pulse.force(s)),0,end,epsabs=1e-13,points=[.1] if end>.1 else None)[0]
                vr=quad(lambda s:np.cos(w*(t-s))*float(pulse.force(s)),0,end,epsabs=1e-13,points=[.1] if end>.1 else None)[0]
                self.assertAlmostEqual(q[i,j],qr,places=11);self.assertAlmostEqual(v[i,j],vr,places=11)

    def test_postpulse_state_continues_with_previous_closed_solver(self):
        trace=m.simulate(self.prepared,np.array([1.,1.3]),self.pulse)
        at_end=m.bridge.initial_state(self.model,trace['q'][0],trace['v'][0])
        continued=m.bridge.advance_closed(self.model,at_end,.3)
        np.testing.assert_allclose(trace['q'][1],continued['q'],atol=1e-14,rtol=1e-9)
        np.testing.assert_allclose(trace['v'][1],continued['v'],atol=1e-14,rtol=1e-9)

    def test_zero_force_preserves_previous_pressure_and_phase_history(self):
        model=self.model;rng=np.random.default_rng(4)
        initial=m.bridge.initial_state(model,rng.normal(size=model['size'])*1e-8,
            rng.normal(size=model['size'])*1e-7,(1e-4,-.7e-4))
        trace=m.simulate(m.prepare(model,initial),np.array([0.,.3]),m.Pulse(amplitude=0.))
        old=m.bridge.advance_closed(model,initial,.3)
        np.testing.assert_allclose(trace['q'][-1],old['q'],atol=1e-14,rtol=1e-9)
        np.testing.assert_allclose(trace['v'][-1],old['v'],atol=1e-14,rtol=1e-9)
        forced=m.simulate(m.prepare(model,initial),self.times,self.pulse)
        self.assertLess(forced['energy_work_relative'],1e-9)

    def test_analytic_forcing_matches_independent_dop853(self):
        model=self.model;factor=cho_factor(model['M']);unit=np.eye(model['size'])[0]
        def rhs(t,y):
            q,v=np.split(y,2)
            return np.r_[v,cho_solve(factor,unit*float(self.pulse.force(t))-model['K']@q)]
        direct=solve_ivp(rhs,(0.,2.),np.zeros(2*model['size']),method='DOP853',rtol=1e-11,atol=1e-14,t_eval=self.times)
        self.assertTrue(direct.success)
        np.testing.assert_allclose(self.trace['q'].T,direct.y[:model['size']],atol=2e-12,rtol=1e-7)
        np.testing.assert_allclose(self.trace['v'].T,direct.y[model['size']:],atol=2e-11,rtol=1e-7)

    def test_all_circulation_modes_and_velocity_drift_are_retained(self):
        model=self.model;v=model['loop_basis'][:,0]*1e-6
        initial=m.bridge.initial_state(model,velocity=v)
        prepared=m.prepare(model,initial)
        self.assertEqual(len(prepared['lam']),model['size']);self.assertEqual(sum(prepared['lam']==0),7)
        trace=m.simulate(prepared,np.array([0.,.4]),m.Pulse(amplitude=0.))
        np.testing.assert_allclose(trace['q'][-1],.4*v,atol=1e-15)
        np.testing.assert_allclose(trace['v'][-1],v,atol=1e-15)
        self.assertGreater(trace['energy'][0],0.)
        driven=m.simulate(prepared,np.array([0.,.4]),self.pulse)
        rest_driven=m.simulate(self.prepared,np.array([0.,.4]),self.pulse)
        np.testing.assert_allclose(driven['q'][-1]-rest_driven['q'][-1],.4*v,atol=1e-14)
        np.testing.assert_allclose(driven['v'][-1]-rest_driven['v'][-1],v,atol=1e-14)

    def test_full_forced_matrix_equation(self):
        model=self.model;trace=self.trace
        residual=trace['a']@model['M']+trace['q']@model['K']
        expected=np.zeros_like(residual);expected[:,0]=trace['force']
        np.testing.assert_allclose(residual,expected,atol=1e-12)

    def test_energy_change_matches_independently_integrated_input_work(self):
        trace=self.trace
        self.assertLess(trace['energy_work_relative'],1e-9)
        self.assertGreater(trace['work'][-1],0.)
        self.assertEqual(trace['work'][-1],trace['work'][64])

    def test_force_aware_interface_pressure_and_gap_power_balance(self):
        trace=self.trace
        self.assertLess(trace['pressure_match_absolute']/trace['pressure_scale'],1e-9)
        self.assertLess(trace['gap_power_identity_absolute']/np.max(abs(trace['port_power'])),1e-9)

    def test_fluid_reaction_is_not_the_total_system_residual(self):
        trace=self.trace;model=self.model
        expected=model['solid_mass']*trace['a'][:,0]+model['solid_stiffness']*trace['eta']-trace['force']
        np.testing.assert_allclose(trace['fluid_force'],expected,atol=1e-13)
        self.assertGreater(np.max(abs(trace['fluid_force'])),1e-7)
        self.assertGreater(np.max(abs(trace['fluid_force']+trace['force'])),1e-6)

    def test_material_content_preserved_while_mechanical_work_enters(self):
        self.assertLess(self.trace['content_identity_absolute'],1e-15)
        self.assertGreater(self.trace['work'][-1],1e-12)

    def test_linear_amplitude_and_quadratic_energy_power_scaling(self):
        doubled=m.simulate(self.prepared,self.times,m.Pulse(amplitude=2e-4))
        for key in ('eta','eta_velocity','fluid_force','half_edge_flux'):
            np.testing.assert_allclose(doubled[key],2*self.trace[key],atol=1e-15)
        for key in ('energy','work','port_power'):
            np.testing.assert_allclose(doubled[key],4*self.trace[key],atol=1e-20,rtol=1e-10)

    def test_work_quadrature_refines_without_redefining_work_as_energy(self):
        work4=m.external_work(self.prepared,self.times,self.pulse,4)
        work16=m.external_work(self.prepared,self.times,self.pulse,16)
        self.assertLess(np.max(abs(work4-work16))/np.max(abs(work16)),1e-8)
        # Work is unchanged if the separately implemented energy reader is unavailable.
        from unittest.mock import patch
        with patch.object(m.bridge,'energy',side_effect=RuntimeError('not used by external work')):
            np.testing.assert_array_equal(m.external_work(self.prepared,self.times,self.pulse,16),work16)

    def test_phase_difference_wrap_and_zero_signal_detection(self):
        self.assertAlmostEqual(m.wrapped_phase_difference(np.deg2rad(179),np.deg2rad(-179)),np.deg2rad(2),places=13)
        result=m.phase_readout(self.prepared,m.Pulse(amplitude=0.))
        self.assertIsNone(result['phase']);self.assertEqual(result['amplitude'],0.)

    def test_exact_same_physical_force_and_rest_data_on_different_meshes(self):
        other=m.prepare(m.bridge.build_bridge(n=8))
        trace=m.simulate(other,self.times,self.pulse)
        np.testing.assert_array_equal(trace['force'],self.trace['force'])
        np.testing.assert_array_equal(trace['q'][0],0.);np.testing.assert_array_equal(trace['v'][0],0.)
        self.assertEqual(m.SPACE_TOLERANCE,.01);self.assertEqual(m.PHASE_TOLERANCE,.01)

    def test_zero_reference_is_not_hidden_by_unit_normalization(self):
        bad=m.relative_error(np.array([1e-12]),np.array([0.]))
        self.assertIsNone(bad['relative']);self.assertEqual(bad['absolute'],1e-12)
        self.assertEqual(m.relative_error(np.zeros(3),np.zeros(3))['relative'],0.)

    def test_failed_comparison_is_not_promoted_to_pass(self):
        fine=self.trace;coarse=copy.deepcopy(fine);coarse['port_power']*=1.1
        phase=m.phase_readout(self.prepared,self.pulse)
        result=m.compare(coarse,fine,phase,phase)
        self.assertFalse(result['spatial_readouts_pass'])
        self.assertGreater(result['errors']['port_power']['relative'],m.SPACE_TOLERANCE)

    def test_readout_reports_small_perturbations_not_physical_validation(self):
        self.assertGreater(self.trace['relative_squeeze_peak'],0.)
        self.assertLess(self.trace['relative_squeeze_peak'],.002)
        self.assertLess(self.trace['relative_pressure_peak'],.002)

    def test_fixed_protocol_honestly_reports_unpassed_mesh_criterion(self):
        for degree in (2,3):
            result=m.study(degree)
            self.assertFalse(result['protocol_pass'])
            self.assertGreater(result['comparisons'][-1]['errors']['port_power']['relative'],.01)
            self.assertTrue(all(row['energy_work_relative']<1e-8 for row in result['rows']))
            self.assertEqual(result['force_amplitude'],1e-4);self.assertEqual(result['pulse_duration'],1.)

    def test_curved_asymmetric_reference_still_obeys_work_and_port_balance(self):
        model=m.bridge.build_bridge(n=4,degree=3,closure_fraction=.2,receiver_areas=(.01,.02),bulk_moduli=(1.,1.5))
        trace=m.simulate(m.prepare(model),self.times,self.pulse)
        self.assertLess(trace['energy_work_relative'],1e-9)
        self.assertLess(trace['pressure_match_absolute']/trace['pressure_scale'],1e-9)

    def test_input_guards_and_no_silent_initial_projection(self):
        for kwargs in ({'duration':0.},{'start':-1.},{'amplitude':float('nan')},{'duration':True}):
            with self.assertRaises(ValueError):m.Pulse(**kwargs)
        for times in ([],[-1.],[0.,0.],[1.,0.],[0.,float('nan')]):
            with self.assertRaises(ValueError):m.modal_state(self.prepared,times,self.pulse)
        with self.assertRaises(ValueError):m.prepare(self.model,m.bridge.initial_state(self.model,clamped=True))
        with self.assertRaises(ValueError):m.external_work(self.prepared,[0.,1.],self.pulse,order=1)
        with self.assertRaises(ValueError):m.compare(self.trace,dict(self.trace,time=self.times+.1),{}, {})
        initial=m.bridge.initial_state(self.model);prepared=m.prepare(self.model,initial)
        initial['v'][0]=1.
        self.assertEqual(prepared['initial']['v'][0],0.)


if __name__=='__main__':unittest.main()
