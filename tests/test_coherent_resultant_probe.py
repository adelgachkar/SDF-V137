"""Controls for a declared linear reference, NOT SDF physical validation."""
from copy import deepcopy
import unittest
import numpy as np
from five_cavity_wave_network import (FiveCavityWaveNetwork,CavityConnection,
                                     reference_opening_coupling)
from coherent_resultant_probe import (wave_resultant,recover_waves,decode_modes,
    energy_state,with_energy_state,energy_propagator,redistribution_trace,
    local_energy_exchange)


def reference(*,moving=False):
    # Dimensionless controls; NOT crystal packing or fitted material constants.
    edges=tuple(CavityConnection(i,i+1,1.,2) for i in range(4))
    G=reference_opening_coupling(.2) if moving else np.zeros((5,2))
    return FiveCavityWaveNetwork(np.ones(5),[[1.2,.1],[.1,.9]],G,
        edges,.125,[1.,0.,0.,0.,0.],[0.,0.],[0.,0.])


class CoherentResultantTests(unittest.TestCase):
    def test_01_full_local_pair_recovers_both_directional_amplitudes(self):
        a=1.3+.4j;b=-.2+.7j;r=wave_resultant(a,b,3.)
        x,y=recover_waves(r.pressure,r.flow,3.)
        np.testing.assert_allclose([x,y],[a,b],atol=3e-16)

    def test_02_complex_arrays_and_impedance_scaling_keep_phase_information(self):
        rng=np.random.default_rng(92);a=rng.normal(size=30)+1j*rng.normal(size=30)
        b=rng.normal(size=30)+1j*rng.normal(size=30)
        for Z in (.01,1.,100.):
            r=wave_resultant(a,b,Z);x,y=recover_waves(r.pressure,r.flow,Z)
            np.testing.assert_allclose(x,a,atol=1e-15)
            np.testing.assert_allclose(y,b,atol=1e-15)

    def test_03_equal_opposite_fluxes_are_not_an_empty_local_state(self):
        r=wave_resultant(1.,1.,1.)
        self.assertEqual(r.net_power,0.)
        self.assertEqual(r.directional_power_sum,2.)
        self.assertEqual(r.pressure,2.)
        self.assertEqual(r.flow,0.)

    def test_04_pressure_cancellation_does_not_erase_flow_or_modes(self):
        r=wave_resultant(1.,-1.,4.)
        self.assertEqual(r.pressure,0.)
        self.assertEqual(r.flow,1.)
        self.assertEqual(r.directional_power_sum,2.)
        a,b=recover_waves(r.pressure,r.flow,4.)
        self.assertEqual(a,1.);self.assertEqual(b,-1.)

    def test_05_zero_full_local_pair_has_zero_directional_amplitudes(self):
        a,b=recover_waves(0.,0.,2.)
        self.assertEqual(a,0.);self.assertEqual(b,0.)

    def test_06_common_phase_change_preserves_power_not_the_complex_fields(self):
        phase=np.exp(.73j);a=1.+.2j;b=.4-.3j
        x=wave_resultant(a,b,2.);y=wave_resultant(phase*a,phase*b,2.)
        np.testing.assert_allclose(y.pressure,phase*x.pressure,atol=4e-16)
        np.testing.assert_allclose(y.flow,phase*x.flow,atol=4e-16)
        self.assertAlmostEqual(float(y.net_power),float(x.net_power))

    def test_07_net_power_is_difference_not_sum_of_directional_powers(self):
        a=np.array([1.+2j,.4j]);b=np.array([.2-1j,.8])
        r=wave_resultant(a,b,1.7)
        np.testing.assert_allclose(r.net_power,np.abs(a)**2-np.abs(b)**2,atol=9e-16)

    def test_08_relative_phase_changes_local_fields_without_changing_flux_balance(self):
        x=wave_resultant(1.,1.,1.);y=wave_resultant(1.,1j,1.)
        self.assertNotEqual(x.pressure,y.pressure)
        self.assertEqual(float(x.net_power),float(y.net_power))
        self.assertEqual(float(x.directional_power_sum),float(y.directional_power_sum))

    def test_09_invalid_impedances_are_not_repaired(self):
        for Z in (0.,-1.,np.inf,np.nan,1j,True):
            with self.assertRaises(ValueError):wave_resultant(1.,1.,Z)
            with self.assertRaises(ValueError):recover_waves(1.,1.,Z)

    def test_10_bad_local_shapes_and_nonfinite_amplitudes_are_rejected(self):
        with self.assertRaises(ValueError):wave_resultant([1.,2.],[1.],1.)
        with self.assertRaises(ValueError):recover_waves([1.,2.],1.,1.)
        with self.assertRaises(ValueError):wave_resultant(np.inf,1.,1.)

    def test_11_declared_independent_modes_are_decoded_as_one_resultant(self):
        B=np.array([[1.,1.],[1.,-1.]])/np.sqrt(2)
        c=np.array([np.exp(.3j),.7*np.exp(-.8j)])
        d=decode_modes(B,B@c)
        np.testing.assert_allclose(d.amplitudes,c,atol=4e-16)
        self.assertLessEqual(d.residual_norm,d.roundoff_allowance)

    def test_12_one_scalar_readout_cannot_resolve_two_arbitrary_modes(self):
        with self.assertRaises(ValueError):decode_modes([[1.,1.]],[0.])

    def test_13_identical_mode_signatures_do_not_gain_hidden_labels(self):
        with self.assertRaises(ValueError):decode_modes([[1.,1.],[2.,2.]],[2.,4.])

    def test_14_complex_overdetermined_consistent_readout_is_preserved(self):
        B=np.array([[1.,0.],[0.,1j],[1.,2.],[.2j,.4]])
        c=np.array([.4+.3j,-.7+.2j]);d=decode_modes(B,B@c)
        np.testing.assert_allclose(d.amplitudes,c,atol=1e-15)

    def test_15_unmodeled_readout_component_is_rejected_not_projected_away(self):
        with self.assertRaises(ValueError):decode_modes([[1.,0.],[0.,1.],[0.,0.]],[1.,2.,.01])

    def test_16_poor_conditioning_is_not_treated_as_physical_decoherence(self):
        with self.assertRaises(FloatingPointError):decode_modes(np.diag([1.,1e-11]),[1.,1e-11])
        d=decode_modes(np.diag([1.,1e-8]),[1.,1e-8])
        np.testing.assert_allclose(d.amplitudes,[1.,1.],atol=1e-15)

    def test_17_invalid_mode_shapes_limits_and_nonfinite_data_are_rejected(self):
        for B,y in (([],[]),([[1.,0.],[0.,1.]],[1.]),([[np.nan]],[1.])):
            with self.assertRaises(ValueError):decode_modes(B,y)
        for ceiling in (0.,.5,1j,np.inf):
            with self.assertRaises(ValueError):decode_modes([[1.]],[1.],condition_limit=ceiling)

    def test_18_outputs_are_readonly_and_inputs_are_not_aliases(self):
        a=np.array([1.+.2j]);b=np.array([.3j]);r=wave_resultant(a,b,1.)
        before=r.pressure.copy();a[0]=8.;b[0]=9.
        np.testing.assert_array_equal(r.pressure,before)
        with self.assertRaises(ValueError):r.pressure[0]=0.
        d=decode_modes(np.eye(2),[1.,2.])
        with self.assertRaises(ValueError):d.amplitudes[0]=0.

    def test_19_energy_coordinates_include_inertia_and_all_occupied_paths(self):
        net=reference(moving=True);rng=np.random.default_rng(11)
        x=rng.normal(size=len(energy_state(net)));trial=with_energy_state(net,x)
        self.assertAlmostEqual(trial.stored_energy,.5*float(x@x),places=13)
        self.assertGreater(trial.wave_energy,0.)
        self.assertGreater(trial.mechanical_energy,0.)

    def test_20_reference_state_roundtrip_does_not_mutate_input_or_drop_coordinates(self):
        net=reference(moving=True);net.q=np.array([.3,-.2]);before=energy_state(net).copy()
        x=np.linspace(-.4,.5,len(before));trial=with_energy_state(net,x)
        np.testing.assert_allclose(energy_state(trial),x,atol=1e-16)
        np.testing.assert_array_equal(energy_state(net),before)
        np.testing.assert_array_equal(trial.q,net.q)

    def test_21_existing_unforced_discrete_propagator_is_energy_orthogonal(self):
        T=energy_propagator(reference(moving=True))
        np.testing.assert_allclose(T.T@T,np.eye(len(T)),atol=6e-16)

    def test_22_propagator_matches_direct_existing_network_update(self):
        net=reference(moving=True);T=energy_propagator(net)
        rng=np.random.default_rng(18);x=rng.normal(size=len(T));trial=with_energy_state(net,x)
        trial.step()
        np.testing.assert_allclose(T@x,energy_state(trial),atol=9e-16)

    def test_23_two_opposed_occupied_packet_modes_keep_complex_amplitude_information(self):
        T=energy_propagator(reference(moving=True));B=np.eye(len(T))[:,[7,9]]
        # Slots are the first path's right-going and left-going occupied samples.
        c=np.array([np.exp(.31j),.7*np.exp(-1.12j)]);combined=B@c
        for _ in range(80):
            B=T@B;combined=T@combined
            d=decode_modes(B,combined)
            np.testing.assert_allclose(d.amplitudes,c,atol=2e-14)
        # B is a declared propagated reference, NOT a decomposition inferred
        # from one scalar local reading or two separately routed physical jobs.

    def test_24_nonorthogonal_complex_mode_gram_is_preserved(self):
        T=energy_propagator(reference(moving=True));rng=np.random.default_rng(19)
        B=rng.normal(size=(len(T),2))+1j*rng.normal(size=(len(T),2));gram=B.conjugate().T@B
        for _ in range(80):B=T@B
        np.testing.assert_allclose(B.conjugate().T@B,gram,atol=8e-13)

    def test_25_actual_combined_run_matches_sum_of_reference_component_runs(self):
        net=reference(moving=True);rng=np.random.default_rng(20);n=len(energy_state(net))
        x=.2*rng.normal(size=n);y=.3*rng.normal(size=n)
        a=with_energy_state(net,x);b=with_energy_state(net,y);total=with_energy_state(net,x+y)
        for _ in range(40):
            a.step();b.step();total.step()
            np.testing.assert_allclose(energy_state(total),energy_state(a)+energy_state(b),atol=2e-15)
            np.testing.assert_allclose(total.q,a.q+b.q,atol=2e-15)

    def test_26_local_interference_terms_cannot_be_dropped_from_energy_accounting(self):
        net=reference();n=len(energy_state(net));e=np.eye(n)
        x=(e[:,0]+e[:,7])/np.sqrt(2);y=(e[:,0]-e[:,7])/np.sqrt(2)
        a=with_energy_state(net,x);b=with_energy_state(net,y);total=with_energy_state(net,x+y)
        self.assertAlmostEqual(float(x@y),0.)
        self.assertAlmostEqual(total.stored_energy,a.stored_energy+b.stored_energy)
        local=lambda z:.5*z.C[0]*z.p[0]**2
        self.assertGreater(local(total),local(a)+local(b))
        self.assertAlmostEqual(total.wave_energy,0.)
        self.assertGreater(a.wave_energy+b.wave_energy,0.)

    def test_27_local_energy_spreads_without_global_energy_removal_and_can_return(self):
        t=redistribution_trace(reference(),400,observed_cavities=(0,))
        self.assertLess(float(np.min(t.observed_cavity_energy)),.1*t.total_energy[0])
        self.assertGreater(float(np.max(np.diff(t.observed_cavity_energy))),1e-5)
        np.testing.assert_allclose(t.total_energy,t.total_energy[0],atol=2e-14)

    def test_28_local_decrease_is_accounted_for_in_complementary_storage(self):
        t=redistribution_trace(reference(moving=True),120,observed_cavities=(0,))
        np.testing.assert_allclose(t.observed_cavity_energy+t.complementary_energy,t.total_energy,atol=2e-16)
        np.testing.assert_allclose(.5*np.sum(t.energy_states**2,axis=1),t.total_energy,atol=3e-16)
        np.testing.assert_allclose(t.energy_residual,0.,atol=1e-14)

    def test_29_pressure_only_control_respects_the_declared_occupied_path_delay(self):
        t=redistribution_trace(reference(),5,observed_cavities=(1,))
        np.testing.assert_array_equal(t.pressures[:3,1],np.zeros(3))
        self.assertGreater(t.pressures[3,1],0.)
        np.testing.assert_array_equal(t.pressures[:5,2],np.zeros(5))
        self.assertGreater(t.pressures[5,2],0.)

    def test_30_local_return_is_not_reported_as_entropy_or_irreversible_relaxation(self):
        t=redistribution_trace(reference(),400,observed_cavities=(0,))
        for key in ('entropy','damping','critical_speed','berry_force','stress'):
            self.assertFalse(hasattr(t,key))
        self.assertTrue(np.any(np.diff(t.observed_cavity_energy)>0.))
        self.assertTrue(np.any(np.diff(t.observed_cavity_energy)<0.))

    def test_31_traces_retain_coordinates_and_do_not_mutate_network_or_queues(self):
        net=reference(moving=True);before=deepcopy(net);x=energy_state(net).copy()
        t=redistribution_trace(net,30,observed_cavities=())
        np.testing.assert_array_equal(energy_state(net),x)
        np.testing.assert_array_equal(net.q,before.q)
        np.testing.assert_array_equal(t.observed_cavity_energy,np.zeros(31))
        self.assertGreater(np.max(np.abs(t.coordinates)),0.)
        with self.assertRaises(ValueError):t.pressures[0,0]=9.

    def test_32_invalid_steps_readouts_frames_and_budgets_do_not_drop_modes(self):
        net=reference()
        for steps in (-1,1.5,True):
            with self.assertRaises(ValueError):redistribution_trace(net,steps,observed_cavities=(0,))
        for indices in ((0,0),(5,),(True,)):
            with self.assertRaises(ValueError):redistribution_trace(net,2,observed_cavities=indices)
        for cap in (1,0,1.5,True):
            with self.assertRaises(ValueError):energy_propagator(net,max_dimension=cap)
        with self.assertRaises(ValueError):with_energy_state(net,[0.])
        with self.assertRaises(ValueError):with_energy_state(net,np.zeros(len(energy_state(net)),complex))
        bad=deepcopy(net);bad.lines[0].right.pop()
        with self.assertRaises(ValueError):energy_state(bad)
        bad=deepcopy(net);bad.lines[0].dt*=2
        with self.assertRaises(ValueError):energy_state(bad)

    def test_33_nontrivial_local_energy_change_has_both_signs_and_zero_trace(self):
        T=energy_propagator(reference());weights=np.zeros(len(T));weights[0]=1.
        d=local_energy_exchange(T,weights)
        self.assertTrue(d.resolved_two_way)
        self.assertLess(abs(d.trace),1e-15)
        self.assertLess(d.eigenvalues[0],-.01)
        self.assertGreater(d.eigenvalues[-1],.01)

    def test_34_eigenvector_witnesses_give_actual_increase_and_decrease(self):
        T=energy_propagator(reference());weights=np.zeros(len(T));weights[0]=1.
        d=local_energy_exchange(T,weights)
        for index in (0,-1):
            x=d.eigenvectors[:,index];y=T@x
            change=.5*float(np.sum(weights*(np.abs(y)**2-np.abs(x)**2)))
            self.assertAlmostEqual(change,.5*d.eigenvalues[index])
        self.assertLess(d.eigenvalues[0],0.)
        self.assertGreater(d.eigenvalues[-1],0.)

    def test_35_full_energy_and_zero_readout_do_not_invent_local_relaxation(self):
        T=energy_propagator(reference(moving=True))
        for weights in (np.zeros(len(T)),np.ones(len(T))):
            d=local_energy_exchange(T,weights)
            self.assertFalse(d.resolved_two_way)
            np.testing.assert_allclose(d.change_form,0.,atol=6e-16)

    def test_36_nonunitary_or_invalid_energy_readouts_are_rejected(self):
        with self.assertRaises(ValueError):local_energy_exchange(.9*np.eye(2),[1.,0.])
        with self.assertRaises(ValueError):local_energy_exchange(np.ones((1,2)),[1.])
        for weights in ([1.],[-.1,1.],[0.,1.1],[1j,0.],[np.nan,0.]):
            with self.assertRaises(ValueError):local_energy_exchange(np.eye(2),weights)


if __name__=='__main__':unittest.main(verbosity=2)
