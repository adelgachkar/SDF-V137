"""Exact causal environment controls; no SDF material validation is implied."""
import unittest
import numpy as np
from five_cavity_wave_network import (FiveCavityWaveNetwork,CavityConnection,
                                     reference_opening_coupling)
from coherent_resultant_probe import energy_state,energy_propagator,decode_modes
from environment_memory_probe import (partition_propagator,split_state,join_state,
    exchange_readout,memory_kernels,memory_trace,restore_environment,
    fresh_environment_control)


def reference(moving=False):
    edges=tuple(CavityConnection(i,i+1,1.,2) for i in range(4))
    G=reference_opening_coupling(.2) if moving else np.zeros((5,2))
    return FiveCavityWaveNetwork(np.ones(5),[[1.2,.1],[.1,.9]],G,
        edges,.125,[1.,0.,0.,0.,0.],[0.,0.],[0.,0.])


def rotation(theta=.4):
    c=np.cos(theta);s=np.sin(theta)
    return np.array([[c,-s],[s,c]])


def full_history(U,initial,steps):
    states=[np.array(initial,dtype=complex)]
    for _ in range(steps):states.append(U@states[-1])
    return np.asarray(states)


class EnvironmentMemoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.T=energy_propagator(reference());cls.Tmoving=energy_propagator(reference(True))
        cls.p=partition_propagator(cls.T,(0,))

    def test_01_blocks_reassemble_exact_original_operator_under_permutation(self):
        p=partition_propagator(self.Tmoving,(5,0,7))
        indices=p.local_indices+p.environment_indices
        np.testing.assert_array_equal(np.block([[p.A,p.B],[p.C,p.D]]),self.Tmoving[np.ix_(indices,indices)])

    def test_02_local_order_and_every_complementary_coordinate_are_retained(self):
        p=partition_propagator(self.T,(7,0,5))
        self.assertEqual(p.local_indices,(7,0,5))
        self.assertEqual(p.environment_indices,tuple(i for i in range(23) if i not in (7,0,5)))
        self.assertEqual(len(p.A)+len(p.D),len(self.T))

    def test_03_partition_is_readonly_and_copies_input(self):
        U=rotation();p=partition_propagator(U,(0,));before=p.U.copy();U[:]=0.
        np.testing.assert_array_equal(p.U,before)
        for a in (p.U,p.A,p.B,p.C,p.D):
            with self.assertRaises(ValueError):a.flat[0]=9.

    def test_04_invalid_nonunitary_and_nonfinite_operators_are_rejected(self):
        for U in ([],np.ones((2,3)),.9*np.eye(2),[[np.nan]],[[np.inf]]):
            with self.assertRaises(ValueError):partition_propagator(U,(0,))

    def test_05_invalid_observation_indices_do_not_delete_or_duplicate_modes(self):
        for indices in ((),(0,0),(True,),(0.,),(-1,),(2,)):
            with self.assertRaises(ValueError):partition_propagator(np.eye(2),indices)

    def test_06_split_join_preserves_complex_full_state_and_coordinate_order(self):
        p=partition_propagator(self.T,(7,0,5));rng=np.random.default_rng(40)
        z=rng.normal(size=23)+1j*rng.normal(size=23);x,y=split_state(p,z)
        np.testing.assert_array_equal(join_state(p,x,y),z)

    def test_07_split_join_reject_incomplete_or_nonfinite_states(self):
        with self.assertRaises(ValueError):split_state(self.p,[1.])
        with self.assertRaises(ValueError):join_state(self.p,[np.nan],np.zeros(22))
        with self.assertRaises(ValueError):join_state(self.p,[1.],np.zeros(21))

    def test_08_one_block_step_matches_full_unitary_evolution(self):
        p=partition_propagator(self.Tmoving,(0,5,6));rng=np.random.default_rng(41)
        z=rng.normal(size=23)+1j*rng.normal(size=23);x,y=split_state(p,z)
        r=exchange_readout(p,x,y)
        np.testing.assert_allclose(join_state(p,r.local_next,r.environment_next),p.U@z,atol=5e-16)

    def test_09_empty_environment_local_loss_equals_export_to_complement(self):
        p=self.p;r=exchange_readout(p,[1.],np.zeros(22))
        self.assertGreater(r.empty_environment_loss,0.)
        self.assertAlmostEqual(r.local_after-r.local_before,-r.empty_environment_loss)
        self.assertEqual(r.environment_response_energy,0.)
        self.assertEqual(r.interference,0.)
        self.assertLess(abs(r.local_identity_residual),2e-16)

    def test_10_initial_environment_can_supply_energy_to_zero_local_state(self):
        p=self.p;y=p.B.conjugate().T[:,0];r=exchange_readout(p,[0.],y)
        self.assertGreater(r.local_after,0.)
        self.assertAlmostEqual(r.local_after,r.environment_response_energy)
        self.assertEqual(r.empty_environment_loss,0.)
        self.assertEqual(r.interference,0.)

    def test_11_environment_phase_reverses_interference_without_changing_initial_energies(self):
        p=self.p;y=p.B.conjugate().T[:,0]
        plus=exchange_readout(p,[1.],y);minus=exchange_readout(p,[1.],-y)
        self.assertAlmostEqual(plus.environment_before,minus.environment_before)
        self.assertAlmostEqual(plus.environment_response_energy,minus.environment_response_energy)
        self.assertGreater(plus.interference,0.)
        self.assertLess(minus.interference,0.)
        self.assertGreater(plus.local_after,minus.local_after)
        self.assertLess(abs(plus.local_identity_residual),3e-16)
        self.assertLess(abs(minus.local_identity_residual),3e-16)

    def test_12_local_and_environment_budget_is_conserved_for_mixed_states(self):
        p=partition_propagator(self.Tmoving,(0,5,6,7));rng=np.random.default_rng(42)
        for _ in range(12):
            z=.2*(rng.normal(size=23)+1j*rng.normal(size=23));x,y=split_state(p,z)
            r=exchange_readout(p,x,y)
            self.assertLess(abs(r.total_energy_residual),1e-15)
            self.assertLess(abs(r.local_identity_residual),4e-16)

    def test_13_kernels_match_closed_form_two_coordinate_rotation(self):
        theta=.4;p=partition_propagator(rotation(theta),(0,));K=memory_kernels(p,12)
        expected=-np.sin(theta)**2*np.cos(theta)**np.arange(12)
        np.testing.assert_allclose(K[:,0,0],expected,atol=6e-17)

    def test_14_zero_kernel_horizon_preserves_declared_array_dimensions(self):
        p=partition_propagator(self.T,(0,1));K=memory_kernels(p,0)
        self.assertEqual(K.shape,(0,2,2));self.assertFalse(K.flags.writeable)

    def test_15_kernel_limits_reject_requests_without_silent_truncation(self):
        for count in (-1,True,1.2):
            with self.assertRaises(ValueError):memory_kernels(self.p,count)
        p=partition_propagator(self.T,(0,1))
        with self.assertRaises(ValueError):memory_kernels(p,3,max_entries=11)
        with self.assertRaises(ValueError):memory_kernels(p,1,max_entries=0)
        self.assertEqual(memory_kernels(p,3,max_entries=12).shape,(3,2,2))

    def test_16_zero_time_trace_contains_initial_state_only(self):
        t=memory_trace(self.p,[1.],np.zeros(22),0)
        np.testing.assert_array_equal(t.local_states,[[1.]])
        self.assertEqual(t.kernels.shape,(0,1,1))
        self.assertEqual(t.initial_environment_forcing.shape,(0,1))

    def test_17_first_step_uses_initial_environment_and_no_past_history(self):
        p=self.p;y=p.B.conjugate().T[:,0];t=memory_trace(p,[1.],y,1)
        np.testing.assert_allclose(t.local_states[1],p.A@np.array([1.])+p.B@y,atol=1e-16)
        self.assertEqual(len(t.kernels),0)

    def test_18_memory_equation_matches_general_complex_unitary_reference(self):
        rng=np.random.default_rng(43);raw=rng.normal(size=(5,5))+1j*rng.normal(size=(5,5))
        U=np.linalg.qr(raw)[0];p=partition_propagator(U,(3,1))
        z=rng.normal(size=5)+1j*rng.normal(size=5);x,y=split_state(p,z)
        t=memory_trace(p,x,y,60);whole=full_history(U,z,60)
        np.testing.assert_allclose(t.local_states,whole[:,list(p.local_indices)],atol=8e-15)

    def test_19_memory_prediction_matches_actual_original_network_for_400_steps(self):
        net=reference();z=energy_state(net);x,y=split_state(self.p,z)
        t=memory_trace(self.p,x,y,400)
        actual=[net.p[0]]
        for _ in range(400):net.step();actual.append(net.p[0])
        np.testing.assert_allclose(t.local_states[:,0],actual,atol=2e-14)

    def test_20_nonzero_mechanical_coupling_and_occupied_paths_are_not_omitted(self):
        net=reference(True);p=partition_propagator(self.Tmoving,tuple(range(7)));z=energy_state(net)
        x,y=split_state(p,z);t=memory_trace(p,x,y,80);env=restore_environment(p,t.local_states,y)
        for n in range(81):
            np.testing.assert_allclose(join_state(p,t.local_states[n],env[n]),energy_state(net),atol=2e-15)
            if n<80:net.step()

    def test_21_nonzero_initial_environment_forcing_matches_full_evolution(self):
        rng=np.random.default_rng(44);z=.3*rng.normal(size=23);x,y=split_state(self.p,z)
        t=memory_trace(self.p,x,y,90);whole=full_history(self.T,z,90)
        np.testing.assert_allclose(t.local_states[:,0],whole[:,0],atol=3e-15)
        self.assertGreater(float(np.max(np.abs(t.initial_environment_forcing))),0.)

    def test_22_omitting_initial_environment_is_a_different_prediction(self):
        p=partition_propagator(rotation(),(0,))
        correct=memory_trace(p,[0.],[1.],10);omitted=memory_trace(p,[0.],[0.],10)
        self.assertGreater(float(np.linalg.norm(correct.local_states-omitted.local_states)),.5)
        np.testing.assert_array_equal(omitted.local_states,np.zeros((11,1)))

    def test_23_fresh_environment_control_accounts_for_its_discarded_energy(self):
        c=fresh_environment_control(self.p,[1.],100)
        E=.5*np.sum(np.abs(c.local_states)**2,axis=1)
        self.assertTrue(np.all(np.diff(E)<=0.))
        self.assertTrue(np.all(c.discarded_per_step.real>=0.))
        np.testing.assert_allclose(E+c.discarded_cumulative,.5,atol=8e-16)
        np.testing.assert_allclose(c.energy_ledger_residual,0.,atol=8e-16)

    def test_24_same_closed_network_returns_energy_unlike_fresh_environment_control(self):
        t=memory_trace(self.p,[1.],np.zeros(22),180)
        c=fresh_environment_control(self.p,[1.],180)
        observed=.5*np.abs(t.local_states[:,0])**2
        self.assertGreater(observed[178],.19)
        self.assertLess(.5*abs(c.local_states[178,0])**2,1e-18)
        self.assertGreater(observed[178]-observed[177],.08)

    def test_25_first_memory_return_is_after_the_declared_round_trip(self):
        K=memory_kernels(self.p,6)
        np.testing.assert_array_equal(K[:3],np.zeros((3,1,1)))
        self.assertGreater(abs(K[3,0,0]),0.)
        actual=memory_trace(self.p,[1.],np.zeros(22),6)
        control=fresh_environment_control(self.p,[1.],6)
        np.testing.assert_allclose(actual.local_states[:5],control.local_states[:5],atol=2e-16)
        self.assertGreater(abs(actual.local_states[5,0]-control.local_states[5,0]),1e-3)
        # Move the observation boundary: all 5 pressures and 2 velocities
        # are now explicit, while all 16 occupied path samples remain hidden.
        p7=partition_propagator(self.T,tuple(range(7)));K7=memory_kernels(p7,3)
        np.testing.assert_array_equal(K7[0],np.zeros((7,7)))
        self.assertGreater(np.linalg.norm(K7[1]),0.)
        initial=energy_state(reference());x7,y7=split_state(p7,initial)
        t7=memory_trace(p7,x7,y7,80)
        t1=memory_trace(self.p,[1.],np.zeros(22),80)
        np.testing.assert_allclose(t7.local_states[:,0],t1.local_states[:,0],atol=4e-15)

    def test_26_observing_the_entire_space_needs_no_environment_or_memory(self):
        p=partition_propagator(rotation(),(1,0));x=np.array([.2j,.3])
        t=memory_trace(p,x,[],20);env=restore_environment(p,t.local_states,[])
        whole=full_history(p.A,x,20);c=fresh_environment_control(p,x,20)
        np.testing.assert_allclose(t.local_states,whole,atol=2e-16)
        np.testing.assert_allclose(c.local_states,whole,atol=2e-16)
        np.testing.assert_array_equal(t.kernels,np.zeros((19,2,2)))
        np.testing.assert_array_equal(c.discarded_cumulative,np.zeros(21))
        self.assertEqual(env.shape,(21,0))

    def test_27_uncoupled_environment_is_retained_without_inventing_feedback(self):
        U=np.diag([1.,np.exp(.3j)]);p=partition_propagator(U,(0,))
        t=memory_trace(p,[1.],[2j],20);env=restore_environment(p,t.local_states,[2j])
        np.testing.assert_array_equal(t.local_states,np.ones((21,1)))
        np.testing.assert_array_equal(t.kernels,np.zeros((19,1,1)))
        np.testing.assert_allclose(np.abs(env[:,0]),2.,atol=1e-15)

    def test_28_unseen_persistent_environment_mode_is_not_deleted(self):
        U=np.eye(3);U[:2,:2]=rotation();p=partition_propagator(U,(0,))
        t=memory_trace(p,[0.],[0.,1.],40);env=restore_environment(p,t.local_states,[0.,1.])
        np.testing.assert_array_equal(t.local_states,np.zeros((41,1)))
        np.testing.assert_array_equal(env[:,1],np.ones(41))
        self.assertAlmostEqual(np.linalg.norm(p.D,ord=2),1.)
        np.testing.assert_allclose(t.kernels[:,0,0],-np.sin(.4)**2*np.cos(.4)**np.arange(39),atol=6e-17)

    def test_29_decaying_memory_kernel_alone_does_not_imply_local_relaxation(self):
        p=partition_propagator(rotation(),(0,));t=memory_trace(p,[1.],[0.],80)
        np.testing.assert_allclose(t.local_states[:,0],np.cos(.4*np.arange(81)),atol=2e-14)
        self.assertLess(abs(t.kernels[-1,0,0]),.001)
        self.assertGreater(float(np.max(np.abs(t.local_states[-20:,0]))),.99)

    def test_30_bad_history_requests_and_state_dimensions_are_rejected(self):
        for steps in (-1,True,1.5):
            with self.assertRaises(ValueError):memory_trace(self.p,[1.],np.zeros(22),steps)
            with self.assertRaises(ValueError):fresh_environment_control(self.p,[1.],steps)
        with self.assertRaises(ValueError):memory_trace(self.p,[1.],np.zeros(22),3,max_steps=2)
        with self.assertRaises(ValueError):fresh_environment_control(self.p,[1.],3,max_steps=2)
        with self.assertRaises(ValueError):memory_trace(self.p,[1.],[],1)
        with self.assertRaises(ValueError):memory_trace(self.p,[np.nan],np.zeros(22),1)
        with self.assertRaises(ValueError):memory_trace(self.p,[1.],np.zeros(22),3,max_entries=1)

    def test_31_environment_restoration_rejects_missing_or_wrong_local_history(self):
        for local in ([],np.zeros((0,1)),np.zeros((2,2)),[[np.nan]]):
            with self.assertRaises(ValueError):restore_environment(self.p,local,np.zeros(22))
        t=memory_trace(self.p,[1.],np.zeros(22),2)
        with self.assertRaises(ValueError):restore_environment(self.p,t.local_states,np.zeros(21))
        with self.assertRaises(ValueError):t.local_states[0,0]=0.

    def test_32_complex_component_information_survives_exact_environment_elimination(self):
        p=self.p;B=np.eye(23)[:,[7,9]].astype(complex)
        c=np.array([np.exp(.31j),.7*np.exp(-1.12j)]);z=B@c;x,y=split_state(p,z)
        t=memory_trace(p,x,y,60);env=restore_environment(p,t.local_states,y)
        for n in range(61):
            restored=join_state(p,t.local_states[n],env[n])
            np.testing.assert_allclose(decode_modes(B,restored).amplitudes,c,atol=2e-14)
            self.assertAlmostEqual(.5*float(np.vdot(restored,restored).real),.5*float(np.vdot(c,c).real),places=13)
            B=p.U@B


if __name__=='__main__':unittest.main(verbosity=2)
