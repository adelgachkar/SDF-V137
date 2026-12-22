"""Finite-displacement controls on supplied meshes, not SDF motion validation."""
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch
import unittest
import numpy as np
from pressure_volume_coupling import fan_interface_control,pressure_volume_coupling
from five_cavity_wave_network import FiveCavityWaveNetwork,CavityConnection
from finite_volume_exchange import (coupling_at,segment_volumes,finite_volume_coupling,
    finite_pressure_work,geometric_network_step)


def nonlinear_model():
    control=fan_interface_control();mesh=control.mesh
    # Normalized witnesses: common dilation and one internal centroid tent.
    # These are not the author's two physical flap angles or a chosen material.
    return pressure_volume_coupling(mesh,np.stack((mesh.vertices,control.coupling.modes[0])))


def reference(model,*,paths=False,occupied=False,dt=.05):
    q=np.array([.02,-.01]);G=coupling_at(model,q).G
    edges=tuple(CavityConnection(i,i+1,1.,2,
        (.003,-.002) if occupied else (),(-.001,.002) if occupied else ()) for i in range(4)) if paths else ()
    return FiveCavityWaveNetwork(np.ones(5),[[1.,.1],[.1,.9]],G,edges,dt,
        [.01,0.,0.,0.,0.],[.005,-.003],q)


class FiniteVolumeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model=nonlinear_model()

    def test_01_reference_configuration_recovers_instantaneous_coupling(self):
        c=coupling_at(self.model,[0.,0.])
        np.testing.assert_allclose(c.G,self.model.G,atol=2e-17)
        np.testing.assert_array_equal(c.mesh.vertices,self.model.mesh.vertices)

    def test_02_mixed_affine_modes_give_known_cubic_control_volumes(self):
        q=np.array([.13,.04]);c=coupling_at(self.model,q);s=1+q[0]
        expected=s**3*self.model.mesh.volumes.copy()
        g=np.sqrt(3)/12;expected[0]+=g*q[1]*s*s;expected[1]-=g*q[1]*s*s
        np.testing.assert_allclose(c.mesh.volumes,expected,atol=8e-17)

    def test_03_cubic_segment_identity_matches_independent_mesh_snapshots(self):
        a=np.array([.02,-.01]);b=np.array([.17,.03]);probe=segment_volumes(self.model,a,b)
        for s in (.1,.27,.51,.8):
            expected=probe.power_coefficients@np.array([1.,s,s*s,s**3])
            np.testing.assert_allclose(expected,coupling_at(self.model,a+s*(b-a)).mesh.volumes,atol=9e-17)

    def test_04_positive_bernstein_bound_is_a_sufficient_volume_check(self):
        a=np.array([0.,0.]);b=np.array([.15,.03]);probe=segment_volumes(self.model,a,b)
        self.assertTrue(probe.resolved_positive)
        for s in np.linspace(0,1,15):
            volumes=coupling_at(self.model,a+s*(b-a)).mesh.volumes
            self.assertTrue(np.all(volumes>=probe.lower_bounds-2e-16))

    def test_05_positive_endpoints_and_gauss_nodes_can_miss_interior_inversion(self):
        x=self.model.mesh.vertices;mode=x*np.array([-3.,-2.,0.])
        m=pressure_volume_coupling(self.model.mesh,np.stack((mode,np.zeros_like(mode))))
        for s in (0.,.5-.5/np.sqrt(3),.5+.5/np.sqrt(3),1.):
            self.assertTrue(np.all(coupling_at(m,[s,0.]).mesh.volumes>0.))
        probe=segment_volumes(m,[0.,0.],[1.,0.]);self.assertFalse(probe.resolved_positive)
        self.assertLess(1-5*.4+6*.4**2,0.)
        with self.assertRaises(ValueError):finite_volume_coupling(m,[0.,0.],[1.,0.])

    def test_06_failed_sufficient_bound_does_not_prove_inversion(self):
        B=np.array([[-1.9,-np.sqrt(.19),0.],[np.sqrt(.19),-1.9,0.],[0.,0.,0.]])
        mode=self.model.mesh.vertices@B.T
        m=pressure_volume_coupling(self.model.mesh,np.stack((mode,np.zeros_like(mode))))
        probe=segment_volumes(m,[0.,0.],[1.,0.]);self.assertFalse(probe.resolved_positive)
        for s in np.linspace(0,1,21):
            self.assertGreater(1-3.8*s+3.8*s*s,0.)
            self.assertTrue(np.all(coupling_at(m,[s,0.]).mesh.volumes>0.))

    def test_07_zero_segment_preserves_instantaneous_G(self):
        q=[.03,-.02];r=finite_volume_coupling(self.model,q,q)
        np.testing.assert_allclose(r.G,coupling_at(self.model,q).G,atol=3e-17)
        np.testing.assert_array_equal(r.volume_chain_residual,np.zeros(5))

    def test_08_average_gradient_satisfies_finite_volume_chain_rule(self):
        a=np.array([.02,-.01]);b=np.array([.18,.03]);r=finite_volume_coupling(self.model,a,b)
        np.testing.assert_allclose(r.G@(b-a),r.segment.end_volumes-r.segment.start_volumes,atol=8e-17)
        self.assertTrue(np.all(np.abs(r.volume_chain_residual)<=r.roundoff_allowance))

    def test_09_two_gauss_nodes_match_independent_four_node_integration(self):
        a=np.array([.02,.01]);b=np.array([.2,-.03]);r=finite_volume_coupling(self.model,a,b)
        nodes,weights=np.polynomial.legendre.leggauss(4);G=np.zeros_like(r.G)
        for s,w in zip((nodes+1)/2,weights/2):G+=w*coupling_at(self.model,a+s*(b-a)).G
        np.testing.assert_allclose(r.G,G,atol=2e-16)

    def test_10_reversing_a_segment_preserves_average_gradient(self):
        a=[.02,.01];b=[.2,-.03]
        np.testing.assert_allclose(finite_volume_coupling(self.model,a,b).G,
            finite_volume_coupling(self.model,b,a).G,atol=1e-16)

    def test_11_frozen_or_one_midpoint_gradient_is_not_exact_for_cubic_volume(self):
        a=np.array([0.,0.]);b=np.array([.2,0.]);delta=coupling_at(self.model,b).mesh.volumes-self.model.mesh.volumes
        frozen=coupling_at(self.model,a).G@(b-a);mid=coupling_at(self.model,(a+b)/2).G@(b-a)
        self.assertGreater(np.linalg.norm(delta-frozen),.01)
        self.assertGreater(np.linalg.norm(delta-mid),1e-4)

    def test_12_finite_mechanical_and_compression_work_cancel(self):
        r=finite_pressure_work(self.model,[0.,0.],[.1,.02],[1.,.2,-.1,.3,.5])
        self.assertLess(abs(r.residual),2e-16)
        self.assertAlmostEqual(r.mechanical_work,-r.compression_work)

    def test_13_finite_work_uses_combined_pressure_not_separate_jobs(self):
        p=np.array([1.,.2,.1,.3,.4]);t=np.array([-.2,.3,.1,-.1,.5]);a=[.01,.02];b=[.1,-.02]
        r=finite_pressure_work(self.model,a,b,p+t)
        x=finite_pressure_work(self.model,a,b,p);y=finite_pressure_work(self.model,a,b,t)
        np.testing.assert_allclose(r.generalized_force,x.generalized_force+y.generalized_force,atol=2e-16)

    def test_14_reversed_finite_displacement_reverses_signed_work(self):
        p=np.ones(5);a=[.01,.02];b=[.1,-.02]
        x=finite_pressure_work(self.model,a,b,p);y=finite_pressure_work(self.model,b,a,p)
        self.assertAlmostEqual(x.mechanical_work,-y.mechanical_work)

    def test_15_rigid_translation_control_has_zero_finite_volume_work(self):
        mode=np.tile([.1,.2,-.3],(10,1));m=pressure_volume_coupling(self.model.mesh,np.stack((mode,np.zeros_like(mode))))
        r=finite_pressure_work(m,[0.,0.],[.2,.1],np.ones(5))
        self.assertLess(abs(r.mechanical_work),3e-17)
        self.assertLess(abs(r.compression_work),1e-16)

    def test_16_internal_tent_family_retains_stage29_constant_G(self):
        model=fan_interface_control().coupling
        r=finite_volume_coupling(model,[0.,0.],[.03,-.02])
        np.testing.assert_allclose(r.G,model.G,atol=5e-17)
        self.assertEqual(coupling_at(model,[.03,-.02]).constraint_residual,0.)

    def test_17_invalid_configurations_do_not_get_repaired(self):
        for q in ([.1],[np.nan,0.],[.1j,0.]):
            with self.assertRaises(ValueError):coupling_at(self.model,q)
        with self.assertRaises(ValueError):coupling_at(self.model,[-2.,0.])

    def test_18_invalid_models_and_pressure_shapes_are_rejected(self):
        with self.assertRaises(ValueError):coupling_at(None,[0.,0.])
        with self.assertRaises(ValueError):finite_volume_coupling(None,[0.,0.],[.1,0.])
        with self.assertRaises(ValueError):finite_pressure_work(self.model,[0.,0.],[.1,0.],[1.])

    def test_19_constant_G_step_matches_existing_unchanged_solver(self):
        model=fan_interface_control().coupling;old=reference(model,paths=True)
        direct=deepcopy(old);direct.step();r=geometric_network_step(model,old)
        np.testing.assert_allclose(r.network.p,direct.p,atol=3e-18)
        np.testing.assert_allclose(r.network.v,direct.v,atol=3e-18)
        np.testing.assert_allclose(r.network.q,direct.q,atol=3e-18)

    def test_20_nonlinear_step_checks_geometry_compression_momentum_and_energy(self):
        net=reference(self.model);r=geometric_network_step(self.model,net)
        self.assertLess(np.max(np.abs(r.nonlinear_residual)),1e-14)
        self.assertLess(np.max(np.abs(r.compression_balance_residual)),3e-16)
        self.assertLess(np.max(np.abs(r.momentum_balance_residual)),1e-17)
        self.assertLess(abs(r.energy_residual),1e-18)

    def test_21_energy_conservation_alone_misses_frozen_geometry_compression_error(self):
        net=reference(self.model,dt=.25);net.v=np.array([.2,.03]);frozen=deepcopy(net);frozen.step()
        delta=coupling_at(self.model,frozen.q).mesh.volumes-coupling_at(self.model,net.q).mesh.volumes
        frozen_error=net.C*(frozen.p-net.p)+delta
        self.assertLess(abs(frozen.stored_energy-net.stored_energy),1e-16)
        self.assertGreater(np.linalg.norm(frozen_error),1e-4)
        r=geometric_network_step(self.model,net)
        self.assertLess(np.linalg.norm(r.compression_balance_residual),4e-16)

    def test_22_all_preexisting_occupied_path_samples_are_kept_in_trials(self):
        net=reference(self.model,paths=True,occupied=True);r=geometric_network_step(self.model,net)
        self.assertAlmostEqual(r.network.stored_energy,net.stored_energy,places=16)
        np.testing.assert_array_equal(r.network.lines[0].right[0],net.lines[0].right[1])
        np.testing.assert_array_equal(r.network.lines[0].left[0],net.lines[0].left[1])

    def test_23_successful_step_never_mutates_input_state_or_queues(self):
        net=reference(self.model,paths=True,occupied=True);old=deepcopy(net)
        geometric_network_step(self.model,net)
        for key in ('p','q','v','G','A'):np.testing.assert_array_equal(getattr(net,key),getattr(old,key))
        for a,b in zip(net.lines,old.lines):
            self.assertEqual(a.right,b.right);self.assertEqual(a.left,b.left)

    def test_24_supplied_external_sources_are_counted_once(self):
        net=reference(self.model,paths=True);u=np.array([.001,0.,0.,0.,0.]);f=np.array([.002,-.001])
        r=geometric_network_step(self.model,net,volume_sources=u,other_forces=f)
        expected=net.dt*(r.midpoint_step.midpoint_pressures@u+r.midpoint_step.midpoint_velocities@f)
        self.assertAlmostEqual(r.midpoint_step.external_work,expected,places=18)
        self.assertLess(abs(r.energy_residual),1e-18)
        self.assertLess(np.max(np.abs(r.compression_balance_residual)),3e-16)

    def test_25_repeated_nonlinear_steps_keep_explicit_configuration(self):
        net=reference(self.model);initial=net.stored_energy;oldG=net.G.copy()
        for _ in range(30):
            r=geometric_network_step(self.model,net);net=r.network
            self.assertTrue(r.finite_coupling.segment.resolved_positive)
            self.assertLess(abs(net.stored_energy-initial),3e-18)
        self.assertGreater(np.linalg.norm(coupling_at(self.model,net.q).G-oldG),1e-4)

    def test_26_sealed_fluid_content_plus_actual_volume_is_conserved(self):
        net=reference(self.model);constant=net.C*net.p+coupling_at(self.model,net.q).mesh.volumes
        for _ in range(30):
            net=geometric_network_step(self.model,net).network
            np.testing.assert_allclose(net.C*net.p+coupling_at(self.model,net.q).mesh.volumes,constant,atol=8e-16)

    def test_27_closed_paths_keep_total_cavity_mechanical_and_wave_energy(self):
        net=reference(self.model,paths=True,occupied=True);initial=net.stored_energy
        self.assertGreater(net.wave_energy,0.)
        for _ in range(10):
            net=geometric_network_step(self.model,net).network
            self.assertLess(abs(net.stored_energy-initial),3e-18)

    def test_28_solver_failure_returns_no_modified_or_projected_state(self):
        net=reference(self.model);before=deepcopy(net)
        failure=SimpleNamespace(success=False,message='declared test failure')
        with patch('finite_volume_exchange.root',return_value=failure):
            with self.assertRaises(RuntimeError):geometric_network_step(self.model,net)
        np.testing.assert_array_equal(net.q,before.q);np.testing.assert_array_equal(net.p,before.p)

    def test_29_invalid_initial_geometry_stops_before_state_advance(self):
        net=reference(self.model);net.q=np.array([-2.,0.]);before=net.q.copy()
        with self.assertRaises(ValueError):geometric_network_step(self.model,net)
        np.testing.assert_array_equal(net.q,before)

    def test_30_invalid_solver_options_or_input_dimensions_are_rejected(self):
        net=reference(self.model)
        for budget in (0,True,1.5):
            with self.assertRaises(ValueError):geometric_network_step(self.model,net,max_evaluations=budget)
        for tolerance in (0.,True,np.inf,1j):
            with self.assertRaises(ValueError):geometric_network_step(self.model,net,solve_tolerance=tolerance)
        with self.assertRaises(ValueError):geometric_network_step(None,net)
        with self.assertRaises(ValueError):geometric_network_step(self.model,net,volume_sources=[1.])

    def test_31_step_average_G_is_not_mislabeled_as_instantaneous_G(self):
        net=reference(self.model);r=geometric_network_step(self.model,net)
        self.assertGreater(np.linalg.norm(r.network.G-coupling_at(self.model,r.network.q).G),1e-5)
        np.testing.assert_allclose(r.network.G,r.finite_coupling.G,atol=3e-15)

    def test_32_readouts_are_readonly_and_reference_mesh_stays_unchanged(self):
        before=self.model.mesh.vertices.copy();r=geometric_network_step(self.model,reference(self.model))
        for a in (r.nonlinear_residual,r.compression_balance_residual,r.finite_coupling.G,
                  r.finite_coupling.segment.bernstein_coefficients):
            with self.assertRaises(ValueError):a.flat[0]=9.
        np.testing.assert_array_equal(self.model.mesh.vertices,before)


if __name__=='__main__':unittest.main(verbosity=2)
