"""Analytic distributed-loading controls, not physical SDF crystal coordinates."""
import itertools
import unittest
import numpy as np
from scipy.linalg import expm
from whole_crystal_compatibility import skew,pressure_wrench
from fabric_loading_probe import (affine_rate_probe,pair_length_rates,
    finite_pair_changes,distributed_work_probe)

# Face centroids of a unit cube with unit face areas; NOT a lattice placement.
X=.5*np.vstack((np.eye(3),-np.eye(3)))
PAIRS=tuple(itertools.combinations(range(6),2))


def affine(L,V=(0.,0.,0.)):
    return X@np.asarray(L).T+np.asarray(V)


class FabricLoadingTests(unittest.TestCase):
    def test_01_uniform_translation_has_zero_affine_deformation(self):
        k=affine_rate_probe(X,np.tile([2.,-3.,1.],(6,1)))
        np.testing.assert_allclose(k.symmetric_rate,0.,atol=2e-15)
        np.testing.assert_allclose(k.nonaffine_residual,0.,atol=2e-15)
        np.testing.assert_allclose(k.center_velocity,[2.,-3.,1.],atol=2e-15)
    def test_02_spatially_nonuniform_rigid_rotation_is_not_strain(self):
        omega=np.array([.2,-.3,.4]);u=np.cross(omega,X)
        self.assertGreater(np.max(np.linalg.norm(u-u.mean(axis=0),axis=1)),0.)
        k=affine_rate_probe(X,u)
        np.testing.assert_allclose(k.symmetric_rate,0.,atol=3e-16)
        np.testing.assert_allclose(k.angular_velocity,omega,atol=3e-16)
        np.testing.assert_allclose(pair_length_rates(X,u,PAIRS),0.,atol=1e-16)
    def test_03_homogeneous_affine_compression_is_deformation(self):
        k=affine_rate_probe(X,-.1*X)
        np.testing.assert_allclose(k.symmetric_rate,-.1*np.eye(3),atol=2e-16)
        self.assertGreater(np.linalg.norm(k.symmetric_rate),.1)
    def test_04_general_gradient_splits_into_symmetric_rate_and_spin(self):
        L=np.array([[.1,.2,-.3],[.4,-.2,.5],[.1,-.1,.3]])
        k=affine_rate_probe(X,affine(L,[.2,-.3,.1]))
        np.testing.assert_allclose(k.gradient,L,atol=4e-16)
        np.testing.assert_allclose(k.symmetric_rate,(L+L.T)/2,atol=4e-16)
        np.testing.assert_allclose(k.spin,(L-L.T)/2,atol=4e-16)
        np.testing.assert_allclose(k.nonaffine_residual,0.,atol=4e-16)
    def test_05_adding_a_common_velocity_does_not_create_shape_rate(self):
        L=np.diag([.1,-.2,.3]);u=affine(L)
        a=affine_rate_probe(X,u);b=affine_rate_probe(X,u+[2.,-3.,4.])
        np.testing.assert_allclose(b.symmetric_rate,a.symmetric_rate,atol=3e-15)
        np.testing.assert_allclose(b.angular_velocity,a.angular_velocity,atol=3e-15)
    def test_06_geometry_conditioning_length_does_not_change_gradient(self):
        L=np.array([[.1,.2,0.],[-.1,.3,.2],[0.,.1,-.3]])
        for length in (.1,1.,10.):
            k=affine_rate_probe(X,affine(L,[.3,.1,-.2]),length_scale=length)
            np.testing.assert_allclose(k.gradient,L,atol=1e-15)
    def test_07_pressure_force_and_torque_cancel_but_force_moment_does_not(self):
        p=2.;f=-2*p*X;d=distributed_work_probe(X,f,np.zeros_like(X))
        np.testing.assert_array_equal(d.force,np.zeros(3))
        np.testing.assert_array_equal(d.torque,np.zeros(3))
        np.testing.assert_array_equal(d.symmetric_force_moment,-p*np.eye(3))
        self.assertEqual(d.total_power,0.)
    def test_08_uniform_pressure_does_work_on_a_compression_mode(self):
        p=2.;s=.1;d=distributed_work_probe(X,-2*p*X,-s*X)
        self.assertAlmostEqual(d.total_power,3*p*s)
        self.assertAlmostEqual(d.affine_deformation_power,3*p*s)
        self.assertLess(abs(d.rotation_power)+abs(d.translation_power),1e-15)
    def test_09_same_force_and_torque_do_not_determine_deformation_work(self):
        f0=np.tile([1.,2.,3.],(6,1));u=-.1*X
        a=distributed_work_probe(X,f0,u);b=distributed_work_probe(X,f0-4*X,u)
        np.testing.assert_array_equal(a.force,b.force)
        np.testing.assert_array_equal(a.torque,b.torque)
        self.assertAlmostEqual(a.total_power,0.)
        self.assertAlmostEqual(b.total_power,.6)
    def test_10_uniform_pressure_does_no_work_on_rigid_motion(self):
        u=np.cross([.2,-.3,.1],X)+[.4,.1,-.2]
        d=distributed_work_probe(X,-4*X,u)
        self.assertLess(abs(d.total_power),1e-15)
        self.assertLess(abs(d.affine_deformation_power),2e-15)
    def test_11_reversing_deformation_reverses_work_not_an_assigned_heat(self):
        positive=distributed_work_probe(X,-4*X,-.1*X)
        negative=distributed_work_probe(X,-4*X,.1*X)
        self.assertAlmostEqual(positive.affine_deformation_power,.6)
        self.assertAlmostEqual(negative.affine_deformation_power,-.6)
    def test_12_distributed_pressure_wrench_matches_stage25(self):
        w=pressure_wrench(X,2*X,np.ones(6),2*np.ones(6))
        d=distributed_work_probe(X,-4*X,-.1*X)
        np.testing.assert_array_equal(d.force,w.force)
        np.testing.assert_array_equal(d.torque,w.torque)
    def test_13_nonaffine_internal_mode_is_not_erased_by_affine_fit(self):
        u=np.zeros_like(X);u[[0,3],2]=1.;u[[1,4],2]=-1.
        k=affine_rate_probe(X,u)
        np.testing.assert_allclose(k.gradient,0.,atol=5e-16)
        self.assertGreater(np.linalg.norm(k.nonaffine_residual),1.9)
        np.testing.assert_allclose(k.fitted_velocities+k.nonaffine_residual,u,atol=1e-16)
    def test_14_nonaffine_work_can_be_invisible_to_force_torque_and_affine_moment(self):
        u=np.zeros_like(X);u[[0,3],2]=1.;u[[1,4],2]=-1.
        d=distributed_work_probe(X,u,u)
        np.testing.assert_array_equal(d.force,np.zeros(3))
        np.testing.assert_array_equal(d.torque,np.zeros(3))
        np.testing.assert_array_equal(d.symmetric_force_moment,np.zeros((3,3)))
        self.assertAlmostEqual(d.total_power,4.)
        self.assertAlmostEqual(d.nonaffine_power,4.)
    def test_15_all_four_work_channels_reconstruct_direct_work(self):
        L=np.array([[.1,.3,0.],[-.1,-.2,.2],[.1,0.,.4]])
        u=affine(L,[.4,.2,-.3]);u[[0,3],2]+=.7;u[[1,4],2]-=.7
        f=np.array([[.1,.3,.5],[-.2,.6,.8],[.4,.1,-.5],[.7,-.4,.9],[-.2,.5,-.6],[.3,.9,.2]])
        d=distributed_work_probe(X,f,u)
        self.assertAlmostEqual(d.total_power,np.sum(f*u))
        self.assertLessEqual(abs(d.reconstruction_residual),d.roundoff_allowance)
        self.assertAlmostEqual(d.total_power,d.translation_power+d.rotation_power+d.affine_deformation_power+d.nonaffine_power)
    def test_16_spatial_rotation_covariance(self):
        Q=np.array([[0.,0.,1.],[1.,0.,0.],[0.,1.,0.]])
        L=np.array([[.1,.2,0.],[-.3,-.2,.4],[.1,.2,.3]])
        u=affine(L,[.2,.3,.1]);a=affine_rate_probe(X,u);b=affine_rate_probe(X@Q.T,u@Q.T)
        np.testing.assert_allclose(b.symmetric_rate,Q@a.symmetric_rate@Q.T,atol=5e-16)
        np.testing.assert_allclose(b.angular_velocity,Q@a.angular_velocity,atol=5e-16)
    def test_17_work_channels_do_not_depend_on_global_origin(self):
        f=-4*X+[.1,.2,.3];u=affine(np.diag([-.1,.2,.3]),[.2,.1,.4])
        a=distributed_work_probe(X,f,u);b=distributed_work_probe(X+[3.,-2.,1.],f,u)
        for name in ('total_power','translation_power','rotation_power','affine_deformation_power','nonaffine_power'):
            self.assertAlmostEqual(getattr(a,name),getattr(b,name),places=13)
    def test_18_coplanar_data_do_not_invent_a_missing_3D_gradient(self):
        p=np.array([[0.,0.,0.],[1.,0.,0.],[1.,1.,0.],[0.,1.,0.]])
        with self.assertRaises(ValueError):affine_rate_probe(p,np.zeros_like(p))
        with self.assertRaises(ValueError):affine_rate_probe([[0.,0.,0.]],[[0.,0.,0.]])
    def test_19_pair_readouts_remain_available_on_a_planar_fabric_control(self):
        p=np.array([[0.,0.,0.],[1.,0.,0.],[1.,1.,0.],[0.,1.,0.]])
        u=np.column_stack((p[:,1],np.zeros(4),np.zeros(4)))
        edges=((0,1),(1,2),(2,3),(3,0))
        np.testing.assert_array_equal(pair_length_rates(p,u,edges),np.zeros(4))
        self.assertGreater(abs(pair_length_rates(p,u,((0,2),))[0]),.7)
    def test_20_instantaneous_rotation_is_not_a_finite_Euler_certificate(self):
        omega=np.array([0.,0.,1.]);u=np.cross(omega,X);dt=.1
        np.testing.assert_allclose(pair_length_rates(X,u,PAIRS),0.,atol=1e-16)
        self.assertGreater(np.linalg.norm(finite_pair_changes(X,X+dt*u,PAIRS)),.001)
    def test_21_exact_finite_rigid_motion_preserves_pair_lengths(self):
        Q=expm(skew([.1,-.2,.3]));y=X@Q.T+[.1,.4,-.2]
        np.testing.assert_allclose(finite_pair_changes(X,y,PAIRS),0.,atol=3e-16)
    def test_22_finite_shape_change_can_remain_when_current_rate_is_zero(self):
        y=.9*X;delta=finite_pair_changes(X,y,PAIRS)
        self.assertTrue(np.all(delta<0))
        k=affine_rate_probe(y,np.zeros_like(y))
        np.testing.assert_array_equal(k.symmetric_rate,np.zeros((3,3)))
    def test_23_bad_or_repeated_diagnostic_pairs_are_rejected(self):
        for pairs in (((0,0),),((0,6),),((True,1),),((0,1),(1,0))):
            with self.assertRaises(ValueError):pair_length_rates(X,np.zeros_like(X),pairs)
        with self.assertRaises(ValueError):pair_length_rates([[0.,0.,0.],[0.,0.,0.]],np.zeros((2,3)),((0,1),))
    def test_24_invalid_shape_complex_or_nonfinite_data_are_rejected(self):
        with self.assertRaises(ValueError):affine_rate_probe(X,np.zeros((5,3)))
        with self.assertRaises(ValueError):affine_rate_probe(X,np.ones_like(X)*1j)
        with self.assertRaises(ValueError):distributed_work_probe(X,np.full_like(X,np.inf),np.zeros_like(X))
    def test_25_zero_negative_or_complex_conditioning_lengths_are_rejected(self):
        for L in (0.,-1.,1j,np.inf):
            with self.assertRaises(ValueError):affine_rate_probe(X,np.zeros_like(X),length_scale=L)
    def test_26_inputs_and_diagnostic_outputs_are_not_mutated(self):
        x=X.copy();u=-.1*x;before=u.copy();k=affine_rate_probe(x,u)
        np.testing.assert_array_equal(u,before)
        x[0,0]=9.;u[0,0]=8.
        self.assertLess(np.linalg.norm(k.nonaffine_residual),1e-15)
        with self.assertRaises(ValueError):k.symmetric_rate[0,0]=9.
    def test_27_empty_pair_set_does_not_invent_a_topology(self):
        self.assertEqual(pair_length_rates(X,np.zeros_like(X),()).shape,(0,))
        self.assertEqual(finite_pair_changes(X,X,()).shape,(0,))
    def test_28_pressure_force_moment_is_not_labeled_a_material_stress(self):
        d=distributed_work_probe(X,-4*X,-.1*X)
        self.assertFalse(hasattr(d,'stress'))
        self.assertFalse(hasattr(d,'critical_speed'))
        self.assertFalse(hasattr(d,'dissipation'))


if __name__=='__main__':unittest.main(verbosity=2)
