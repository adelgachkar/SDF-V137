"""Conditional geometric, load-work and retained-memory controls; no SDF fit."""
import math
import unittest
import numpy as np
from scipy.linalg import expm
from whole_crystal_compatibility import (PointConstraint,build_motion_space,
    anchor_separations,direction_rates,skew,point_force_wrench,pressure_wrench,
    affine_gravity_wrench,motion_work,audit_memory_budget)


def pair(normal_only=False,scale=1.):
    directions=[[0.,0.,1.]] if normal_only else np.eye(3)
    c=PointConstraint(0,1,[0.,0.,.5],directions)
    return build_motion_space([[0.,0.,0.],[0.,0.,1.]],[c],hold_centers=True,length_scale=scale)


def axial(scale=1.):
    contacts=[PointConstraint(0,None,[0.,0.,z],np.eye(3)) for z in (-.5,.5)]
    return build_motion_space([[0.,0.,0.]],contacts,length_scale=scale)


def audit(**changes):
    values=dict(front_before=1.,front_after=1.,delta_body_motion=0.,delta_background=0.,
        delta_memory=0.,escaped_energy=0.,external_work=0.,memory_changed=True)
    values.update(changes)
    return audit_memory_budget(**values)


class WholeCrystalCompatibilityTests(unittest.TestCase):
    def test_01_no_contacts_are_invented_for_free_bodies(self):
        m=build_motion_space([[0.,0.,0.],[1.,0.,0.]])
        self.assertEqual(m.matrix.shape,(0,12));self.assertEqual(m.basis.shape,(12,12))
    def test_02_two_registered_axial_points_leave_an_axial_tangent_rotation(self):
        m=axial();self.assertEqual(m.rank,5);self.assertEqual(m.basis.shape,(6,1))
        np.testing.assert_allclose(m.matrix@m.basis,0.,atol=2e-15)
        np.testing.assert_allclose(m.basis[:5],0.,atol=2e-15)
    def test_03_same_in_place_tilt_of_neighbors_breaks_vertex_registration(self):
        m=pair();x=np.zeros((2,6));x[:,4]=1.
        self.assertAlmostEqual(np.linalg.norm(m.constraint_rates(x)),1.)
        with self.assertRaises(ValueError):motion_work(m,x,np.zeros((2,6)))
    def test_04_equal_rotation_including_center_motion_is_rigidly_compatible(self):
        centers=np.array([[0.,0.,0.],[0.,0.,1.]])
        m=build_motion_space(centers,[PointConstraint(0,1,[0.,0.,.5],np.eye(3))])
        w=np.array([0.,1.,0.]);x=np.zeros((2,6));x[:,:3]=np.cross(w,centers);x[:,3:]=w
        np.testing.assert_allclose(m.constraint_rates(x),0.,atol=1e-15)
        self.assertEqual(motion_work(m,x,np.zeros((2,6))),0.)
    def test_05_independent_axial_spins_preserve_registered_axial_vertices(self):
        m=pair();x=np.zeros((2,6));x[:,5]=[1.,-.3]
        self.assertEqual(np.linalg.norm(m.constraint_rates(x)),0.)
    def test_06_contact_type_changes_tangent_freedom_without_adding_adhesion(self):
        registered=pair();normal=pair(True)
        self.assertEqual(registered.basis.shape[1],4)
        self.assertEqual(normal.basis.shape[1],6)
        x=np.zeros((2,6));x[:,4]=1.
        self.assertEqual(np.linalg.norm(normal.constraint_rates(x)),0.)
        self.assertGreater(np.linalg.norm(registered.constraint_rates(x)),.9)
    def test_07_tangent_scissor_motion_is_not_a_finite_registration_certificate(self):
        m=pair();x=np.zeros((2,6));x[:,4]=[1.,-1.]
        self.assertEqual(np.linalg.norm(m.constraint_rates(x)),0.)
        angle=.1;R=np.array([expm(skew([0.,angle,0.])),expm(skew([0.,-angle,0.]))])
        separation=np.linalg.norm(anchor_separations(m,R)[0])
        self.assertAlmostEqual(separation,1-math.cos(angle),places=14)
        self.assertGreater(separation,0.)
    def test_08_finite_in_place_common_tilt_has_the_independent_separation(self):
        angle=.1;R=expm(skew([0.,angle,0.]));m=pair()
        separation=np.linalg.norm(anchor_separations(m,np.array([R,R]))[0])
        self.assertAlmostEqual(separation,2*math.sin(angle/2),places=14)
    def test_09_finite_rigid_motion_with_centers_preserves_common_anchor(self):
        centers=np.array([[0.,0.,0.],[0.,0.,1.]])
        m=build_motion_space(centers,[PointConstraint(0,1,[0.,0.,.5],np.eye(3))])
        R=expm(skew([.1,.2,-.1]));new=centers@R.T+[.3,.1,.2]
        np.testing.assert_allclose(anchor_separations(m,np.array([R,R]),new_centers=new),0.,atol=3e-16)
    def test_10_finite_axial_spin_changes_gap_but_not_axial_points(self):
        angle=.7;R=expm(skew([0.,0.,angle]));m=axial()
        np.testing.assert_allclose(anchor_separations(m,R[None,:,:]),0.,atol=1e-15)
        normal=np.array([0.,0.,1.]);gap=np.array([1.,0.,0.])
        np.testing.assert_allclose(R@normal,normal,atol=1e-15)
        self.assertGreater(np.linalg.norm(R@gap-gap),.5)
    def test_11_axis_and_gap_rates_are_separate_observables(self):
        n,g=direction_rates([[0.,0.,1.]],[[0.,0.,1.]],[[1.,0.,0.]])
        np.testing.assert_array_equal(n,[[0.,0.,0.]])
        np.testing.assert_array_equal(g,[[0.,1.,0.]])
    def test_12_conditioning_length_does_not_change_physical_work(self):
        x=np.zeros((1,6));x[0,5]=.3;load=np.zeros((1,6));load[0,5]=2.
        for L in (.1,1.,10.):
            m=axial(L);self.assertEqual(m.basis.shape[1],1)
            self.assertAlmostEqual(motion_work(m,x,load),.6)
    def test_13_constraint_reactions_do_no_work_on_the_declared_tangent(self):
        L=.7;m=pair(scale=L);rates=m.basis@np.arange(1.,m.basis.shape[1]+1.)
        x=rates.reshape((2,6)).copy();x[:,:3]*=L
        reaction=(m.matrix.T@np.arange(1.,len(m.matrix)+1.)).reshape((2,6));reaction[:,:3]/=L
        self.assertLess(abs(motion_work(m,x,reaction)),2e-13)
    def test_14_uniform_pressure_on_a_closed_symmetric_control_has_no_wrench(self):
        r=np.vstack((np.eye(3),-np.eye(3)))
        w=pressure_wrench(r,r,np.ones(6),1000*np.ones(6))
        np.testing.assert_array_equal(w.vector,np.zeros(6))
    def test_15_offcenter_pressure_uses_traction_area_and_lever_arm(self):
        w=pressure_wrench([[1.,0.,0.]],[[0.,1.,0.]],[2.],[3.])
        np.testing.assert_array_equal(w.force,[0.,-6.,0.]);np.testing.assert_array_equal(w.torque,[0.,0.,-6.])
    def test_16_zero_net_force_can_still_have_a_pure_rotational_wrench(self):
        w=point_force_wrench([[1.,0.,0.],[-1.,0.,0.]],[[0.,1.,0.],[0.,-1.,0.]])
        np.testing.assert_array_equal(w.force,np.zeros(3));np.testing.assert_array_equal(w.torque,[0.,0.,2.])
    def test_17_uniform_gravity_has_no_intrinsic_torque_about_the_COM(self):
        w=affine_gravity_wrench([[1.,1.,0.],[-1.,-1.,0.]],[.5,.5],[0.,0.,-1e6],np.zeros((3,3)))
        np.testing.assert_array_equal(w.force,[0.,0.,-1e6]);np.testing.assert_array_equal(w.torque,np.zeros(3))
    def test_18_supplied_tidal_gradient_can_drive_the_admissible_axial_mode(self):
        w=affine_gravity_wrench([[1.,1.,0.],[-1.,-1.,0.]],[.5,.5],[0.,0.,0.],np.diag([.01,-.01,0.]))
        np.testing.assert_array_equal(w.force,np.zeros(3));self.assertAlmostEqual(w.torque[2],-.02)
        x=np.zeros((1,6));x[0,5]=-1.
        self.assertAlmostEqual(motion_work(axial(),x,w.vector[None,:]),.02)
    def test_19_force_magnitude_is_not_dominance_on_a_rotation(self):
        r=[[1.,1.,0.],[-1.,-1.,0.]];mass=[.5,.5]
        strong=affine_gravity_wrench(r,mass,[0.,0.,-1e6],np.zeros((3,3)))
        weak=affine_gravity_wrench(r,mass,[0.,0.,0.],np.diag([.01,-.01,0.]))
        x=np.zeros((1,6));x[0,5]=-1.;m=axial()
        self.assertEqual(motion_work(m,x,strong.vector[None,:]),0.)
        self.assertGreater(motion_work(m,x,weak.vector[None,:]),0.)
    def test_20_uniform_gravity_can_orient_through_a_supplied_support(self):
        m=build_motion_space([[1.,0.,0.]],[PointConstraint(0,None,[0.,0.,0.],np.eye(3))])
        w=affine_gravity_wrench([[.1,0.,0.],[-.1,0.,0.]],[.5,.5],[0.,-1.,0.],np.zeros((3,3)))
        x=np.array([[0.,-1.,0.,0.,0.,-1.]])
        self.assertEqual(np.linalg.norm(w.torque),0.)
        self.assertAlmostEqual(motion_work(m,x,w.vector[None,:]),1.)
    def test_21_tidal_potential_derivative_matches_torque(self):
        r=np.array([[1.,1.,0.],[-1.,-1.,0.]]);T=np.diag([.2,-.2,0.]);h=1e-5
        load=affine_gravity_wrench(r,[.5,.5],[0.,0.,0.],T)
        values=[]
        for angle in (-h,h):
            R=expm(skew([0.,0.,angle]));values.append(affine_gravity_wrench(r@R.T,[.5,.5],[0.,0.,0.],T).potential_energy)
        self.assertAlmostEqual((values[1]-values[0])/(2*h),-load.torque[2],places=9)
    def test_22_wrench_is_covariant_under_a_common_proper_rotation(self):
        Q=np.array([[0.,0.,1.],[1.,0.,0.],[0.,1.,0.]])
        r=np.array([[1.,1.,0.],[-1.,-1.,0.]]);g=np.array([.2,.3,-.1]);T=np.diag([.2,-.2,0.])
        a=affine_gravity_wrench(r,[.5,.5],g,T);b=affine_gravity_wrench(r@Q.T,[.5,.5],Q@g,Q@T@Q.T)
        np.testing.assert_allclose(b.force,Q@a.force,atol=1e-15)
        np.testing.assert_allclose(b.torque,Q@a.torque,atol=1e-15)
        self.assertAlmostEqual(a.potential_energy,b.potential_energy)
    def test_23_energy_positive_memory_is_retained_not_reset(self):
        d=audit(front_after=.9,delta_memory=.1)
        self.assertTrue(d.balanced);self.assertTrue(d.memory_changed)
    def test_24_unchanged_front_plus_unfunded_positive_deposit_fails_balance(self):
        d=audit(delta_memory=.1)
        self.assertFalse(d.balanced);self.assertAlmostEqual(d.residual,-.1)
    def test_25_background_energy_release_is_explicit_not_free_creation(self):
        d=audit(delta_memory=.1,delta_background=-.1)
        self.assertTrue(d.balanced)
    def test_26_changed_memory_does_not_imply_a_fixed_positive_energy_toll(self):
        d=audit(delta_memory=0.,memory_changed=True)
        self.assertTrue(d.balanced);self.assertTrue(d.memory_changed)
    def test_27_rotation_and_export_energy_are_separate_accounts(self):
        d=audit(front_after=.6,delta_body_motion=.1,delta_memory=.2,escaped_energy=.1)
        self.assertTrue(d.balanced)
        self.assertFalse(audit(front_after=.6,delta_body_motion=.1,delta_memory=.2,escaped_energy=.2).balanced)
    def test_28_external_work_is_explicit_and_signed(self):
        self.assertTrue(audit(front_after=1.2,external_work=.2).balanced)
        self.assertTrue(audit(front_after=.8,external_work=-.2).balanced)
        self.assertFalse(audit(front_after=1.2).balanced)
    def test_29_bad_mechanical_inputs_are_not_repaired(self):
        with self.assertRaises(ValueError):build_motion_space([[0.,0.,0.]],[PointConstraint(0,0,[0.,0.,0.],np.eye(3))])
        with self.assertRaises(ValueError):build_motion_space([[0.,0.,0.]],[PointConstraint(0,None,[0.,0.,0.],[[1.,0.,0.],[2.,0.,0.]])])
        with self.assertRaises(ValueError):pressure_wrench([[0.,0.,0.]],[[0.,0.,2.]],[1.],[1.])
        with self.assertRaises(ValueError):affine_gravity_wrench([[0.,0.,0.]],[1.],[0.,0.,0.],[[0.,1.,0.],[0.,0.,0.],[0.,0.,0.]])
        with self.assertRaises(ValueError):build_motion_space([[0.,0.,0.]],length_scale=0.)
    def test_30_bad_energy_accounts_are_not_clipped_to_balance(self):
        with self.assertRaises(ValueError):audit(front_after=-.1)
        with self.assertRaises(ValueError):audit(delta_memory=math.inf)
        with self.assertRaises(ValueError):audit(escaped_energy=-.1)
        with self.assertRaises(ValueError):audit(memory_changed=1)
    def test_31_outputs_do_not_mutate_input_geometry_or_allow_array_edits(self):
        centers=np.array([[0.,0.,0.]]);p=np.array([0.,0.,1.])
        m=build_motion_space(centers,[PointConstraint(0,None,p,np.eye(3))])
        centers[0,0]=9.;p[2]=7.
        self.assertEqual(m.centers[0,0],0.);self.assertEqual(m.constraints[0].point[2],1.)
        with self.assertRaises(ValueError):m.basis[0,0]=0.
        with self.assertRaises(ValueError):point_force_wrench([[0.,0.,0.]],[[1.,0.,0.]]).force[0]=0.
    def test_32_reflections_and_complex_phasors_are_not_rigid_pose_data(self):
        with self.assertRaises(ValueError):anchor_separations(axial(),np.diag([-1.,1.,1.])[None,:,:])
        with self.assertRaises(ValueError):point_force_wrench([[0.,0.,0.]],[[1j,0.,0.]])
        with self.assertRaises(ValueError):direction_rates([[0.,0.,1.]],[[0.,0.,2.]],[[1.,0.,0.]])


if __name__=='__main__':unittest.main(verbosity=2)
