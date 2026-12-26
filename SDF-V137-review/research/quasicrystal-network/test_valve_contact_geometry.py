"""Geometry-derived contact levers and explicitly conditional wall checks."""
import math
import unittest
import numpy as np
from tetrahedral_pair_geometry import OpenFan
from valve_contact_geometry import (angular_separation,both_open_contact_outlet_angle,
 face_pair_sample,rigid_contact_jacobian,normal_gap_acceleration,
 inlet_sheet_tetra_barycentrics,fixed_tetra_envelope)
from valve_pair_impact import normal_impact,passive_impact_envelope,resting_contact_reaction


class ContactGeometryTests(unittest.TestCase):
    def setUp(self):self.f=OpenFan()
    def test_01_both_open_contact_requires_outlet_past_reference_inlet_plane(self):
        a2=.03;a1=both_open_contact_outlet_angle(self.f,a2)
        self.assertGreater(a1,self.f.delta)
        self.assertAlmostEqual(angular_separation(self.f,a1,a2),0.)
    def test_02_gap_sector_only_outlet_motion_cannot_touch_an_inward_open_inlet(self):
        for a1 in np.linspace(0,self.f.delta,5):
            self.assertGreater(angular_separation(self.f,a1,.01),0.)
    def test_03_whole_equal_triangles_coincide_at_angular_contact(self):
        for a2 in (.01,.1):
            a1=both_open_contact_outlet_angle(self.f,a2)
            for r,z in ((0.,0.),(.2,.1),(.5,0.),(self.f.rho,0.)):
                s=face_pair_sample(self.f,r,z,a1,a2)
                np.testing.assert_allclose(s.point_outlet,s.point_inlet,atol=1e-14)
    def test_04_signed_plane_distance_from_cartesian_geometry(self):
        s=face_pair_sample(self.f,.4,.1,.02,.01)
        self.assertAlmostEqual(s.signed_normal_gap,float(s.normal_outlet_to_inlet@(s.point_inlet-s.point_outlet)))
    def test_05_matched_distance_is_the_exact_chord(self):
        s=face_pair_sample(self.f,.4,.1,.02,.01)
        self.assertAlmostEqual(s.matched_point_distance,float(np.linalg.norm(s.point_inlet-s.point_outlet)))
    def test_06_hinge_is_already_coincident_without_an_offaxis_collision(self):
        s=face_pair_sample(self.f,0.,.1,0.,.02)
        self.assertGreater(s.angular_separation,0.)
        self.assertEqual(s.signed_normal_gap,0.)
        self.assertEqual(s.matched_point_distance,0.)
    def test_07_gap_gradient_includes_rotating_normal(self):
        args=np.array([.02,.01]);eps=1e-6
        s=face_pair_sample(self.f,.4,.1,*args)
        grad=[]
        for i in range(2):
            d=np.zeros(2);d[i]=eps
            hi=face_pair_sample(self.f,.4,.1,*(args+d)).signed_normal_gap
            lo=face_pair_sample(self.f,.4,.1,*(args-d)).signed_normal_gap
            grad.append((hi-lo)/(2*eps))
        np.testing.assert_allclose(grad,s.gap_gradient,atol=1e-10)
    def test_08_collision_levers_come_from_point_tangents(self):
        for r,z in ((.1,.2),(.4,.1),(self.f.rho,0.)):
            np.testing.assert_allclose(rigid_contact_jacobian(self.f,r,z,.03),[-r,r],atol=1e-14)
    def test_09_gap_gradient_and_impact_jacobian_agree_at_contact(self):
        a2=.03;a1=both_open_contact_outlet_angle(self.f,a2)
        s=face_pair_sample(self.f,.4,.1,a1,a2)
        np.testing.assert_allclose(s.gap_gradient,rigid_contact_jacobian(self.f,.4,.1,a2),atol=1e-14)
    def test_10_distributed_rigid_face_constraints_have_rank_one(self):
        rows=[rigid_contact_jacobian(self.f,r,0.,.03) for r in (.1,.3,.6)]
        self.assertEqual(np.linalg.matrix_rank(np.array(rows),tol=1e-12),1)
    def test_11_desired_postimpact_closure_and_filling_separate_the_faces(self):
        n=rigid_contact_jacobian(self.f,.4,0.,.03)
        self.assertGreater(float(n@np.array([-.1,.1])),0.)
    def test_12_geometric_contact_then_passive_impact_separates_if_elastic(self):
        n=rigid_contact_jacobian(self.f,.4,0.,.03)
        r=normal_impact(np.eye(2),n,[0.,-.1],1.,gap=0.)
        self.assertLess(r.velocity[0],0.)
        self.assertGreater(r.normal_speed_after,0.)
    def test_13_geometric_resting_contact_releases_under_closure_and_filling_forces(self):
        n=rigid_contact_jacobian(self.f,.4,0.,.03)
        force,acc=resting_contact_reaction(np.eye(2),n,[-1.,1.])
        self.assertEqual(force,0.)
        self.assertGreater(float(n@acc),0.)
    def test_14_equivalent_angular_impulse_is_radius_independent_not_normal_impulse(self):
        results=[]
        for radius in (.1,.4,.8):
            n=rigid_contact_jacobian(self.f,radius,0.,.03)
            r=normal_impact(np.diag([2.,1.]),n,[0.,-.1],.5,gap=0.)
            results.append((r.velocity,radius*r.impulse,r.impulse))
        for v,P,_ in results[1:]:
            np.testing.assert_allclose(v,results[0][0],atol=1e-14)
            self.assertAlmostEqual(P,results[0][1])
        self.assertNotAlmostEqual(results[0][2],results[-1][2])
    def test_15_closing_increment_sign_for_all_geometric_contact_points_and_passive_e(self):
        for radius in (.1,.4,.8):
            n=rigid_contact_jacobian(self.f,radius,0.,.03)
            env=passive_impact_envelope(np.diag([2.,1.]),n,[0.,-.1],gap=0.)
            self.assertLess(env.velocity_upper[0],0.)
    def test_16_exact_normal_gap_acceleration_includes_curvature(self):
        angle,w,acc,r=.1,-.2,.03,.4;dt=1e-4
        f=lambda t:r*math.sin(angle+w*t+.5*acc*t*t)
        numeric=(f(dt)-2*f(0)+f(-dt))/dt**2
        self.assertAlmostEqual(numeric,normal_gap_acceleration(r,angle,w,acc),places=7)
    def test_17_tetra_barycentrics_equal_independent_cartesian_solve(self):
        vertices=self.f.vertices();V=np.array([vertices[k] for k in ('A','B','C4','C5')]).T
        mat=np.vstack([V,np.ones(4)])
        for t in (.01,self.f.theta/3):
            for lam in ([0.,0.,1.],[.2,.3,.5]):
                point=np.asarray(lam)@self.f.corners(2,q=-t)
                direct=np.linalg.solve(mat,np.r_[point,1.])
                np.testing.assert_allclose(inlet_sheet_tetra_barycentrics(self.f,t,lam),direct,atol=1e-14)
    def test_18_midsector_inside_area_fraction_is_exact(self):
        d=fixed_tetra_envelope(self.f,self.f.theta/2)
        self.assertAlmostEqual(d.panel_area_fraction_inside,math.sqrt(2/3))
        self.assertAlmostEqual(d.radial_sum,math.sqrt(3/2))
    def test_19_any_nontrivial_inward_rotation_crosses_fixed_lateral_halfspaces(self):
        for t in (.0001,.01,self.f.theta/2,self.f.theta-.0001):
            d=fixed_tetra_envelope(self.f,t)
            self.assertTrue(np.all(d.tip_barycentrics[:2]<0))
            self.assertTrue(np.all(d.tip_wall_signed_distances<0))
    def test_20_envelope_endpoints_have_no_tip_violation(self):
        for t in (0.,self.f.theta):
            d=fixed_tetra_envelope(self.f,t)
            self.assertAlmostEqual(d.radial_sum,1.)
            self.assertAlmostEqual(d.panel_area_fraction_inside,1.)
    def test_21_clipped_triangle_apex_lies_on_both_fixed_lateral_planes(self):
        t=.1;d=fixed_tetra_envelope(self.f,t);c=d.maximum_radial_scale
        lam=[(1-c)/2,(1-c)/2,c]
        b=inlet_sheet_tetra_barycentrics(self.f,t,lam)
        np.testing.assert_allclose(b[:2],[0.,0.],atol=1e-14)
        self.assertTrue(np.all(b>=-1e-14))
    def test_22_clipped_area_fraction_matches_direct_cross_product(self):
        t=.1;d=fixed_tetra_envelope(self.f,t)
        A,B,C=self.f.corners(2,q=-t)
        ratio=np.linalg.norm(np.cross(B-A,d.maximum_radial_scale*C-A))/np.linalg.norm(np.cross(B-A,C-A))
        self.assertAlmostEqual(ratio,d.panel_area_fraction_inside)
    def test_23_radial_retreat_bound_places_tip_on_fixed_tetrahedron_boundary(self):
        t=.1;d=fixed_tetra_envelope(self.f,t)
        v=self.f.vertices();mat=np.vstack([np.array([v[k] for k in ('A','B','C4','C5')]).T,np.ones(4)])
        C=self.f.corners(2,q=-t)[2]
        b=np.linalg.solve(mat,np.r_[d.maximum_radial_scale*C,1.])
        np.testing.assert_allclose(b[:2],[0.,0.],atol=1e-14)
        self.assertAlmostEqual(d.tip_radial_retreat_required,self.f.rho*(1-d.maximum_radial_scale))
    def test_24_insufficient_radial_retreat_still_violates_both_wall_planes(self):
        t=.1;d=fixed_tetra_envelope(self.f,t)
        v=self.f.vertices();mat=np.vstack([np.array([v[k] for k in ('A','B','C4','C5')]).T,np.ones(4)])
        C=self.f.corners(2,q=-t)[2];scale=(1+d.maximum_radial_scale)/2
        b=np.linalg.solve(mat,np.r_[scale*C,1.])
        self.assertTrue(np.all(b[:2]<0))
    def test_25_small_angle_area_loss_has_geometric_not_fitted_slope(self):
        t=1e-6;d=fixed_tetra_envelope(self.f,t)
        self.assertAlmostEqual((1-d.panel_area_fraction_inside)/t,1/math.sqrt(2),places=5)
    def test_26_validation_and_scale_covariance(self):
        with self.assertRaises(ValueError):both_open_contact_outlet_angle(self.f,0.)
        with self.assertRaises(ValueError):face_pair_sample(self.f,2.,0.,0.,0.)
        with self.assertRaises(ValueError):fixed_tetra_envelope(self.f,-.1)
        f2=OpenFan(ell=2.)
        a=fixed_tetra_envelope(self.f,.1);b=fixed_tetra_envelope(f2,.1)
        self.assertAlmostEqual(a.panel_area_fraction_inside,b.panel_area_fraction_inside)
        self.assertAlmostEqual(2*a.tip_radial_retreat_required,b.tip_radial_retreat_required)


if __name__=='__main__':unittest.main(verbosity=2)
