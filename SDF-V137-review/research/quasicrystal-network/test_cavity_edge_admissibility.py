"""Conditional geometric cones, finite shape family, and reciprocal work."""
import math
import unittest
import numpy as np
from tetrahedral_pair_geometry import OpenFan
from cavity_edge_admissibility import (ReferenceEnvelope,tip_velocity,
 tip_sidewall_relative_rates,minimum_nonnegative_radial_speed,
 reciprocal_normal_power,sealed_bubble_amplitude_limit,sealed_bubble_barycentrics)


class EdgeAdmissibilityTests(unittest.TestCase):
    def setUp(self):
        self.f=OpenFan();self.e=ReferenceEnvelope(self.f)
    def test_01_vertex_barycentrics(self):
        np.testing.assert_allclose(self.e.barycentrics(self.e.vertices),np.eye(4),atol=1e-14)
    def test_02_gradients_match_independent_difference(self):
        x=self.e.vertices.mean(axis=0);eps=1e-6
        for j in range(3):
            d=np.zeros(3);d[j]=eps
            numeric=(self.e.barycentrics(x+d)-self.e.barycentrics(x-d))/(2*eps)
            np.testing.assert_allclose(numeric,self.e.gradients[:,j],atol=1e-9)
    def test_03_inward_normals_are_unit_and_point_into_tetrahedron(self):
        np.testing.assert_allclose(np.linalg.norm(self.e.inward_normals,axis=1),np.ones(4))
        self.assertTrue(np.all(self.e.signed_distances(self.e.vertices.mean(axis=0))>0))
    def test_04_analytic_tip_rates_equal_cartesian_plane_rates(self):
        v=tip_velocity(self.f,.13,.2,.01)
        direct=self.e.relative_distance_rates(v,wall_outward_speeds=[.02,.03,0.,0.])[:2]
        np.testing.assert_allclose(direct,tip_sidewall_relative_rates(.13,.2,.01,(.02,.03)),atol=1e-14)
    def test_05_rigid_inward_tip_speed_crosses_both_lateral_planes(self):
        r=tip_sidewall_relative_rates(0.,.3)
        np.testing.assert_allclose(r,[-.1,-.1],atol=1e-14)
    def test_06_fixed_wall_radial_bound_is_exact(self):
        u=minimum_nonnegative_radial_speed(.3)
        self.assertAlmostEqual(u,.3/math.sqrt(2))
        np.testing.assert_allclose(tip_sidewall_relative_rates(u,.3),[0.,0.],atol=1e-14)
    def test_07_insufficient_radial_retreat_fails(self):
        self.assertTrue(np.all(tip_sidewall_relative_rates(.1,.3)<0))
    def test_08_wall_co_motion_can_supply_the_geometric_clearance(self):
        np.testing.assert_allclose(tip_sidewall_relative_rates(0.,.3,wall_outward_speeds=(.1,.1)),[0.,0.],atol=1e-14)
    def test_09_combined_retreat_wall_bound(self):
        u=.1;c=.02;v=math.sqrt(2)*u+3*c
        np.testing.assert_allclose(tip_sidewall_relative_rates(u,v,wall_outward_speeds=(c,c)),[0.,0.],atol=1e-14)
    def test_10_one_wall_does_not_replace_the_other(self):
        rates=tip_sidewall_relative_rates(0.,.3,wall_outward_speeds=(.1,0.))
        self.assertAlmostEqual(rates[0],0.);self.assertLess(rates[1],0.)
        self.assertAlmostEqual(minimum_nonnegative_radial_speed(.3,wall_outward_speeds=(.1,0.)),.3/math.sqrt(2))
    def test_11_axial_motion_increases_the_symmetric_fixed_wall_requirement(self):
        self.assertAlmostEqual(minimum_nonnegative_radial_speed(.3,.02),.3/math.sqrt(2)+math.sqrt(3)*.02)
    def test_12_loose_lip_also_has_an_active_lateral_constraint(self):
        A,B,C4,C5=self.e.vertices;x=(A+C5)/2
        self.assertAlmostEqual(self.e.barycentrics(x)[1],0.)
        rate=self.e.relative_distance_rates(tip_velocity(self.f,0.,.1))[1]
        self.assertAlmostEqual(rate,-.1/3)
    def test_13_rigid_tip_straight_path_has_zero_admissible_time(self):
        self.assertAlmostEqual(self.e.straight_path_horizon(self.e.vertices[3],tip_velocity(self.f,0.,.1)),0.)
    def test_14_retreating_tip_has_a_nonzero_but_finite_straight_path_horizon(self):
        u,v=.2,.1;velocity=tip_velocity(self.f,u,v)
        horizon=self.e.straight_path_horizon(self.e.vertices[3],velocity)
        expected=self.f.rho/(u+v/math.tan(self.f.theta))
        self.assertAlmostEqual(horizon,expected)
        self.assertGreater(horizon,0.)
    def test_15_horizon_certifies_only_the_supplied_straight_segment(self):
        x=self.e.vertices[3];v=tip_velocity(self.f,.2,.1)
        T=self.e.straight_path_horizon(x,v)
        self.assertTrue(np.all(self.e.barycentrics(x+.5*T*v)>=-1e-14))
        self.assertTrue(np.any(self.e.barycentrics(x+1.01*T*v)<0))
    def test_16_zero_velocity_does_not_certify_an_accelerating_nonlinear_path(self):
        self.assertTrue(math.isinf(self.e.straight_path_horizon(self.e.vertices[3],[0.,0.,0.])))
        elapsed=.01;angle=.5*elapsed**2
        moved=self.f.corners(2,q=-angle)[2]
        self.assertTrue(np.all(self.e.barycentrics(moved)[:2]<0))
    def test_17_from_rest_the_acceleration_cone_rejects_pure_normal_rigid_acceleration(self):
        acceleration=tip_velocity(self.f,0.,.1)
        self.assertTrue(np.all(self.e.relative_distance_rates(acceleration)[:2]<0))
    def test_18_vertex_containment_certifies_all_affine_facets_in_a_convex_envelope(self):
        lam=np.array([[.4,.2,.2,.2],[.2,.4,.2,.2],[.2,.2,.4,.2]])
        nodes=lam@self.e.vertices
        self.assertTrue(self.e.piecewise_linear_surface_inside(nodes))
        self.assertTrue(np.all(self.e.barycentrics(nodes.mean(axis=0))>=0))
    def test_19_outside_surface_node_is_not_projected_back_inside(self):
        nodes=self.e.vertices[:3].copy();nodes[0]=self.e.vertices[3]+tip_velocity(self.f,0.,.1)
        self.assertFalse(self.e.piecewise_linear_surface_inside(nodes))
    def test_20_sealed_bubble_family_barycentrics_equal_direct_cartesian_geometry(self):
        for b in (0.,.3,sealed_bubble_amplitude_limit(self.f)):
            for lam in ([.2,.3,.5],[1/3,1/3,1/3],[0.,.4,.6]):
                A,B,C=lam;r=self.f.rho*C;z=self.f.ell*(A-B)/2
                x=self.f.point(2,r,z,amplitude=-b)
                mu=sealed_bubble_barycentrics(self.f,lam,b)
                np.testing.assert_allclose(mu,self.e.barycentrics(x),atol=1e-14)
                self.assertTrue(np.all(mu>=-1e-14))
    def test_21_maintained_contact_transfers_power_without_creating_total_power(self):
        n=self.e.inward_normals[0];v=-.2*n
        p=reciprocal_normal_power(3.,n,v,v)
        self.assertAlmostEqual(p.flap_power,-.6);self.assertAlmostEqual(p.wall_power,.6)
        self.assertAlmostEqual(p.total_power,0.)
    def test_22_omitting_wall_power_discards_a_real_exchange(self):
        n=self.e.inward_normals[0];v=.1*n
        p=reciprocal_normal_power(2.,n,v,v)
        self.assertNotEqual(p.flap_power,0.)
        self.assertAlmostEqual(p.flap_power,-p.wall_power)
    def test_23_tip_cone_is_independent_of_geometric_scale(self):
        e2=ReferenceEnvelope(OpenFan(ell=2.))
        v=tip_velocity(self.f,.13,.2,.01)
        np.testing.assert_allclose(self.e.relative_distance_rates(v),e2.relative_distance_rates(v),atol=1e-14)
        self.assertAlmostEqual(sealed_bubble_amplitude_limit(OpenFan(ell=2.)),2*sealed_bubble_amplitude_limit(self.f))
    def test_24_validation(self):
        with self.assertRaises(ValueError):minimum_nonnegative_radial_speed(float('nan'))
        with self.assertRaises(ValueError):self.e.piecewise_linear_surface_inside([[0.,0.,0.]])
        with self.assertRaises(ValueError):reciprocal_normal_power(-1.,[0.,0.,1.],[0.,0.,0.],[0.,0.,0.])
        with self.assertRaises(ValueError):sealed_bubble_barycentrics(self.f,[1.,1.,1.],.1)
    def test_25_bubble_family_bound_is_sharp_not_a_fitted_safe_amplitude(self):
        limit=sealed_bubble_amplitude_limit(self.f)
        for i in range(21):
            for j in range(21-i):
                lam=[i/20,j/20,(20-i-j)/20]
                self.assertTrue(np.all(sealed_bubble_barycentrics(self.f,lam,limit)>=-1e-14))
        escaped=sealed_bubble_barycentrics(self.f,[.001,.4995,.4995],1.1*limit)
        self.assertLess(escaped[0],0.)
    def test_26_bubble_changes_interior_but_has_zero_displacement_on_every_lip(self):
        b=.1
        for lam in ([.2,.8,0.],[.2,0.,.8],[0.,.2,.8]):
            A,B,C=lam;r=self.f.rho*C;z=self.f.ell*(A-B)/2
            before=self.f.point(2,r,z);after=self.f.point(2,r,z,amplitude=-b)
            np.testing.assert_allclose(before,after,atol=1e-14)
        x=self.f.point(2,self.f.rho/3,0.)
        y=self.f.point(2,self.f.rho/3,0.,amplitude=-b)
        self.assertAlmostEqual(float(np.linalg.norm(x-y)),b/27)


if __name__=='__main__':unittest.main(verbosity=2)
