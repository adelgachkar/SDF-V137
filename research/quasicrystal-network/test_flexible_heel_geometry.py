"""Kinematic/work controls, not physical validation of an SDF flexural mode."""
import math
import unittest
import numpy as np
from numpy.polynomial.legendre import leggauss
from flexible_heel_geometry import HeelFaceWitness
from cavity_edge_admissibility import ReferenceEnvelope


class FlexibleHeelGeometryTests(unittest.TestCase):
    def setUp(self):
        self.w = HeelFaceWitness(1., 2)

    def test_quadratic_pressure_area(self):
        self.assertAlmostEqual(self.w.pressure_area, self.w.fan.area/6)

    def test_cubic_pressure_area(self):
        w = HeelFaceWitness(1., 3)
        self.assertAlmostEqual(w.pressure_area, w.fan.area/10)
        self.assertNotEqual(w.pressure_area, self.w.pressure_area)

    def test_geometric_scaling(self):
        for degree in (2, 3):
            a, b = HeelFaceWitness(1., degree), HeelFaceWitness(3., degree)
            self.assertAlmostEqual(b.pressure_area, 9*a.pressure_area)
            self.assertAlmostEqual(b.ribbon_area(.2), 3*a.ribbon_area(.2))

    def test_heel_positions_unchanged(self):
        for degree in (2, 3):
            w = HeelFaceWitness(1., degree)
            for side in (1, 2):
                for z in (-.5, 0., .5):
                    for amplitude in (-.2, .0, .3):
                        np.testing.assert_allclose(w.point(side, 0., z, amplitude),
                                                   [0., 0., z], atol=1e-15)

    def test_heel_zero_slope_is_only_a_witness_constraint(self):
        for degree in (2, 3):
            w = HeelFaceWitness(1., degree)
            self.assertEqual(w.profile(0.)[:2], (0., 0.))
            for side in (1, 2):
                np.testing.assert_allclose(w.normal(side, 0., .2),
                                           w.fan.normal(side), atol=1e-15)

    def test_closed_reference_surface(self):
        for side in (1, 2):
            for u in (0., .2, .8, 1.):
                for z in (-.5*(1-u), 0., .5*(1-u)):
                    np.testing.assert_allclose(self.w.point(side, u, z, 0.),
                        self.w.fan.point(side, self.w.fan.rho*u, z), atol=1e-15)
        self.assertEqual(self.w.ribbon_area(0.), 0.)

    def test_two_nonheel_edges_move_from_reference(self):
        for side in (1, 2):
            for u in (.2, .6, 1.):
                for z in (-.5*(1-u), .5*(1-u)):
                    d = self.w.point(side, u, z, .3)-self.w.point(side, u, z, 0.)
                    self.assertAlmostEqual(np.linalg.norm(d), .3*u**2)

    def test_graph_is_not_rigid_triangle_rotation(self):
        for side in (1, 2):
            self.assertGreater(np.linalg.norm(self.w.normal(side, .2, .3)-
                                             self.w.normal(side, .8, .3)), .01)
            self.assertAlmostEqual(np.linalg.norm(self.w.normal(side, .8, .3)), 1.)

    def test_outlet_outward_inlet_inward(self):
        for side, sign in ((1, 1.), (2, -1.)):
            d = self.w.point(side, .7, 0., .3)-self.w.point(side, .7, 0., 0.)
            self.assertAlmostEqual(d@self.w.fan.normal(side), sign*.3*.7**2)
            self.assertEqual(math.copysign(1., self.w.swept_rate(side, .4)), sign)

    def test_edge_ribbon_area_formula(self):
        self.assertAlmostEqual(self.w.ribbon_area(.3), 2*.3/3)
        self.assertEqual(self.w.ribbon_area(.3), self.w.ribbon_area(-.3))
        self.assertAlmostEqual(HeelFaceWitness(1., 3).ribbon_area(.3), .3/2)

    def test_edge_ribbon_area_quadrature(self):
        x, weights = leggauss(12);u=(x+1)/2;weights=weights/2
        for degree in (2, 3):
            w = HeelFaceWitness(1.7, degree)
            integral = 2*w.edge*.21*sum(t*w.profile(q)[0] for q,t in zip(u,weights))
            self.assertAlmostEqual(integral, w.ribbon_area(.21), places=13)

    def test_projected_pressure_area_quadrature(self):
        x, weights = leggauss(12);u=(x+1)/2;weights=weights/2
        for degree in (2, 3):
            w = HeelFaceWitness(1.7, degree)
            integral = 2*w.fan.area*sum(t*(1-q)*w.profile(q)[0]
                                       for q,t in zip(u,weights))
            self.assertAlmostEqual(integral, w.pressure_area, places=13)

    def test_deformed_surface_pressure_work_quadrature(self):
        x, weights = leggauss(12);u=(x+1)/2;weights=weights/2
        for degree in (2, 3):
            w = HeelFaceWitness(1.4, degree)
            for side, sign in ((1, 1.), (2, -1.)):
                er,n,ez = w.fan.basis(side)
                for amplitude in (-.2, 0., .3):
                    total = 0.
                    for q,t in zip(u,weights):
                        psi,dpsi,_ = w.profile(q)
                        tangent_u = w.fan.rho*er+sign*amplitude*dpsi*n
                        av = np.cross(tangent_u,ez)
                        if av@n < 0: av = -av
                        virtual_velocity = sign*.23*psi*n
                        total += t*w.edge*(1-q)*(1.2-(-.4))*(virtual_velocity@av)
                    expected = w.pressure_work(side, 1.2, -.4, .23).mechanical_power
                    self.assertAlmostEqual(total, expected, places=13)

    def test_two_sided_wall_power_balance(self):
        for side in (1, 2):
            for pc,pg,speed in ((2., .3, .4), (-.2, .7, -.3), (0.,0.,1.)):
                r = self.w.pressure_work(side, pc, pg, speed)
                self.assertAlmostEqual(r.residual, 0., places=14)
                self.assertAlmostEqual(r.mechanical_power,
                    self.w.pressure_force(side, pc, pg)*speed, places=14)

    def test_common_pressure_reference_shift(self):
        for side in (1, 2):
            self.assertAlmostEqual(self.w.pressure_force(side, .7, -.2),
                                   self.w.pressure_force(side, 4.7, 3.8))

    def test_invalid_geometry_and_profile_parameters(self):
        for edge in (True, '1', 0., -1., math.inf, math.nan, 1j, 1e308, 1e-300):
            with self.subTest(edge=edge):
                with self.assertRaises(ValueError):HeelFaceWitness(edge, 2)
        for degree in (True, 1, 4, 2., '2'):
            with self.subTest(degree=degree):
                with self.assertRaises(ValueError):HeelFaceWitness(1., degree)
        for u in (-.1, 1.1, True, '0.2', math.nan):
            with self.assertRaises(ValueError):self.w.profile(u)

    def test_invalid_surface_and_pressure_inputs(self):
        for side in (True, 0, 3, '1', 1.):
            with self.assertRaises(ValueError):self.w.point(side, .5, 0., .1)
        with self.assertRaises(ValueError):self.w.point(1, .9, .2, .1)
        with self.assertRaises(ValueError):self.w.point(1, .5, 0., math.inf)
        with self.assertRaises(ValueError):self.w.pressure_force(1, math.nan, 0.)
        with self.assertRaises(ValueError):self.w.swept_rate(2, True)

    def test_optional_fixed_t5_wall_control_is_not_claimed_admissible(self):
        env = ReferenceEnvelope(self.w.fan)
        p = self.w.point(2, 1., 0., .01)
        self.assertTrue(np.any(env.barycentrics(p) < -1e-8))
        # This diagnoses the optional rigid envelope, NOT the actual SDF cavity.

    def test_sealed_bubble_is_not_edge_release(self):
        u=.4;z=.5*(1-u);r=self.w.fan.rho*u
        sealed,_,_ = self.w.fan.bubble(r,z,.3)
        self.assertAlmostEqual(sealed, 0.)
        self.assertGreater(np.linalg.norm(self.w.point(2,u,z,.3)-
                                         self.w.point(2,u,z,0.)), 0.)

    def test_pressure_area_is_not_rigid_angular_moment(self):
        w1,w2=HeelFaceWitness(1.,2),HeelFaceWitness(2.,2)
        self.assertAlmostEqual(w2.pressure_area/w1.pressure_area, 4.)
        self.assertAlmostEqual(w2.fan.pressure_moment/w1.fan.pressure_moment, 8.)


if __name__ == '__main__':
    unittest.main()
