"""Conditional pressure-work and phase-carrier reaction checks."""
import unittest
import numpy as np
from tetrahedral_pair_geometry import OpenFan
from coupled_handoff_work import (pressure_torques,handoff_tangent,
 pressure_work_components,pullback_force,pullback_inertia,gyroscopic_matrix,
 gyroscopic_budget,isochronous_carrier_action_change,rigid_gap_rate)


class CoupledHandoffTests(unittest.TestCase):
    def test_01_two_deficits_assist_both_for_every_positive_ratio(self):
        for ell in (.3,1.,2.):
            for u,v in ((.01,5.),(1.,1.),(5.,.01)):
                for d1,d5 in ((-1.,-1.),(-.1,-3.),(-3.,-.1)):
                    work=pressure_work_components(OpenFan(ell),d1,d5,u,v)
                    self.assertTrue(np.all(work>0))
    def test_02_two_positive_differences_resist_this_handoff(self):
        work=pressure_work_components(OpenFan(),1.,2.,.3,.4)
        self.assertTrue(np.all(work<0))
    def test_03_mixed_sign_does_not_guarantee_positive_net_work(self):
        a=pressure_work_components(OpenFan(),-2.,1.,1.,1.)
        b=pressure_work_components(OpenFan(),-.5,1.,1.,1.)
        self.assertGreater(a.sum(),0);self.assertLess(b.sum(),0)
    def test_04_three_dimensional_pressure_work_matches_projection(self):
        f=OpenFan();q=(-.03,-.01);qd=handoff_tangent(.2,.3);d=(-.7,-.4)
        expected=pressure_torques(f,*d)*qd
        for i in range(2):
            n=f.normal(i+1,q=q[i])
            integral=0.
            for x,w in f.triangle_quadrature(i+1,q[i]):
                velocity=qd[i]*np.cross([0,0,1],x)
                integral+=np.dot(d[i]*n,velocity)*w
            self.assertAlmostEqual(integral,expected[i])
    def test_05_positive_power_does_not_require_same_spatial_force_direction(self):
        f=OpenFan();F1=-f.area*f.normal(1);F2=-f.area*f.normal(2)
        self.assertLess(float(F1@F2),0.)
        self.assertTrue(np.all(pressure_work_components(f,-1.,-1.,1.,1.)>0))
    def test_06_force_pullback_preserves_power(self):
        J=np.array([[1.,.3],[-.4,.2]]);tau=np.array([.5,-.2]);rates=np.array([.7,.4])
        self.assertAlmostEqual(float(tau@(J@rates)),float(pullback_force(tau,J)@rates))
    def test_07_phase_column_is_not_free_when_it_does_pressure_work(self):
        J=np.array([[1.,.3],[-1.,-.2]]);tau=np.array([.5,-.2])
        loads=pullback_force(tau,J)
        self.assertNotEqual(loads[1],0.)
    def test_08_coordinate_metric_preserves_kinetic_energy(self):
        M=np.array([[2.,.1],[.1,3.]]);J=np.array([[1.,.3],[-.4,.2]]);rates=np.array([.7,.4])
        self.assertAlmostEqual(float((J@rates)@M@(J@rates)),float(rates@pullback_inertia(M,J)@rates))
    def test_09_rank_deficient_map_is_not_fixed_by_inventing_mass(self):
        M=np.eye(2);J=np.array([[1.,2.],[-1.,-2.]])
        self.assertAlmostEqual(float(np.linalg.det(pullback_inertia(M,J))),0.)
    def test_10_geometric_matrix_is_antisymmetric(self):
        G=gyroscopic_matrix(.2,.3,-.4)
        np.testing.assert_array_equal(G,-G.T)
    def test_11_gyroscopic_total_power_is_zero(self):
        for rates in ((.1,-.2,.7),(.3,.5,-.2)):
            _,power=gyroscopic_budget(rates,gyroscopic_matrix(.2,.3,-.4))
            self.assertAlmostEqual(float(power.sum()),0.)
    def test_12_phase_mediated_assistance_loads_internal_carrier(self):
        force,power=gyroscopic_budget([.2,-.3,1.],gyroscopic_matrix(0.,.4,-.7))
        self.assertGreater(force[0],0.);self.assertLess(force[1],0.)
        self.assertGreater(power[0],0.);self.assertGreater(power[1],0.)
        self.assertLess(power[2],0.)
    def test_13_mechanical_positive_work_has_opposite_carrier_work(self):
        _,P=gyroscopic_budget([.2,-.3,1.],gyroscopic_matrix(0.,.4,-.7))
        self.assertAlmostEqual(P[0]+P[1],-P[2])
    def test_14_direct_mechanical_gyro_coupling_does_not_supply_net_work(self):
        _,P=gyroscopic_budget([.2,-.3,0.],gyroscopic_matrix(.7,0.,0.))
        self.assertAlmostEqual(P[0]+P[1],0.)
    def test_15_wrong_curvature_sign_does_not_assist_both_faces(self):
        force,_=gyroscopic_budget([.2,-.3,1.],gyroscopic_matrix(0.,-.4,.7))
        self.assertLess(force[0],0.);self.assertGreater(force[1],0.)
    def test_16_fixed_frequency_can_coexist_with_changing_carrier_energy(self):
        omega=3.;mechanical_energy=.2
        deltaJ=isochronous_carrier_action_change(mechanical_energy,omega)
        self.assertAlmostEqual(omega*deltaJ+mechanical_energy,0.)
    def test_17_fixed_action_and_fixed_frequency_cannot_pay_extra_work(self):
        omega=3.;deltaJ=0.;mechanical_energy=.2
        self.assertNotEqual(omega*deltaJ+mechanical_energy,0.)
    def test_18_positive_pressure_work_comes_from_signed_wall_work(self):
        f=OpenFan();qd=handoff_tangent(.2,.3)
        pressure_work=sum(p*f.swept_flux(i+1,qd[i]) for i,p in enumerate((-.7,-.4)))
        self.assertAlmostEqual(pressure_work,pressure_work_components(f,-.7,-.4,.2,.3).sum())
    def test_19_rigid_closing_opening_increases_gap(self):
        qd=handoff_tangent(.2,.3)
        self.assertGreater(rigid_gap_rate(*qd),0.)
    def test_20_persistent_rigid_surface_coincidence_needs_equal_rates(self):
        self.assertEqual(rigid_gap_rate(.2,.2),0.)
        self.assertNotEqual(rigid_gap_rate(.2,-.3),0.)
    def test_21_no_aperture_or_switching_schedule_is_inferred(self):
        # Instantaneous tangent work is identical at positions that have
        # different rigid gaps. Work signs cannot certify hydraulic sealing.
        f=OpenFan()
        self.assertNotEqual(f.angular_gap(-.02,0.),f.angular_gap(-.04,-.01))
        np.testing.assert_allclose(pressure_work_components(f,-1.,-1.,1.,1.),[.125,.125])
    def test_22_validation(self):
        with self.assertRaises(ValueError):handoff_tangent(0.,1.)
        with self.assertRaises(ValueError):pullback_force([1.,2.],[[1.]])
        with self.assertRaises(ValueError):pullback_inertia([[1.,0.],[0.,-1.]],np.eye(2))
        with self.assertRaises(ValueError):gyroscopic_budget([1.,2.],np.eye(2))
        with self.assertRaises(ValueError):isochronous_carrier_action_change(1.,0.)


if __name__=='__main__':unittest.main(verbosity=2)
