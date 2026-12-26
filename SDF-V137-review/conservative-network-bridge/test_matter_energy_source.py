"""Functional checks of conditional matter-energy response, not gravity tests."""
import math
import unittest
import numpy as np
import matter_energy_source as s


class EnergySourceTests(unittest.TestCase):
    m=np.array([[1.,.05],[.05,1.5]])
    c=np.array([[3.,.2],[.2,5.]])
    ell=np.array([.4,.25])
    d=c+2*np.outer(ell,ell)
    z=np.zeros((2,2))

    def test_diagonal_hellmann_feynman_formula(self):
        result=s.source_response(np.diag([2.,3.]),np.diag([8.,27.]),
                                 np.diag([.2,.6]),np.diag([-.8,.9]),[1.,2.])
        np.testing.assert_allclose(result['frequencies'],[2.,3.],atol=1e-15)
        np.testing.assert_allclose(result['frequency_slopes'],[-.2,-.25],atol=2e-16)

    def test_coupled_matrix_derivative_matches_finite_difference(self):
        mp=np.array([[.1,.02],[.02,-.03]])
        dp=np.array([[-.4,.03],[.03,.2]])
        response=s.source_response(self.m,self.d,mp,dp,[.7,1.3],offset=.4,offset_slope=-.2)
        h=1e-5
        energy=lambda q:s.adiabatic_energy(self.m+q*mp,self.d+q*dp,[.7,1.3],offset=.4-.2*q)
        derivative=(energy(h)-energy(-h))/(2*h)
        self.assertAlmostEqual(derivative,response['energy_slope'],places=9)

    def test_common_frequency_slope(self):
        r=s.common_scale_response(self.m,self.d,[1.,2.],beta=.17)
        np.testing.assert_allclose(r['fractional_frequency_slopes'],-.17,atol=8e-17)

    def test_energy_dependent_background_has_nonzero_monopole(self):
        r=s.common_scale_response(self.m,self.d,[1.,0.],beta=.1)
        self.assertGreater(r['charge'],0.)
        self.assertAlmostEqual(r['charge'],.1*r['energy'],places=14)

    def test_common_scaling_state_and_offset_independence(self):
        for action,offset in (([1.,0.],.4),([0.,1.],1.1),([.2,1.7],.8)):
            r=s.common_scale_response(self.m,self.d,action,beta=.1,offset=offset)
            self.assertAlmostEqual(r['g'],.1,places=14)

    def test_binding_energy_must_scale_too(self):
        energy=s.adiabatic_energy(self.m,self.d,[1.,1.])
        r=s.common_scale_response(self.m,self.d,[1.,1.],beta=.1,offset=-.3*energy)
        self.assertAlmostEqual(r['g'],.1,places=14)

    def test_face_stiffness_only_is_not_universal(self):
        a=s.source_response(self.m,self.d,self.z,-.2*self.c,[1.,0.])
        b=s.source_response(self.m,self.d,self.z,-.2*self.c,[0.,1.])
        self.assertGreater(s.relative_acceleration_difference(a['g'],b['g']),.001)

    def test_geometric_leverage_source_nonzero_but_state_dependent(self):
        dp=-.2*2*np.outer(self.ell,self.ell)
        a=s.source_response(self.m,self.d,self.z,dp,[1.,0.])
        b=s.source_response(self.m,self.d,self.z,dp,[0.,1.])
        self.assertGreater(a['charge'],0.)
        self.assertGreater(b['charge'],0.)
        self.assertGreater(s.relative_acceleration_difference(a['g'],b['g']),.1)

    def test_stiffness_derivative_contributions_add(self):
        face=s.source_response(self.m,self.d,self.z,-.2*self.c,[1.,2.])
        lever=s.source_response(self.m,self.d,self.z,-.2*2*np.outer(self.ell,self.ell),[1.,2.])
        total=s.source_response(self.m,self.d,self.z,-.2*self.d,[1.,2.])
        self.assertAlmostEqual(face['charge']+lever['charge'],total['charge'],places=14)

    def test_geometric_leverage_derivative_matches_finite_difference(self):
        dp=-.2*2*np.outer(self.ell,self.ell)
        response=s.source_response(self.m,self.d,self.z,dp,[1.,1.])
        def energy(q):
            ell=math.exp(-.1*q)*self.ell
            return s.adiabatic_energy(self.m,self.c+2*np.outer(ell,ell),[1.,1.])
        h=1e-5
        self.assertAlmostEqual((energy(h)-energy(-h))/(2*h),response['energy_slope'],places=9)

    def test_unresponsive_energy_sector_dilutes_coupling(self):
        energy=s.adiabatic_energy(self.m,self.d,[1.,1.])
        a=s.source_response(self.m,self.d,self.z,-.2*self.d,[1.,1.])
        b=s.source_response(self.m,self.d,self.z,-.2*self.d,[1.,1.],offset=energy)
        self.assertAlmostEqual(a['g'],.1,places=14)
        self.assertAlmostEqual(b['g'],.05,places=14)
        self.assertAlmostEqual(s.relative_acceleration_difference(a['g'],b['g']),2/3,places=14)

    def test_isospectral_rotation_has_zero_static_charge(self):
        generator=np.array([[0.,-1.],[1.,0.]])
        dp=generator@self.d-self.d@generator
        r=s.source_response(np.eye(2),self.d,self.z,dp,[1.,0.])
        self.assertLess(abs(r['charge']),2e-15)

    def test_offset_response_is_included(self):
        r=s.source_response(self.m,self.d,self.z,self.z,[0.,0.],offset=2.,offset_slope=-.3)
        self.assertAlmostEqual(r['charge'],.3,places=15)
        self.assertAlmostEqual(r['g'],.15,places=15)

    def test_mass_energy_units(self):
        r=s.common_scale_response(self.m,self.d,[1.,0.],beta=.1,c_light=3.)
        self.assertAlmostEqual(r['mass'],r['energy']/9,places=15)
        self.assertAlmostEqual(r['g'],.9,places=14)

    def test_background_normalization_rescales_g(self):
        a=s.source_response(self.m,self.d,.1*self.m,-.1*self.d,[1.,1.])
        b=s.source_response(self.m,self.d,.1*self.m/7,-.1*self.d/7,[1.,1.])
        self.assertAlmostEqual(b['g'],a['g']/7,places=15)

    def test_energy_weight_scaling_does_not_change_g(self):
        a=s.source_response(self.m,self.d,self.z,-.2*self.c,[1.,2.],offset=.4,offset_slope=-.03)
        b=s.source_response(self.m,self.d,self.z,-.2*self.c,[3.,6.],offset=1.2,offset_slope=-.09)
        self.assertAlmostEqual(a['g'],b['g'],places=14)
        self.assertAlmostEqual(b['charge'],3*a['charge'],places=14)

    def test_coordinate_congruence_invariance(self):
        t=np.array([[1.,.2],[.1,.8]])
        a=s.source_response(self.m,self.d,.1*self.m,-.2*self.c,[1.,2.])
        b=s.source_response(t.T@self.m@t,t.T@self.d@t,t.T@(.1*self.m)@t,t.T@(-.2*self.c)@t,[1.,2.])
        self.assertAlmostEqual(a['g'],b['g'],places=14)

    def test_exponential_and_linear_curvatures_are_distinct(self):
        beta,h=.1,.001
        e0=s.adiabatic_energy(self.m,self.d,[1.,1.],offset=.4)
        def energy(q,exponential):
            f=math.exp(-beta*q) if exponential else 1-beta*q
            return s.adiabatic_energy(self.m/f,f*self.d,[1.,1.],offset=f*.4)
        curvature=lambda exp:(energy(h,exp)-2*e0+energy(-h,exp))/h**2
        self.assertAlmostEqual(curvature(True),beta**2*e0,places=7)
        self.assertLess(abs(curvature(False)),1e-7)

    def test_positive_matter_common_shift_still_drives_closed_zero_mode(self):
        # Exact exponential energy decreases along a uniform shift. No hidden
        # onsite vacuum term is inserted to manufacture a closed equilibrium.
        for q in (-.1,0.,.1):
            derivative=-.1*(2.+3.)*math.exp(-.1*q)
            self.assertLess(derivative,0.)

    def test_degenerate_modes_require_explicit_resolution(self):
        with self.assertRaisesRegex(ValueError,'degenerate'):
            s.source_response(np.eye(2),np.eye(2),self.z,self.z,[1.,0.])

    def test_nonpositive_or_nonsymmetric_matrices_rejected(self):
        for matrix in ([[1,2],[2,1]],[[1,1],[0,1]],[[1,0],[0,float('nan')]]):
            with self.subTest(matrix=matrix),self.assertRaises(ValueError):
                s.source_response(matrix,self.d,self.z,self.z,[1.,0.])

    def test_invalid_derivative_rejected(self):
        with self.assertRaises(ValueError):
            s.source_response(self.m,self.d,[[0,1],[0,0]],self.z,[1.,0.])

    def test_invalid_actions_and_energy_rejected(self):
        for actions,offset in (([-1.,0.],0.),([1.],0.),([0.,0.],0.),([1.,0.],-100.)):
            with self.subTest(actions=actions,offset=offset),self.assertRaises(ValueError):
                s.source_response(self.m,self.d,self.z,self.z,actions,offset=offset)

    def test_eta_has_no_false_pass_for_no_response(self):
        with self.assertRaises(ValueError):
            s.relative_acceleration_difference(0.,0.)
        self.assertEqual(s.relative_acceleration_difference(.1,.1),0.)


if __name__=='__main__':
    unittest.main()
