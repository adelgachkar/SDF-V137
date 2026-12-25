"""Published sign cases plus internal numerical/Maxwell controls; not SDF tests."""
import math
import unittest
import numpy as np
from numpy.polynomial.legendre import leggauss
from optical_pulling_reference import (
    PAPER_RADII_UM, evaluate_reference, electric_mie_coefficients,
    beam_coefficients, incident_fields, mode_fields, angular_amplitude,
    surface_integrals, legendre_modes,
)


class OpticalPullingReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = [evaluate_reference(r) for r in PAPER_RADII_UM]

    def test_01_published_203_um_case_pulls(self):
        r = self.results[0]
        self.assertEqual(r.radius_um, 2.03)
        self.assertLess(r.force_over_psca_c_far, 0)
        self.assertGreater(r.scattered_axial_cosine, r.incident_axial_cosine)

    def test_02_published_219_um_case_pushes(self):
        r = self.results[1]
        self.assertEqual(r.radius_um, 2.19)
        self.assertGreater(r.force_over_psca_c_far, 0)
        self.assertLess(r.scattered_axial_cosine, r.incident_axial_cosine)

    def test_03_finite_surface_stress_matches_far_momentum(self):
        for r in self.results:
            self.assertLess(r.force_disagreement, 1e-10)

    def test_04_closed_surface_energy_is_balanced(self):
        for r in self.results:
            self.assertLess(r.relative_energy_residual, 1e-10)
            self.assertLess(r.relative_scattered_power_disagreement, 1e-10)

    def test_05_incident_beam_alone_has_no_closed_surface_force_or_power(self):
        u,w = leggauss(256)
        for q in (5., 17., 39.):
            power, force = surface_integrals(q,u,w,incident_fields(q,u))
            self.assertLess(abs(power), 1e-10)
            self.assertLess(abs(force), 1e-10)

    def test_06_lossless_mie_coefficients_obey_unitarity(self):
        for x in (1., 5., 12., 13.):
            for eps in (1.5, 2.53, 4.):
                a = electric_mie_coefficients(x,eps,64)
                self.assertLess(float(np.max(np.abs(a.real-np.abs(a)**2))),1e-12)

    def test_07_index_matched_sphere_does_not_scatter(self):
        a=electric_mie_coefficients(12.,1.,64)
        np.testing.assert_array_equal(a,np.zeros(64,dtype=complex))
        with self.assertRaises(ValueError):evaluate_reference(2.,relative_permittivity=1.)

    def test_08_multipole_incident_fields_match_analytic_bessel_fields(self):
        u=np.linspace(-1.,1.,63)
        for q in (1.,13.,35.):
            for angle in (35.,78.5):
                exact=incident_fields(q,u,angle)
                expanded=mode_fields(q,u,beam_coefficients(angle,80),False)
                for a,b in zip(exact,expanded):
                    np.testing.assert_allclose(a,b,atol=2e-12,rtol=2e-12)

    def test_09_multipole_order_converges(self):
        for r in self.results:
            lower=evaluate_reference(r.radius_um,nmax=32)
            self.assertAlmostEqual(lower.force_over_psca_c_far,r.force_over_psca_c_far,places=10)
            self.assertLess(lower.force_disagreement,1e-9)

    def test_10_angular_quadrature_converges(self):
        for r in self.results:
            lower=evaluate_reference(r.radius_um,quadrature=128)
            self.assertAlmostEqual(lower.force_over_psca_c_far,r.force_over_psca_c_far,places=10)
            self.assertLess(lower.force_disagreement,1e-9)

    def test_11_stress_force_independent_of_exterior_surface_radius(self):
        for r in self.results:
            for ratio in (1.05,2.,3.):
                other=evaluate_reference(r.radius_um,surface_ratio=ratio)
                self.assertAlmostEqual(other.force_over_psca_c_stress,r.force_over_psca_c_far,places=9)
                self.assertLess(other.relative_energy_residual,1e-9)

    def test_12_normalized_angular_density_integrates_to_one(self):
        u,w=leggauss(256)
        for r in self.results:
            f=angular_amplitude(u,r.size_parameter)
            density=np.abs(f)**2/(2*r.scattered_power_dimensionless)
            self.assertAlmostEqual(float(2*math.pi*(w@density)),1.,places=12)
            self.assertTrue(np.all(density>=0))

    def test_13_reference_is_scale_invariant_at_fixed_size_parameter(self):
        for r in self.results:
            other=evaluate_reference(r.radius_um*3.,wavelength_um=r.wavelength_um*3.)
            self.assertAlmostEqual(other.force_over_psca_c_far,r.force_over_psca_c_far,places=11)

    def test_14_mie_dipole_matches_rayleigh_limit(self):
        x=1e-3; eps=2.53
        a=electric_mie_coefficients(x,eps,3)
        leading=-1j*(2/3)*(eps-1)/(eps+2)*x**3
        self.assertLess(abs(a[0]/leading-1),1e-5)
        self.assertLess(abs(a[1]),abs(a[0])*1e-5)

    def test_15_input_validation_does_not_silently_add_absorption_or_fit(self):
        for radius in (0.,-1.,math.nan,math.inf,True,'2.03'):
            with self.subTest(radius=radius):
                with self.assertRaises(ValueError):evaluate_reference(radius)
        for kw in ({'relative_permittivity':2.53+.01j},{'relative_permittivity':-1.},
                   {'cone_degrees':0.},{'cone_degrees':90.},{'cone_degrees':180.},
                   {'surface_ratio':1.},{'nmax':0},{'nmax':32.5},
                   {'quadrature':2},{'quadrature':True}):
            with self.subTest(kw=kw):
                with self.assertRaises(ValueError):evaluate_reference(2.03,**kw)

    def test_16_legendre_endpoints_and_input_immutability(self):
        u=np.array([-1.,-.3,.4,1.]); before=u.copy()
        p,d=legendre_modes(u,20)
        n=np.arange(1,21)
        np.testing.assert_allclose(p[:,0],(-1.)**n)
        np.testing.assert_allclose(p[:,-1],np.ones(20))
        np.testing.assert_allclose(d[:,-1],n*(n+1)/2)
        np.testing.assert_allclose(d[:,0],(-1.)**(n-1)*n*(n+1)/2)
        np.testing.assert_array_equal(u,before)

    def test_17_diagonal_only_diagnostic_removes_pull_not_total_scattered_power(self):
        # Mathematical ablation ONLY: not the same physical sphere response,
        # nor an assumption of independent multipoles or synchronized channels.
        u,w=leggauss(256)
        _,d=legendre_modes(u,64)
        c0=math.cos(math.radians(78.5))
        _,d0=legendre_modes([c0],64)
        l=np.arange(1,65)
        for r in self.results:
            a=electric_mie_coefficients(r.size_parameter,2.53,64)
            b=(2*l+1)*d0[:,0]/(l*(l+1))
            terms=(a*b)[:,None]*(-np.sqrt(1-u*u)[None,:]*d)
            full=np.abs(np.sum(terms,axis=0))**2
            diagonal=np.sum(np.abs(terms)**2,axis=0)
            self.assertAlmostEqual(float(w@full)/float(w@diagonal),1.,places=12)
            g_diag=float(w@(u*diagonal))/float(w@diagonal)
            self.assertLess(abs(g_diag),1e-12)
            self.assertGreater(c0-g_diag,0.)


if __name__=='__main__':
    unittest.main()
