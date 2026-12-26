"""Geometry, variational and numerical checks; no SDF fluid validation."""
import math
import unittest
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import brentq
import triangular_gap_added_mass as t


class TriangularGapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results={(m,f,n):t.solve_gap(degree=m,closure_fraction=f,n=n)
                     for m in (2,3) for f in (0.,.2) for n in (8,16,32,64)}

    def test_open_fan_geometry(self):
        f=t.face_integrals()
        self.assertAlmostEqual(f['delta']+5*math.acos(1/3),2*math.pi,places=14)
        self.assertAlmostEqual(f['area'],math.sqrt(3)/4,places=14)

    def test_graph_matches_cartesian_normal_displacements(self):
        for m in (2,3):
            g=t.graph_geometry(.6,degree=m,closure_fraction=.2);f=g['face']
            a=f['half_gap_angle'];r=f['radial_height'];d=g['squeeze'];psi=.6**m
            upper=r*.6*np.array([math.cos(a),math.sin(a)])+d*psi/2*np.array([math.sin(a),-math.cos(a)])
            lower=r*.6*np.array([math.cos(a),-math.sin(a)])+d*psi/2*np.array([math.sin(a),math.cos(a)])
            self.assertAlmostEqual(upper[0],lower[0],places=14)
            self.assertAlmostEqual(upper[0],g['x'],places=14)
            self.assertAlmostEqual(upper[1]-lower[1],g['gap'],places=14)

    def test_engaged_heel_and_assumed_zero_slope(self):
        for m in (2,3):
            g=t.graph_geometry(0.,degree=m,closure_fraction=.2)
            self.assertEqual(g['x'],0.);self.assertEqual(g['gap'],0.)
            self.assertEqual(m*0.**(m-1),0.)

    def test_triangular_pressure_area_integral(self):
        q,w=leggauss(8);u=(q+1)/2;w=w/2
        for m in (2,3):
            f=t.face_integrals(degree=m)
            value=f['radial_height']*f['edge']*sum(w*(1-u)*u**m)
            self.assertAlmostEqual(value,f['pressure_area'],places=14)

    def test_triangular_solid_mass_fraction(self):
        q,w=leggauss(8);u=(q+1)/2;w=w/2
        for m in (2,3):
            self.assertAlmostEqual(2*sum(w*(1-u)*u**(2*m)),t.face_integrals(degree=m)['mass_fraction'],places=14)
        self.assertAlmostEqual(t.face_integrals(degree=2)['mass_fraction'],1/15)
        self.assertAlmostEqual(t.face_integrals(degree=3)['mass_fraction'],1/28)

    def test_triangular_bending_integral(self):
        q,w=leggauss(8);u=(q+1)/2;w=w/2
        for m in (2,3):
            f=t.face_integrals(degree=m);r=f['radial_height']
            curvature=m*(m-1)*u**(m-2)/r**2
            value=f['edge']*r*sum(w*(1-u)*curvature**2)
            self.assertAlmostEqual(value,f['bending_per_plate_rigidity'],places=12)

    def test_moving_projection_jacobian(self):
        u=.6;h=1e-6
        for m in (2,3):
            g=t.graph_geometry(u,degree=m,closure_fraction=.2)
            fd=(t.graph_geometry(u+h,degree=m,closure_fraction=.2)['x']-t.graph_geometry(u-h,degree=m,closure_fraction=.2)['x'])/(2*h)
            self.assertAlmostEqual(fd,g['x_u'],places=9)

    def test_eulerian_squeeze_source_includes_moving_projection(self):
        h=1e-5
        for m in (2,3):
            for u in (.2,.5,.8):
                g=t.graph_geometry(u,degree=m,closure_fraction=.2);x=float(g['x'])
                def at_fixed_x(fraction):
                    v=brentq(lambda a:float(t.graph_geometry(a,degree=m,closure_fraction=fraction)['x'])-x,0.,1.,xtol=1e-14)
                    return float(t.graph_geometry(v,degree=m,closure_fraction=fraction)['gap'])
                derivative=(at_fixed_x(.2+h)-at_fixed_x(.2-h))/(2*h*g['face']['critical_squeeze'])
                self.assertAlmostEqual(-derivative*g['x_u'],g['source_pullback'],places=9)

    def test_closure_decreases_both_positive_energy_coefficients(self):
        for m in (2,3):
            for fraction in (-.2,0.,.2,.4):
                g=t.graph_geometry(np.linspace(.001,1,100),degree=m,closure_fraction=fraction)
                self.assertTrue(np.all(g['a_u']>0) and np.all(g['a_z']>0))
                self.assertTrue(np.all(g['a_u_derivative']<0) and np.all(g['a_z_derivative']<0))

    def test_discrete_kinetic_operator_positive(self):
        a=self.results[2,0.,8]['stiffness'].toarray()
        np.testing.assert_allclose(a,a.T,atol=1e-15)
        self.assertGreater(np.linalg.eigvalsh(a)[0],0.)

    def test_energy_and_load_definitions_agree(self):
        for m in (2,3):
            r=self.results[m,.2,16];p=r['free_potential']
            self.assertAlmostEqual(float(p@(r['stiffness']@p)),r['added_mass'],places=13)

    def test_vented_outflow_equals_total_wall_squeeze(self):
        for m in (2,3):
            r=self.results[m,.2,32]
            self.assertAlmostEqual(r['source_integral'],r['pressure_area'],places=13)
            self.assertAlmostEqual(r['total_outflow'],r['source_integral'],places=12)

    def test_nested_mesh_variational_convergence(self):
        for m in (2,3):
            for f in (0.,.2):
                values=[self.results[m,f,n]['added_mass'] for n in (8,16,32,64)]
                self.assertTrue(np.all(np.diff(values)>0))
                self.assertLess((values[-1]-values[-2])/values[-1],.01)

    def test_analytic_mass_shape_derivative(self):
        h=1e-5
        for m in (2,3):
            r=self.results[m,.2,16]
            hi=t.solve_gap(degree=m,closure_fraction=.2+h,n=16)['added_mass']
            lo=t.solve_gap(degree=m,closure_fraction=.2-h,n=16)['added_mass']
            fd=(hi-lo)/(2*h*r['face']['critical_squeeze'])
            self.assertAlmostEqual(fd/r['mass_squeeze_derivative'],1.,places=7)

    def test_narrowing_increases_reference_squeeze_inertia(self):
        for m in (2,3):
            self.assertGreater(self.results[m,.2,64]['added_mass'],self.results[m,0.,64]['added_mass'])
            self.assertGreater(self.results[m,.2,64]['mass_squeeze_derivative'],0.)

    def test_geometric_units_scale_correctly(self):
        a=self.results[2,.2,16];b=t.solve_gap(edge=1.5,closure_fraction=.2,n=16)
        self.assertAlmostEqual(b['added_mass']/a['added_mass'],1.5**3,places=11)
        self.assertAlmostEqual(b['mass_squeeze_derivative']/a['mass_squeeze_derivative'],1.5**2,places=10)

    def test_density_scaling(self):
        a=self.results[2,.2,16];b=t.solve_gap(closure_fraction=.2,n=16,fluid_density=3.2)
        self.assertAlmostEqual(b['added_mass']/a['added_mass'],3.2,places=13)

    def test_domain_motion_is_not_omitted_from_derivative(self):
        g=t.graph_geometry(.8,degree=3,closure_fraction=.2);f=g['face']
        frozen=-.8**3*math.cos(f['half_gap_angle'])/g['x_u']
        self.assertGreater(abs(g['a_u_derivative']-frozen),1e-5)

    def test_shared_squeeze_matrix_is_coupled_and_positive_semidefinite(self):
        r=self.results[2,0.,16];a=r['squeeze_mass_matrix']
        np.testing.assert_allclose(a@np.ones(2),0.,atol=1e-15)
        self.assertLess(a[0,1],0.)
        np.testing.assert_allclose(np.linalg.eigvalsh(a),[0.,2*r['added_mass']],atol=1e-15)
        v=np.array([.5,-.5]);self.assertAlmostEqual(float(v@a@v),r['added_mass'],places=14)

    def test_profile_choice_matters_and_wall_load_is_consistent(self):
        self.assertGreater(self.results[2,0.,64]['added_mass']/self.results[3,0.,64]['added_mass'],3.)
        np.testing.assert_array_equal(self.results[2,0.,16]['rhs'],self.results[2,.2,16]['rhs'])

    def test_sealed_incompressible_squeeze_is_not_mean_subtracted(self):
        with self.assertRaisesRegex(ValueError,'No mean subtraction'):t.solve_gap(boundary='sealed')

    def test_domain_and_resource_guards(self):
        with self.assertRaises(ValueError):t.solve_gap(closure_fraction=.8)
        with self.assertRaises(ValueError):t.solve_gap(n=128)
        with self.assertRaises(ValueError):t.solve_gap(degree=4)
        with self.assertRaises(ValueError):t.solve_gap(edge=0.)
        with self.assertRaises(ValueError):t.solve_gap(boundary='unidentified')
        with self.assertRaises(ValueError):t.solve_gap(fluid_density=-1.)

    def test_pressure_release_only_on_declared_outer_edges(self):
        r=self.results[2,0.,16];nodes=r['nodes'];u=nodes[:,0];z=nodes[:,1]
        boundary=np.isclose(np.abs(z),(1-u)/2)
        np.testing.assert_array_equal(r['potential'][boundary],0.)
        heel=(u==0)&(~boundary)
        self.assertTrue(np.any(r['potential'][heel]>0.))

    def test_quadrature_stability_and_discrete_variational_bound(self):
        r=self.results[3,.2,16]
        high=t.solve_gap(degree=3,closure_fraction=.2,n=16,quadrature_order=6)
        self.assertLess(abs(high['added_mass']/r['added_mass']-1),1e-9)
        trial=max(r['rhs']**2/r['stiffness'].diagonal())
        self.assertGreaterEqual(r['added_mass'],trial)
        self.assertLess(r['relative_residual'],1e-9)


if __name__=='__main__':unittest.main()
