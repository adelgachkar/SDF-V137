"""Material-volume and uniform-work tests, not full moving acoustic coupling."""
import math
import unittest
import numpy as np
from scipy.integrate import quad
import moving_receiver_volume_work as m
import triangular_gap_added_mass as base


class MovingReceiverVolumeTests(unittest.TestCase):
    def test_same_triangular_graph_is_used(self):
        u=np.linspace(0,1,9)
        a=m.edge_kinematics(u,degree=3,closure_fraction=.2)
        b=base.graph_geometry(u,degree=3,closure_fraction=.2)
        np.testing.assert_array_equal(a['x'],b['x']);np.testing.assert_array_equal(a['gap'],b['gap'])

    def test_reference_edge_length(self):
        b=m.volume_budget();f=b['face']
        expected=math.hypot(f['radial_height']*math.cos(f['half_gap_angle']),.5)
        self.assertAlmostEqual(b['receiver_length'],expected,places=14)

    def test_edge_arclength_derivative(self):
        u=np.linspace(.1,1,9);h=1e-5;dc=base.face_integrals()['critical_squeeze']
        a=m.edge_kinematics(u,closure_fraction=.2)
        hi=m.edge_kinematics(u,closure_fraction=.2+h)['arc_density']
        lo=m.edge_kinematics(u,closure_fraction=.2-h)['arc_density']
        np.testing.assert_allclose((hi-lo)/(2*h*dc),a['arc_derivative'],rtol=1e-7,atol=1e-10)

    def test_edge_arclength_second_derivative(self):
        h=1e-4;dc=base.face_integrals()['critical_squeeze']
        a=m.edge_kinematics(.7,closure_fraction=.2)
        hi=m.edge_kinematics(.7,closure_fraction=.2+h)['arc_derivative']
        lo=m.edge_kinematics(.7,closure_fraction=.2-h)['arc_derivative']
        self.assertAlmostEqual(float((hi-lo)/(2*h*dc)/a['arc_second_derivative']),1.,places=7)

    def test_exact_gap_volume_matches_independent_quadrature(self):
        for degree in (2,3):
            for fraction in (-.2,0.,.2,.4):
                b=m.volume_budget(degree=degree,closure_fraction=fraction)
                self.assertAlmostEqual(b['gap_volume'],b['gap_volume_quadrature'],places=14)

    def test_gap_volume_first_derivative(self):
        h=1e-5
        for degree in (2,3):
            b=m.volume_budget(degree=degree,closure_fraction=.2);dc=b['face']['critical_squeeze']
            hi=m.volume_budget(degree=degree,closure_fraction=.2+h)['gap_volume_quadrature']
            lo=m.volume_budget(degree=degree,closure_fraction=.2-h)['gap_volume_quadrature']
            self.assertAlmostEqual((hi-lo)/(2*h*dc),b['gap_volume_derivative'],places=10)

    def test_gap_volume_second_derivative(self):
        h=1e-4;b=m.volume_budget(closure_fraction=.2);dc=b['face']['critical_squeeze']
        hi=m.volume_budget(closure_fraction=.2+h)['gap_volume_derivative']
        lo=m.volume_budget(closure_fraction=.2-h)['gap_volume_derivative']
        self.assertAlmostEqual((hi-lo)/(2*h*dc),b['gap_volume_second_derivative'],places=11)

    def test_receiver_volume_derivative(self):
        h=1e-5;b=m.volume_budget(closure_fraction=.2);dc=b['face']['critical_squeeze']
        hi=m.volume_budget(closure_fraction=.2+h)['receiver_volumes']
        lo=m.volume_budget(closure_fraction=.2-h)['receiver_volumes']
        np.testing.assert_allclose((hi-lo)/(2*h*dc),b['receiver_volume_derivatives'],rtol=1e-7,atol=1e-12)

    def test_receiver_volume_second_derivative(self):
        h=1e-4;b=m.volume_budget(degree=3,closure_fraction=.2);dc=b['face']['critical_squeeze']
        hi=m.volume_budget(degree=3,closure_fraction=.2+h)['receiver_volume_derivatives']
        lo=m.volume_budget(degree=3,closure_fraction=.2-h)['receiver_volume_derivatives']
        np.testing.assert_allclose((hi-lo)/(2*h*dc),b['receiver_volume_second_derivatives'],rtol=1e-7,atol=1e-12)

    def test_reynolds_wall_flux_is_not_total_material_volume_rate(self):
        for degree in (2,3):
            for fraction in (-.2,0.,.2,.4):
                b=m.volume_budget(degree=degree,closure_fraction=fraction)
                self.assertAlmostEqual(b['eulerian_wall_flux'],-b['gap_volume_derivative']+b['projected_boundary_sweep'],places=13)
                self.assertGreater(b['projected_boundary_sweep'],0.)

    def test_boundary_sweep_derivative(self):
        h=1e-5;b=m.volume_budget(closure_fraction=.2);dc=b['face']['critical_squeeze']
        hi=m.volume_budget(closure_fraction=.2+h)['projected_boundary_sweep']
        lo=m.volume_budget(closure_fraction=.2-h)['projected_boundary_sweep']
        self.assertAlmostEqual((hi-lo)/(2*h*dc),b['boundary_sweep_derivative'],places=11)

    def test_net_compression_matches_total_volume_derivative(self):
        h=1e-5;b=m.volume_budget(closure_fraction=.2);dc=b['face']['critical_squeeze']
        hi=m.volume_budget(closure_fraction=.2+h)['total_volume']
        lo=m.volume_budget(closure_fraction=.2-h)['total_volume']
        self.assertAlmostEqual(-(hi-lo)/(2*h*dc),b['net_compression_area'],places=10)
        expected=b['eulerian_wall_flux']-b['projected_boundary_sweep']-sum(b['receiver_volume_derivatives'])
        self.assertAlmostEqual(expected,b['net_compression_area'],places=13)

    def test_net_compression_derivative(self):
        h=1e-5;b=m.volume_budget(closure_fraction=.2);dc=b['face']['critical_squeeze']
        hi=m.volume_budget(closure_fraction=.2+h)['net_compression_area']
        lo=m.volume_budget(closure_fraction=.2-h)['net_compression_area']
        self.assertAlmostEqual((hi-lo)/(2*h*dc),b['net_compression_area_derivative'],places=11)

    def test_uniform_pressure_virtual_work_reciprocity(self):
        b=m.volume_budget(closure_fraction=.2)
        for p in (-2.,1.,3.):
            for rate in (-.3,.2):
                w=m.pressure_work(b,p,rate)
                self.assertEqual(w['power_on_body']+w['power_into_fluid'],0.)
                self.assertAlmostEqual(w['power_on_body'],p*b['total_volume_derivative']*rate,places=14)

    def test_omitting_geometry_creates_a_nonzero_power_defect(self):
        b=m.volume_budget();w=m.pressure_work(b,2.,.3)
        self.assertGreater(w['omitted_geometry_power'],0.)
        self.assertGreater(abs(b['eulerian_wall_flux']/b['net_compression_area']-1),.01)

    def test_uniform_energy_is_nonnegative_and_zero_at_reference(self):
        ref=m.volume_budget()['total_volume']
        for fraction in (-.2,0.,.2,.4):
            e=m.uniform_bulk_witness(m.volume_budget(closure_fraction=fraction),ref)
            self.assertGreaterEqual(e['energy'],0.)
        self.assertEqual(m.uniform_bulk_witness(m.volume_budget(),ref)['energy'],0.)
        tiny=m.uniform_bulk_witness(m.volume_budget(closure_fraction=1e-8),ref)
        self.assertGreater(tiny['energy'],0.)

    def test_energy_shape_derivative_is_pressure_reaction(self):
        h=1e-5;ref=m.volume_budget()['total_volume'];b=m.volume_budget(closure_fraction=.2)
        dc=b['face']['critical_squeeze'];e=m.uniform_bulk_witness(b,ref)
        hi=m.uniform_bulk_witness(m.volume_budget(closure_fraction=.2+h),ref)['energy']
        lo=m.uniform_bulk_witness(m.volume_budget(closure_fraction=.2-h),ref)['energy']
        self.assertAlmostEqual((hi-lo)/(2*h*dc),e['reaction'],places=10)

    def test_pressure_tangent_contains_geometry_second_derivative(self):
        h=1e-5;ref=m.volume_budget()['total_volume'];b=m.volume_budget(closure_fraction=.2)
        dc=b['face']['critical_squeeze'];e=m.uniform_bulk_witness(b,ref)
        hi=m.uniform_bulk_witness(m.volume_budget(closure_fraction=.2+h),ref)['reaction']
        lo=m.uniform_bulk_witness(m.volume_budget(closure_fraction=.2-h),ref)['reaction']
        self.assertAlmostEqual((hi-lo)/(2*h*dc),e['tangent_stiffness'],places=9)
        without_geometry=e['bulk_modulus']*b['total_volume_derivative']**2/b['total_volume']
        self.assertGreater(e['tangent_stiffness'],without_geometry)

    def test_energy_rate_matches_pressure_work_along_a_path(self):
        t=.3;h=1e-5;ref=m.volume_budget()['total_volume'];dc=base.face_integrals()['critical_squeeze']
        fraction=lambda time:.15+.05*math.sin(time)
        energy=lambda time:m.uniform_bulk_witness(m.volume_budget(closure_fraction=fraction(time)),ref)['energy']
        b=m.volume_budget(closure_fraction=fraction(t));e=m.uniform_bulk_witness(b,ref)
        rate=dc*.05*math.cos(t);power=m.pressure_work(b,e['pressure'],rate)['power_into_fluid']
        self.assertAlmostEqual((energy(t+h)-energy(t-h))/(2*h),power,places=11)

    def test_closed_quasistatic_volume_path_does_not_create_work(self):
        ref=m.volume_budget()['total_volume'];dc=base.face_integrals()['critical_squeeze']
        def power(time):
            b=m.volume_budget(closure_fraction=.15+.1*math.sin(time))
            e=m.uniform_bulk_witness(b,ref)
            return m.pressure_work(b,e['pressure'],dc*.1*math.cos(time))['power_into_fluid']
        work=quad(power,0.,2*math.pi,epsabs=1e-12)[0]
        self.assertLess(abs(work),1e-12)

    def test_geometric_units_and_energy_scaling(self):
        a=m.volume_budget(closure_fraction=.2);b=m.volume_budget(edge=2.,closure_fraction=.2)
        self.assertAlmostEqual(b['total_volume']/a['total_volume'],8.,places=13)
        self.assertAlmostEqual(b['net_compression_area']/a['net_compression_area'],4.,places=13)
        self.assertAlmostEqual(b['total_volume_second_derivative']/a['total_volume_second_derivative'],2.,places=12)
        ea=m.uniform_bulk_witness(a,m.volume_budget()['total_volume'])
        eb=m.uniform_bulk_witness(b,m.volume_budget(edge=2.)['total_volume'])
        self.assertAlmostEqual(eb['energy']/ea['energy'],8.,places=12)

    def test_distinct_receiver_areas_and_quadrature(self):
        a=m.volume_budget(degree=3,closure_fraction=.2,receiver_areas=(.01,.02))
        b=m.volume_budget(degree=3,closure_fraction=.2,receiver_areas=(.01,.02),quadrature_order=24)
        self.assertAlmostEqual(a['receiver_volumes'][1]/a['receiver_volumes'][0],2.,places=14)
        np.testing.assert_allclose(a['receiver_volumes'],b['receiver_volumes'],rtol=1e-13)

    def test_previous_vented_component_is_not_modified_or_replaced(self):
        before=base.solve_gap(n=8)
        m.volume_budget(closure_fraction=.2)
        after=base.solve_gap(n=8)
        self.assertEqual(before['added_mass'],after['added_mass'])
        np.testing.assert_array_equal(before['rhs'],after['rhs'])
        self.assertAlmostEqual(before['pressure_area'],m.volume_budget()['eulerian_wall_flux'],places=14)

    def test_explicit_input_guards(self):
        with self.assertRaises(ValueError):m.volume_budget(edge=0.)
        with self.assertRaises(ValueError):m.volume_budget(degree=4)
        with self.assertRaises(ValueError):m.volume_budget(closure_fraction=.9)
        with self.assertRaises(ValueError):m.volume_budget(receiver_areas=(0.,.01))
        with self.assertRaises(ValueError):m.volume_budget(quadrature_order=2)
        b=m.volume_budget()
        with self.assertRaises(ValueError):m.uniform_bulk_witness(b,0.)
        with self.assertRaises(ValueError):m.uniform_bulk_witness(b,b['total_volume'],bulk_modulus=0.)
        with self.assertRaises(ValueError):m.pressure_work(b,float('nan'),1.)


if __name__=='__main__':unittest.main()
