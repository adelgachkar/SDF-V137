"""Independent analytic return-wave checks; energy is not a waveform proof."""
import math
import unittest
from fractions import Fraction
import numpy as np
from gauss_wave_transport import GaussCavityNetwork,AffineCavityConnection
from returned_wave_convergence import (AntisymmetricReturnReference,scalar_gauss_prefix,
    scalar_gauss_pressure_zeros,run_return_benchmark,observed_orders)


class ReturnReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.rows=[run_return_benchmark(n) for n in (8,16,32,64,128)]
    def test_01_before_first_return_pressure_is_exponential(self):
        r=AntisymmetricReturnReference()
        p,a,b,dp=r.values(.2)
        self.assertAlmostEqual(p,.2*math.exp(-.2));self.assertEqual(a,0.)
        self.assertAlmostEqual(b,p);self.assertAlmostEqual(dp,-p)
    def test_02_first_return_has_the_closed_exponential_polynomial(self):
        r=AntisymmetricReturnReference();s=.1
        p,a,b,dp=r.values(r.delay+Fraction(s))
        self.assertAlmostEqual(a,-.2*math.exp(-s))
        self.assertAlmostEqual(p,.2*math.exp(-s)*(math.exp(-.73)-2*s))
        self.assertAlmostEqual(dp,2*a-p)
    def test_03_analytic_reference_obeys_the_delay_relation_after_several_returns(self):
        r=AntisymmetricReturnReference(incoming=.03)
        for factor in (1.1,1.7,2.3,3.6,4.2):
            t=r.delay*Fraction(factor)
            self.assertAlmostEqual(r.values(t)[1],-r.values(t-r.delay)[2],places=13)
    def test_04_analytic_pressure_is_continuous_at_return_fronts(self):
        r=AntisymmetricReturnReference(incoming=.03);r._ensure(4)
        for k in range(1,5):
            A,P,Q=r.slabs[k-1]
            left=2*A+math.exp(-r.gamma*float(r.delay))*Q(float(r.delay))
            self.assertAlmostEqual(left,r.values(k*r.delay)[0],places=14)
    def test_05_reference_satisfies_local_ode_not_a_finer_numerical_run(self):
        r=AntisymmetricReturnReference();e=1e-6
        for t in (.2,.9,1.7,2.4):
            numerical=(r.values(t+e)[0]-r.values(t-e)[0])/(2*e)
            self.assertAlmostEqual(numerical,r.values(t)[3],delta=1e-9)
    def test_06_first_pressure_marker_has_a_closed_expression(self):
        r=AntisymmetricReturnReference();t=r.first_pressure_zero()
        self.assertAlmostEqual(t,.73+math.exp(-.73)/2)
        self.assertAlmostEqual(r.values(t)[0],0.,places=14)
        self.assertLess(r.values(t)[3],0.)
    def test_07_marker_is_not_asserted_when_outside_first_return_slab(self):
        with self.assertRaises(ValueError):AntisymmetricReturnReference(delay=.01).first_pressure_zero()
        with self.assertRaises(ValueError):AntisymmetricReturnReference(incoming=.01).first_pressure_zero()
    def test_08_scalar_prefix_matches_the_full_gauss_node_step(self):
        tau=.73;a=.02;s=.03
        edge=AffineCavityConnection(0,4,1.,tau,((tau,-a,-a-s*tau),),((tau,a,a+s*tau),))
        m=GaussCavityNetwork(np.ones(5),np.eye(2),np.zeros((5,2)),[edge],.04,[.1,0.,0.,0.,-.1],[0.,0.],[.1,.2])
        m.step(.04)
        self.assertAlmostEqual(m.p[0],scalar_gauss_prefix(.1,a,s,1.,.04),places=14)
    def test_09_cubic_prefix_root_is_evaluated_without_a_pressure_reset(self):
        roots=scalar_gauss_pressure_zeros(.1,-.1,0.,1.,.7)
        self.assertEqual(len(roots),1)
        self.assertAlmostEqual(scalar_gauss_prefix(.1,-.1,0.,1.,roots[0]),0.,places=14)
    def test_10_no_invented_zero_before_the_first_return(self):
        self.assertEqual(scalar_gauss_pressure_zeros(.2,0.,0.,1.,.73),())
    def test_11_initial_history_is_exact_and_identical_on_all_meshes(self):
        self.assertTrue(all(r.initial_history_error==0 for r in self.rows))
        self.assertTrue(all(r.steps==3*r.cells for r in self.rows))
    def test_12_energy_and_antisymmetry_hold_through_returns(self):
        self.assertTrue(all(r.relative_energy_error<1e-12 for r in self.rows))
        self.assertTrue(all(r.antisymmetry_error<1e-12 for r in self.rows))
    def test_13_accepted_endpoint_pressure_has_observed_fourth_order(self):
        orders=observed_orders(self.rows,'pressure_error')
        self.assertTrue(all(3.95<p<4.05 for p in orders))
    def test_14_returned_field_is_only_second_order_in_this_norm(self):
        orders=observed_orders(self.rows,'incoming_error')
        self.assertTrue(all(1.8<p<2.1 for p in orders))
    def test_15_marker_error_decreases_but_is_not_uniformly_fourth_order(self):
        errors=[r.marker_error for r in self.rows]
        self.assertTrue(all(a>b for a,b in zip(errors,errors[1:])))
        orders=observed_orders(self.rows,'relative_marker_error')
        self.assertLess(min(orders),2.);self.assertGreater(max(orders),4.)
    def test_16_marker_error_is_compatible_with_a_cubic_mesh_envelope_here(self):
        self.assertTrue(all(0<r.marker_error/r.max_step**3<.02 for r in self.rows))
        # This empirical envelope is not a general theorem or a tolerance tuning rule.
    def test_17_energy_accuracy_does_not_bound_returned_wave_accuracy(self):
        self.assertGreater(self.rows[0].incoming_error,.001)
        self.assertLess(self.rows[0].relative_energy_error,1e-12)
    def test_18_pressure_marker_is_amplitude_invariant_in_the_linear_subcase(self):
        r=run_return_benchmark(16,amplitude=.1)
        self.assertAlmostEqual(r.marker_time,self.rows[1].marker_time,places=12)
        self.assertAlmostEqual(r.pressure_error,self.rows[1].pressure_error,delta=1e-13)
    def test_19_cz_product_sets_pressure_reference_not_an_adjusted_delay(self):
        a=AntisymmetricReturnReference();b=AntisymmetricReturnReference(compliance=2.,impedance=.5)
        for t in (.3,1.,1.8):np.testing.assert_allclose(a.values(t),b.values(t),atol=1e-14)
        self.assertEqual(a.delay,b.delay)
    def test_20_invalid_grids_parameters_and_times_are_rejected(self):
        with self.assertRaises(ValueError):run_return_benchmark(12)
        with self.assertRaises(ValueError):run_return_benchmark(8,returns=1)
        with self.assertRaises(ValueError):AntisymmetricReturnReference(compliance=0.)
        with self.assertRaises(ValueError):AntisymmetricReturnReference().values(-.1)
        with self.assertRaises(ValueError):scalar_gauss_prefix(0.,0.,0.,-1.,.1)


if __name__=='__main__':unittest.main(verbosity=2)
