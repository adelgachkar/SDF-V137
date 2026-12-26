"""Passive-junction mathematical tests; NOT physical SDF/EP validation."""
import math
import unittest
import numpy as np
from matter_energy_source import spectrum
from coherent_delay_response import return_map
import elastic_junction_response as e


class ElasticJunctionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p=e.reference_branch()
        cls.pulse=e.pulse_balance()

    def test_unitarity_at_multiple_frequencies(self):
        for w in (0.,.2,.8,1.7,2.3,4.):
            s=e.junction_response(w,**self.p)['S']
            np.testing.assert_allclose(s.conj().T@s,np.eye(2),atol=3e-15)

    def test_reciprocal_scattering(self):
        s=e.junction_response(1.7,**self.p)['S']
        np.testing.assert_allclose(s,s.T,atol=3e-16)

    def test_delay_matrix_hermitian(self):
        r=e.junction_response(1.7,**self.p)
        np.testing.assert_allclose(r['delay_matrix'],r['delay_matrix'].conj().T,atol=2e-14)

    def test_stored_energy_gives_positive_delay(self):
        for w in (0.,.2,1.,1.7,2.3,5.):
            r=e.junction_response(w,**self.p)
            self.assertGreater(np.min(np.linalg.eigvalsh(r['delay_matrix'])),0.)

    def test_exact_energy_delay_identity(self):
        for w in (.2,.8,1.7,2.3,4.):
            r=e.junction_response(w,**self.p)
            np.testing.assert_allclose(r['delay_matrix'],2*r['energy_matrix'],rtol=2e-13,atol=2e-14)

    def test_frequency_derivative_finite_difference(self):
        w=1.7;h=1e-6
        fd=(e.junction_response(w+h,**self.p)['S']-e.junction_response(w-h,**self.p)['S'])/(2*h)
        np.testing.assert_allclose(fd,e.junction_response(w,**self.p)['S_omega'],rtol=2e-8,atol=1e-9)

    def test_background_derivative_finite_difference(self):
        h=1e-6;w=1.7
        for y,z in ((-3.,-1.),(-3.,0.),(0.,-1.)):
            lo=e.junction_response(w,**e.reference_branch(-h,y,z))['S']
            hi=e.junction_response(w,**e.reference_branch(h,y,z))['S']
            expected=e.junction_response(w,**e.reference_branch(0.,y,z))['S_q']
            np.testing.assert_allclose((hi-lo)/(2*h),expected,rtol=2e-8,atol=1e-9)

    def test_finite_geometric_scattering_covariance(self):
        for q in (-.08,.08):
            for w in (.2,1.7,3.5):
                a=e.junction_response(w,**e.reference_branch(q))['S']
                b=e.junction_response(math.exp(q)*w,**self.p)['S']
                np.testing.assert_allclose(a,b,atol=4e-15)

    def test_infinitesimal_geometric_covariance(self):
        for w in (.2,.8,1.7,2.3,3.5):
            self.assertLess(e.junction_response(w,**self.p)['covariance_defect'],2e-14)

    def test_internal_frequencies_scale(self):
        q=.08;p=e.reference_branch(q)
        w0=spectrum(self.p['inertia'],self.p['stiffness'])[0]
        wq=spectrum(p['inertia'],p['stiffness'])[0]
        np.testing.assert_allclose(wq*math.exp(q),w0,atol=1e-14)

    def test_frequency_scaling_alone_is_insufficient(self):
        q=.08;p=e.reference_branch(q,impedance_exponent=0.)
        w0=spectrum(self.p['inertia'],self.p['stiffness'])[0]
        wq=spectrum(p['inertia'],p['stiffness'])[0]
        np.testing.assert_allclose(wq*math.exp(q),w0,atol=1e-14)
        a=e.junction_response(1.7,**p)['S']
        b=e.junction_response(1.7*math.exp(q),**e.reference_branch(0.,impedance_exponent=0.))['S']
        self.assertGreater(np.linalg.norm(a-b),1e-3)

    def test_fixed_young_modulus_breaks_covariance(self):
        self.assertGreater(e.junction_response(1.7,**e.reference_branch(young_exponent=0.))['covariance_defect'],.1)

    def test_static_compliance_limit(self):
        w=1e-7;r=e.junction_response(w,**self.p)
        b=np.diag(np.sqrt(self.p['impedances'])*self.p['levers'])
        np.testing.assert_allclose((r['S']-np.eye(2))/(2j*w),b@np.linalg.solve(self.p['stiffness'],b.T),atol=3e-8)

    def test_high_frequency_limit(self):
        self.assertLess(np.linalg.norm(e.junction_response(1e5,**self.p)['S']-np.eye(2)),3e-5)

    def test_instantaneous_power_balance(self):
        j,c=self.p['inertia'],self.p['stiffness']
        b=np.diag(np.sqrt(self.p['impedances'])*self.p['levers'])
        theta=np.array([.3,-.2]);v=np.array([-.5,.4]);a=np.array([.6,-.1])
        out=a-b@v
        acceleration=np.linalg.solve(j,2*b.T@a-b.T@b@v-c@theta)
        self.assertAlmostEqual(float(v@(j@acceleration+c@theta)),float(a@a-out@out),places=14)

    def test_both_faces_move_in_pulse_experiment(self):
        self.assertTrue(np.all(self.pulse['max_face_angles']>1e-3))
        self.assertTrue(np.all(self.pulse['max_face_angles']<.1))

    def test_pulse_energy_balance(self):
        self.assertLess(self.pulse['max_balance_error'],3e-9)

    def test_pulse_energy_is_returned_to_channels(self):
        p=self.pulse
        self.assertLess(p['remaining_face_energy']/p['incoming_energy'],1e-8)
        self.assertGreater(p['outgoing_energy']/p['incoming_energy'],1-1e-8)
        self.assertGreaterEqual(p['minimum_stored_energy'],0.)

    def test_open_junction_poles_stable(self):
        p=self.p
        poles=e.open_junction_poles(p['inertia'],p['stiffness'],p['levers'],p['impedances'])
        self.assertTrue(np.all(poles.real<0))

    def test_port_orientation_is_a_basis_change(self):
        p=dict(self.p);p['levers']=self.p['levers']*[-1.,1.];p['lever_q']=p['levers']
        d=np.diag([-1.,1.])
        s=e.junction_response(1.7,**self.p)['S']
        np.testing.assert_allclose(e.junction_response(1.7,**p)['S'],d@s@d,atol=3e-16)

    def test_invalid_physical_parameters_rejected(self):
        for key,value in [('inertia',np.zeros((2,2))),('stiffness',np.diag([1.,-1.])),
                          ('levers',[0.,1.]),('impedances',[1.,0.])]:
            p=dict(self.p);p[key]=value
            with self.assertRaises(ValueError):e.junction_response(1.,**p)

    def test_reference_domain_guards(self):
        with self.assertRaises(ValueError):e.reference_branch(.5)
        with self.assertRaises(ValueError):e.reference_branch(young_exponent=20.)
        with self.assertRaises(ValueError):e.junction_response(float('nan'),**self.p)

    def test_pulse_resource_guards(self):
        with self.assertRaises(ValueError):e.pulse_balance(duration=1000.)
        with self.assertRaises(ValueError):e.pulse_balance(points=20002)

    def test_full_coherent_return_map_covariance(self):
        q=.08;w=1.7;tau=np.array([1.,math.sqrt(2)])
        s=e.junction_response(w,**e.reference_branch(q))['S']
        s0=e.junction_response(math.exp(q)*w,**self.p)['S']
        np.testing.assert_allclose(return_map(w,s,math.exp(q)*tau),
                                   return_map(w*math.exp(q),s0,tau),atol=4e-15)


if __name__=='__main__':
    unittest.main()
