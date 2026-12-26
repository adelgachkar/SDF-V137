"""Conditional coherent-delay functional tests, not empirical gravity tests."""
import math
import unittest
import numpy as np
from scipy.optimize import brentq
import coherent_delay_response as d


class DelayResponseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tau=np.array([1.,math.sqrt(2)])
        cls.s=d.coupler()
        cls.roots=d.two_loop_resonances(cls.tau)[:6]
        cls.extra=.6
        cls.buffered=d.two_loop_resonances(cls.tau+cls.extra)[:6]

    def test_junction_unitarity(self):
        np.testing.assert_allclose(self.s.conj().T@self.s,np.eye(2),atol=2e-16)

    def test_return_map_preserves_complex_amplitude_norm(self):
        u=d.return_map(2.7,self.s,self.tau)
        v=np.array([.3+.4j,-.7+.2j])
        self.assertAlmostEqual(np.vdot(u@v,u@v).real,np.vdot(v,v).real,places=14)

    def test_characteristic_matches_complex_determinant(self):
        for w in (.1,1.,3.2,10.):
            determinant=np.linalg.det(np.eye(2)-d.return_map(w,self.s,self.tau))
            phase=.23+w*sum(self.tau)/2
            ref=2*np.exp(1j*phase)*d.two_loop_characteristic(w,self.tau)
            self.assertLess(abs(determinant-ref),3e-15)

    def test_reference_resonances_satisfy_return_condition(self):
        self.assertEqual(len(self.roots),6)
        for w in self.roots:
            result=d.mode_response(w,self.s,self.tau,self.tau)
            self.assertLess(result['resonance_error'],2e-12)
            self.assertGreater(result['phase_frequency_slope'],0.)

    def test_common_delay_response(self):
        for w in self.roots:
            self.assertAlmostEqual(d.mode_response(w,self.s,self.tau,self.tau)['gamma'],1.,places=13)

    def test_partial_response_is_dwell_weighted(self):
        for w in self.roots:
            result=d.mode_response(w,self.s,self.tau,[1.,0.])
            weights=result['probabilities']
            expected=weights[0]/(weights@self.tau)
            self.assertAlmostEqual(result['gamma'],expected,places=14)
            self.assertGreaterEqual(result['gamma'],0.)
            self.assertLessEqual(result['gamma'],1.)

    def test_partial_response_is_not_universal(self):
        gamma=[d.mode_response(w,self.s,self.tau,[1.,0.])['gamma'] for w in self.roots]
        self.assertGreater(max(gamma)-min(gamma),.1)

    def test_common_scaling_return_map_identity(self):
        q=.07
        np.testing.assert_allclose(d.return_map(2.1,self.s,math.exp(q)*self.tau),
                                   d.return_map(math.exp(q)*2.1,self.s,self.tau),atol=2e-16)

    def test_common_scaling_resonances(self):
        q=.07
        shifted=d.two_loop_resonances(math.exp(q)*self.tau)[:6]
        np.testing.assert_allclose(shifted*math.exp(q),self.roots,rtol=2e-12,atol=2e-13)

    def test_partial_derivative_matches_followed_root(self):
        h=1e-5
        for w in self.roots[:3]:
            def shifted(q):
                tau=self.tau*np.array([math.exp(q),1.])
                return brentq(lambda x:d.two_loop_characteristic(x,tau),w-.02,w+.02,xtol=1e-14)
            numerical=(shifted(h)-shifted(-h))/(2*h)
            self.assertAlmostEqual(numerical,d.mode_response(w,self.s,self.tau,[1.,0.])['frequency_slope'],places=8)

    def test_single_channel_analytic_limit(self):
        tau=1.2
        result=d.mode_response(2*math.pi/tau,[[1.]], [tau],[.3*tau])
        self.assertAlmostEqual(result['gamma'],.3,places=14)

    def test_fixed_internal_delay_is_in_denominator(self):
        for w in self.buffered:
            s=np.exp(1j*w*self.extra)*self.s
            result=d.mode_response(w,s,self.tau,self.tau,junction_omega=1j*self.extra*s)
            residence=float(result['probabilities']@self.tau)
            self.assertAlmostEqual(result['gamma'],residence/(residence+self.extra),places=13)

    def test_co_scaled_internal_delay_restores_common_response(self):
        for w in self.buffered:
            s=np.exp(1j*w*self.extra)*self.s
            result=d.mode_response(w,s,self.tau,self.tau,
                                   junction_q=1j*w*self.extra*s,junction_omega=1j*self.extra*s)
            self.assertAlmostEqual(result['gamma'],1.,places=13)

    def test_fixed_buffer_derivative_matches_followed_root(self):
        w=self.buffered[2];h=1e-5
        def shifted(q):
            return brentq(lambda x:d.two_loop_characteristic(x,math.exp(q)*self.tau+self.extra),
                          w-.02,w+.02,xtol=1e-14)
        s=np.exp(1j*w*self.extra)*self.s
        response=d.mode_response(w,s,self.tau,self.tau,junction_omega=1j*self.extra*s)
        self.assertAlmostEqual((shifted(h)-shifted(-h))/(2*h),response['frequency_slope'],places=8)

    def test_variable_junction_phase_is_not_omitted(self):
        w=self.roots[1];slope=.2
        result=d.mode_response(w,self.s,self.tau,self.tau,junction_q=1j*slope*self.s)
        residence=float(result['probabilities']@self.tau)
        self.assertAlmostEqual(result['gamma'],1+slope/(w*residence),places=13)

    def test_channel_relabeling_invariance(self):
        p=np.array([[0,1],[1,0]])
        w=self.roots[2]
        a=d.mode_response(w,self.s,self.tau,[1.,0.])
        b=d.mode_response(w,p@self.s@p,self.tau[::-1],[0.,1.])
        self.assertAlmostEqual(a['gamma'],b['gamma'],places=13)

    def test_response_spread_implies_positive_energy_eta_bound(self):
        beta,delta=1.,.02
        gammas=[]
        for w in self.roots:
            result=d.mode_response(w,self.s,self.tau,self.tau*np.array([beta-delta,beta+delta]))
            gammas.append(result['gamma'])
            self.assertGreaterEqual(result['gamma'],beta-delta-1e-13)
            self.assertLessEqual(result['gamma'],beta+delta+1e-13)
        for a in gammas:
            for b in gammas:
                self.assertLessEqual(2*abs(a-b)/(a+b),d.positive_energy_eta_bound(beta,delta)+1e-13)

    def test_nonunitary_or_nontangent_junction_rejected(self):
        with self.assertRaises(ValueError):
            d.return_map(1.,2*self.s,self.tau)
        with self.assertRaises(ValueError):
            d.mode_response(self.roots[0],self.s,self.tau,self.tau,junction_q=self.s)

    def test_missing_resonance_or_nonpositive_delay_rejected(self):
        with self.assertRaises(ValueError):
            d.mode_response(1.,self.s,self.tau,self.tau)
        with self.assertRaises(ValueError):
            d.return_map(1.,self.s,[1.,0.])

    def test_degenerate_resonance_rejected(self):
        with self.assertRaisesRegex(ValueError,'degenerate'):
            d.mode_response(2*math.pi,np.eye(2),[1.,1.],[1.,1.])

    def test_scan_guards(self):
        with self.assertRaises(ValueError):
            d.two_loop_resonances(self.tau,scan_step=1.)
        with self.assertRaises(ValueError):
            d.two_loop_resonances(self.tau,omega_max=1e5)
        with self.assertRaises(ValueError):
            d.coupler(alpha=0.)

    def test_bound_domain(self):
        self.assertEqual(d.positive_energy_eta_bound(1.,0.),0.)
        self.assertAlmostEqual(d.positive_energy_eta_bound(1.,.02),.04,places=15)
        with self.assertRaises(ValueError):
            d.positive_energy_eta_bound(1.,1.)


if __name__=='__main__':
    unittest.main()
