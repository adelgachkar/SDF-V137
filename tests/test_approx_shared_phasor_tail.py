"""Imperfect coherence: physical source-error bounds, not phase resets."""
import unittest
import numpy as np
from scipy.integrate import solve_ivp,quad
from test_forced_content_budget import state,sealed_tents
from test_constrained_delay_energy import geometry,histories
from test_periodic_content_certificate import U,F
from test_polytopic_multitone_envelope import force_segment,volume_vertex
from test_integrable_multitone_tail import exponential_nodes
from test_phasor_variation_multitone_tail import sealed_commands,command_variation
from test_shared_phasor_multitone_tail import shared,force_pair
from constrained_delay_energy import content_energy
from forced_content_budget import forcing_dual_norm,content_center
from periodic_content_certificate import periodic_reference
from multitone_content_bound import multitone_content_bound
from approx_shared_phasor_tail import approx_shared_phasor_tail


def approximate(b,groups,V,L,d=(1.,),sets=None,W=None,J=0.,R=None):
    if sets is None:sets=[np.zeros((1,7)) for _ in d]
    if W is None:W=np.zeros((1,7))
    if R is None:R=np.eye(9)
    return approx_shared_phasor_tail(b,groups,d,sets,W,J,V,L,R,'nodes')


def variable_commands(g,refs,commands,times):
    """Independent sealed p/v/q ODE; only supplied sources drive the state."""
    assert not g.tangent.edges
    tangent=g.tangent
    def rhs(t,x):
        source=sum((np.real(r.source_phasor*np.exp(1j*r.frequency*t)*c(t))
                    for r,c in zip(refs,commands)),np.zeros(7))
        return np.r_[(source[:5]-tangent.G@x[5:7])/tangent.C,
                     np.linalg.solve(tangent.M,tangent.G.T@x[:5]-tangent.geometric_tangent@x[7:]+source[5:]),x[5:7]]
    out=solve_ivp(rhs,(0.,float(times[-1])),np.zeros(9),t_eval=times,
        method='DOP853',rtol=2e-10,atol=1e-13,max_step=.2)
    assert out.success
    return out.y.T


class ApproxSharedTests(unittest.TestCase):
    def test_01_zero_mismatch_recovers_stage44(self):
        g=geometry();b=multitone_content_bound(state(g),force_pair(g,-.8));out=approximate(b,[(0,1)],[2.],[0.,0.]);old=shared(b,[(0,1)],[2.]).envelope
        np.testing.assert_array_equal(out.all_time_absolute_cap,old.all_time_absolute_cap)
        self.assertEqual(out.residual_excess_energy_cap,old.residual_excess_energy_cap)

    def test_02_complex_source_dual_coefficient_and_phase_basis_invariance(self):
        g=geometry();a=state(g,zero=True);values=[]
        for z in (1.,np.exp(.8j)):
            r=periodic_reference(g,.7,z*U,z*F);out=approximate(multitone_content_bound(a,[r]),[(0,)],[0.],[1.]);values.append(out.source_dual_rate_caps[0])
            expected=np.hypot(forcing_dual_norm(g,(z*U).real,(z*F).real),forcing_dual_norm(g,(z*U).imag,(z*F).imag))
            self.assertAlmostEqual(values[-1],expected)
        self.assertAlmostEqual(*values,delta=3e-18)

    def test_03_brief_pi_slip_breaks_exact_future_cancellation(self):
        g=sealed_tents();refs=force_pair(g);b=multitone_content_bound(state(g,zero=True),refs)
        out=approximate(b,[(0,1)],[0.],[0.,2.]);t=np.linspace(0.,61.,121)
        x=sealed_commands(g,refs,[(1.,[1.,-1.],[0.,0.],np.zeros(7)),(60.,[1.,1.],[0.,0.],np.zeros(7))],t)
        self.assertEqual(out.nominal.envelope.all_time_absolute_cap[7],0.)
        self.assertGreater(np.max(np.abs(x[:,7])),1e-5)
        self.assertAlmostEqual(out.mismatch_dose_cap,.0002)
        self.assertTrue(np.all(np.abs(x)<=out.all_time_absolute_cap+3e-17))

    def test_04_initial_command_discrepancy_is_not_an_instant_state_jump(self):
        g=sealed_tents();refs=force_pair(g);b=multitone_content_bound(state(g,zero=True),refs);caps=[]
        for h in (.1,.01):
            out=approximate(b,[(0,1)],[0.],[0.,2*h]);caps.append(out.all_time_absolute_cap)
            seg=[(h,[1.,-1.],[0.,0.],np.zeros(7)),(40.,[1.,1.],[0.,0.],np.zeros(7))]
            x=sealed_commands(g,refs,seg,np.r_[0.,h,np.linspace(h,40+h,81)])
            np.testing.assert_array_equal(x[0],np.zeros(9))
            self.assertTrue(np.all(np.abs(x)<=out.all_time_absolute_cap+3e-17))
        np.testing.assert_allclose(caps[1],.1*caps[0],atol=3e-18)

    def test_05_return_to_common_command_retains_free_response(self):
        g=sealed_tents();refs=force_pair(g);out=approximate(multitone_content_bound(state(g,zero=True),refs),[(0,1)],[0.],[0.,2.])
        x=sealed_commands(g,refs,[(1.,[1.,-1.],[0.,0.],np.zeros(7)),(60.,[1.,1.],[0.,0.],np.zeros(7))],[31.,61.])
        self.assertGreater(np.max(np.abs(x)),1e-5)
        self.assertTrue(np.all(np.abs(x)<=out.after_profile_absolute_cap+3e-17))

    def test_06_infinite_variation_can_have_summable_mismatch_duration(self):
        g=sealed_tents();refs=force_pair(g);b=multitone_content_bound(state(g,zero=True),refs);seg=[];end=0.;mass=0.
        for n in range(1,13):
            seg.append((n-end,[1.,1.],[0.,0.],np.zeros(7)));h=2.**(-n)
            seg.append((h,[1.,-1.],[0.,0.],np.zeros(7)));end=n+h;mass+=2*h
        seg.append((40.,[1.,1.],[0.,0.],np.zeros(7)))
        self.assertLess(mass,2.) # Full infinite sequence: mass<=2, but TV=4N diverges.
        np.testing.assert_array_equal(command_variation(seg),[0.,48.])
        out=approximate(b,[(0,1)],[0.],[0.,2.]);x=sealed_commands(g,refs,seg,np.linspace(0.,end+40.,131))
        self.assertTrue(np.all(np.abs(x)<=out.all_time_absolute_cap+3e-17))

    def test_07_noncutoff_exponential_phase_error(self):
        g=sealed_tents();refs=force_pair(g);b=multitone_content_bound(state(g,zero=True),refs);eps=.2
        # |exp(i eps exp(-t))-1| <= eps exp(-t), hence L<=eps on ALL future.
        out=approximate(b,[(0,1)],[0.],[0.,eps]);t=np.linspace(0.,60.,181)
        x=variable_commands(g,refs,[lambda t:1.,lambda t:np.exp(1j*eps*np.exp(-t))],t)
        self.assertTrue(np.all(np.abs(x)<=out.all_time_absolute_cap+2e-12))

    def test_08_decaying_phase_error_alone_does_not_give_finite_integral_budget(self):
        # cG=1,c=exp(i eps cos(wt)/(1+t)), source i*u on a zero-excess cell.
        # Error = -u eps cos^2(wt)/(1+t)+O((1+t)^-2): logarithmic center drift.
        w=.7;eps=.2;u=.01
        for T in (100.,1000.):
            f=lambda t:np.real(1j*u*np.exp(1j*w*t)*(np.exp(1j*eps*np.cos(w*t)/(1+t))-1))
            actual=quad(f,0.,T,epsabs=1e-11,limit=1000)[0]
            leading=-u*eps*quad(lambda t:np.cos(w*t)**2/(1+t),0.,T,epsabs=1e-11,limit=1000)[0]
            self.assertLessEqual(abs(actual-leading),u*eps**2/2+1e-12)
            self.assertLess(actual,-u*eps*.4*np.log(1+T))
        g=sealed_tents();b=multitone_content_bound(state(g,zero=True),force_pair(g))
        with self.assertRaises(ValueError):approximate(b,[(0,1)],[0.],[0.,np.inf])

    def test_09_zero_excess_dose_still_requires_mismatch_content_center(self):
        g=sealed_tents();a=state(g,zero=True);refs=[periodic_reference(g,.7,s*volume_vertex(.01)[:5],np.zeros(2)) for s in (1.,-1.)];h=np.pi/(2*.7)
        out=approximate(multitone_content_bound(a,refs),[(0,1)],[0.],[0.,2*h])
        x=sealed_commands(g,refs,[(h,[1.,-1.],[0.,0.],np.zeros(7)),(40.,[1.,1.],[0.,0.],np.zeros(7))],[h,h+40.])
        self.assertEqual(out.mismatch_dose_cap,0.)
        self.assertAlmostEqual(out.mismatch_center_radius[2],.02*h)
        self.assertAlmostEqual(x[0,2],.02/.7,delta=2e-16)
        np.testing.assert_allclose(x[1],x[0],atol=2e-16)
        self.assertTrue(np.all(np.abs(x)<=out.all_time_absolute_cap+3e-16))

    def test_10_center_rate_is_not_harmonic_content_amplitude(self):
        g=geometry();r=periodic_reference(g,.7,U,F);b=multitone_content_bound(state(g,zero=True),[r]);out=approximate(b,[(0,)],[0.],[1.])
        rate=np.array([np.sum(U[list(c.nodes)]) for c in g.components]);z=content_center(g,rate.real)+1j*content_center(g,rate.imag)
        np.testing.assert_allclose(out.source_center_rate_amplitudes[0],np.abs(z),atol=2e-17)
        np.testing.assert_allclose(1j*.7*r.content_phasor,rate,atol=2e-17)

    def test_11_physical_profile_and_infinite_tail_survive_separate_mismatch(self):
        g=sealed_tents();refs=force_pair(g);b=multitone_content_bound(state(g,zero=True),refs);f=np.r_[np.zeros(5),.0002,0.]
        out=approximate(b,[(0,1)],[0.],[0.,2.],sets=[f[None,:]],W=force_segment(),J=2.)
        t=np.linspace(0.,61.,121);x=sealed_commands(g,refs,[(1.,[1.,-1.],[0.,0.],f),(60.,[1.,1.],[0.,0.],np.zeros(7))],t)+exponential_nodes(g,.001,.5,t)
        self.assertTrue(np.all(np.abs(x)<=out.all_time_absolute_cap+3e-17))

    def test_12_nominal_bv_jump_and_member_slip_are_both_counted(self):
        g=sealed_tents();refs=force_pair(g,-.8);b=multitone_content_bound(state(g,zero=True),refs)
        seg=[(.5,[1.,1.],[0.,0.],np.zeros(7)),(.5,[1.,-1.],[0.,0.],np.zeros(7)),(1.,[1.,1.],[0.,0.],np.zeros(7)),(60.,[-1.,-1.],[0.,0.],np.zeros(7))]
        out=approximate(b,[(0,1)],[2.],[0.,1.]);x=sealed_commands(g,refs,seg,np.linspace(0.,62.,121))
        self.assertGreater(out.nominal.envelope.phasor_transport_norm_budget,0.)
        self.assertGreater(out.mismatch_dose_cap,0.)
        self.assertTrue(np.all(np.abs(x)<=out.all_time_absolute_cap+3e-17))

    def test_13_multiple_same_carrier_groups_keep_their_own_nominal_phase(self):
        g=sealed_tents();refs=force_pair(g,-.8)+force_pair(g,-.5);b=multitone_content_bound(state(g,zero=True),refs)
        out=approximate(b,[(0,1),(2,3)],[0.,0.],[0.,1.,0.,0.]);t=np.linspace(0.,60.5,121)
        x=sealed_commands(g,refs,[(.5,[1.,-1.,-1.,-1.],[0.]*4,np.zeros(7)),(60.,[1.,1.,-1.,-1.],[0.]*4,np.zeros(7))],t)
        self.assertTrue(np.all(np.abs(x)<=out.all_time_absolute_cap+3e-17))

    def test_14_different_carriers_across_groups(self):
        g=sealed_tents();refs=[periodic_reference(g,w,np.zeros(5),[.0001,0.]) for w in (.7,.8)];b=multitone_content_bound(state(g,zero=True),refs)
        out=approximate(b,[(0,),(1,)],[0.,0.],[0.,2.]);t=np.linspace(0.,61.,121)
        x=sealed_commands(g,refs,[(1.,[1.,-1.],[0.,0.],np.zeros(7)),(60.,[1.,1.],[0.,0.],np.zeros(7))],t)
        self.assertTrue(np.all(np.abs(x)<=out.all_time_absolute_cap+3e-17))

    def test_15_known_relative_complex_phase_is_retained(self):
        g=sealed_tents();refs=force_pair(g,1j);b=multitone_content_bound(state(g,zero=True),refs);out=approximate(b,[(0,1)],[0.],[0.,2.])
        x=sealed_commands(g,refs,[(1.,[1.,-1.],[0.,0.],np.zeros(7)),(60.,[1.,1.],[0.,0.],np.zeros(7))],np.linspace(0.,61.,121))
        self.assertTrue(np.all(np.abs(x)<=out.all_time_absolute_cap+3e-17))

    def test_16_source_scaling(self):
        g=geometry();a=state(g,zero=True);out=[]
        for scale in (1.,3.):
            refs=[periodic_reference(g,.7,scale*s*U,scale*s*F) for s in (1.,-.8)]
            out.append(approximate(multitone_content_bound(a,refs),[(0,1)],[2.],[0.,1.]))
        np.testing.assert_allclose(out[1].all_time_absolute_cap,3*out[0].all_time_absolute_cap,atol=4e-17)
        self.assertAlmostEqual(out[1].residual_excess_energy_cap,9*out[0].residual_excess_energy_cap,delta=4e-19)

    def test_17_larger_budget_never_reduces_returned_caps(self):
        g=geometry();b=multitone_content_bound(state(g),force_pair(g,-.8));last=None
        for mass in (0.,.1,1.,2.):
            out=approximate(b,[(0,1)],[2.],[0.,mass])
            if last is not None:self.assertTrue(np.all(out.all_time_absolute_cap>=last))
            last=out.all_time_absolute_cap

    def test_18_norms_added_before_squaring(self):
        g=sealed_tents();b=multitone_content_bound(state(g,zero=True),force_pair(g,-.8));out=approximate(b,[(0,1)],[2.],[0.,1.])
        self.assertGreater(out.residual_excess_energy_cap,out.nominal.envelope.residual_excess_energy_cap+.5*out.mismatch_dose_cap**2)

    def test_19_occupied_initial_histories_and_readonly_outputs(self):
        g=geometry();a=content_energy(g,np.zeros(5),np.zeros(2),np.zeros(2),histories(g,.001,-.001));saved=[h.right.copy() for h in a.histories];out=approximate(multitone_content_bound(a,force_pair(g)),[(0,1)],[0.],[0.,2.])
        self.assertAlmostEqual(out.nominal.envelope.residual_excess_energy_cap,8e-6,delta=3e-20)
        self.assertGreater(out.residual_excess_energy_cap,8e-6)
        for h,x in zip(a.histories,saved):np.testing.assert_array_equal(h.right,x)
        for x in (out.mismatch_mass_caps,out.source_dual_rate_caps,out.mismatch_center_radius,out.all_time_absolute_cap):
            with self.assertRaises(ValueError):x.flat[0]=9.

    def test_20_invalid_mismatch_caps_rejected(self):
        g=sealed_tents();b=multitone_content_bound(state(g),force_pair(g))
        for caps in ([],[1.],[1.,2.,3.],[0.,-1.],[0.,np.inf],[0.,np.nan],[0.,True],[0.,'1'],[0.,1j],None,1.):
            with self.assertRaises(ValueError):approximate(b,[(0,1)],[0.],caps)

    def test_21_prior_contract_validation_retained(self):
        g=sealed_tents();b=multitone_content_bound(state(g),force_pair(g))
        with self.assertRaises(ValueError):approximate(b,[(0,)],[0.],[0.,0.])
        with self.assertRaises(ValueError):approximate(b,[(0,1)],[np.inf],[0.,0.])
        with self.assertRaises(ValueError):approximate(b,[(0,1)],[0.],[0.,0.],J=np.inf)
        with self.assertRaises(ValueError):approximate(b,[(0,1)],[0.],[0.,0.],R=np.eye(8))

    def test_22_general_signed_readout(self):
        g=sealed_tents();refs=force_pair(g);b=multitone_content_bound(state(g,zero=True),refs);R=np.array([[1.,-1.,0.,0.,0.,.3,0.,-2.,1.],[0.,0.,1.,0.,0.,0.,1.,0.,.4]])
        out=approximate(b,[(0,1)],[0.],[0.,2.],R=R);t=np.linspace(0.,61.,121)
        x=sealed_commands(g,refs,[(1.,[1.,-1.],[0.,0.],np.zeros(7)),(60.,[1.,1.],[0.,0.],np.zeros(7))],t)
        self.assertTrue(np.all(np.abs(x@R.T)<=out.all_time_absolute_cap+3e-17))

    def test_23_zero_source_has_no_mismatch_cost(self):
        g=geometry();a=state(g);r=periodic_reference(g,.7,np.zeros(5),np.zeros(2));out=approximate(multitone_content_bound(a,[r]),[(0,)],[0.],[100.])
        self.assertEqual(out.mismatch_dose_cap,0.)
        np.testing.assert_array_equal(out.all_time_absolute_cap,out.nominal.envelope.all_time_absolute_cap)

    def test_24_complex_rate_inequalities_use_whole_joint_source(self):
        g=geometry();r=periodic_reference(g,.7,U,F);out=approximate(multitone_content_bound(state(g,zero=True),[r]),[(0,)],[0.],[1.]);rate=np.array([np.sum(U[list(c.nodes)]) for c in g.components])
        for theta in np.linspace(0.,2*np.pi,41):
            z=np.exp(1j*theta);s=np.real(r.source_phasor*z)
            self.assertLessEqual(forcing_dual_norm(g,s[:5],s[5:]),out.source_dual_rate_caps[0]+3e-17)
            np.testing.assert_array_less(np.abs(content_center(g,np.real(rate*z)))-3e-17,out.source_center_rate_amplitudes[0])


if __name__=='__main__':unittest.main(verbosity=2)
