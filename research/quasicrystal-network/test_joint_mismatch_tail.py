"""Joint dose and signed primitives: no per-member L1 requirement."""
import unittest
import numpy as np
from scipy.integrate import quad
from scipy.special import fresnel
from test_forced_content_budget import state,sealed_tents
from test_constrained_delay_energy import geometry,histories
from test_shared_phasor_multitone_tail import force_pair,shared
from test_approx_shared_phasor_tail import approximate,variable_commands
from test_phasor_variation_multitone_tail import sealed_commands
from test_disturbed_multitone_envelope import zero_bound
from test_polytopic_multitone_envelope import volume_vertex,force_segment
from test_integrable_multitone_tail import exponential_nodes
from constrained_delay_energy import content_energy
from forced_content_budget import forcing_dual_norm,resonant_sealed_control
from periodic_content_certificate import periodic_reference
from multitone_content_bound import multitone_content_bound
from joint_mismatch_tail import joint_mismatch_tail


def joint(b,groups,V,D,lo=None,hi=None,d=(1.,),sets=None,W=None,J=0.,R=None):
    if R is None:R=np.eye(9)
    if lo is None:lo=np.zeros(len(R))
    if hi is None:hi=np.zeros(len(R))
    if sets is None:sets=[np.zeros((1,7)) for _ in d]
    if W is None:W=np.zeros((1,7))
    return joint_mismatch_tail(b,groups,d,sets,W,J,V,D,lo,hi,R,'nodes')


def middle_refs(g):
    return [periodic_reference(g,.7,s*volume_vertex(.01)[:5],np.zeros(2)) for s in (1.,-1.)]


class JointMismatchTests(unittest.TestCase):
    def test_01_zero_error_budgets_recover_stage44(self):
        g=geometry();b=multitone_content_bound(state(g),force_pair(g,-.8));e=joint(b,[(0,1)],[2.],0.);old=shared(b,[(0,1)],[2.]).envelope
        np.testing.assert_array_equal(e.all_time_absolute_cap,old.all_time_absolute_cap)
        self.assertEqual(e.residual_excess_energy_cap,old.residual_excess_energy_cap)

    def test_02_stage45_budgets_reproduce_stage45(self):
        g=geometry();b=multitone_content_bound(state(g),force_pair(g,-.8));old=approximate(b,[(0,1)],[2.],[.3,1.])
        e=joint(b,[(0,1)],[2.],old.mismatch_dose_cap,-old.mismatch_center_radius,old.mismatch_center_radius)
        np.testing.assert_array_equal(e.all_time_absolute_cap,old.all_time_absolute_cap)
        self.assertEqual(e.residual_excess_energy_cap,old.residual_excess_energy_cap)

    def test_03_persistent_correlated_member_errors_can_cancel_jointly(self):
        g=sealed_tents();refs=force_pair(g);b=multitone_content_bound(state(g,zero=True),refs);e=joint(b,[(0,1)],[0.],0.)
        # Each actual command=-1 forever vs nominal +1: each member L=infinite.
        x=sealed_commands(g,refs,[(60.,[-1.,-1.],[0.,0.],np.zeros(7))],np.linspace(0.,60.,101))
        np.testing.assert_allclose(x,0.,atol=2e-18)
        self.assertEqual(e.all_time_absolute_cap[7],0.)
        with self.assertRaises(ValueError):approximate(b,[(0,1)],[0.],[np.inf,np.inf])

    def test_04_joint_nonzero_pulse_preserves_source_cancellation_before_norm(self):
        g=sealed_tents();refs=force_pair(g,-.8);b=multitone_content_bound(state(g,zero=True),refs);D=2*abs(sum(r.source_phasor[5] for r in refs))
        e=joint(b,[(0,1)],[0.],D);old=approximate(b,[(0,1)],[0.],[2.,2.]);t=np.linspace(0.,61.,121)
        x=sealed_commands(g,refs,[(1.,[-1.,-1.],[0.,0.],np.zeros(7)),(60.,[1.,1.],[0.,0.],np.zeros(7))],t)
        self.assertLess(D,old.mismatch_dose_cap)
        self.assertTrue(np.all(e.all_time_absolute_cap<=old.all_time_absolute_cap+3e-17))
        self.assertTrue(np.all(np.abs(x)<=e.all_time_absolute_cap+3e-17))

    def test_05_signed_primitive_sharpens_a_pure_content_slip(self):
        g=sealed_tents();refs=middle_refs(g);b=multitone_content_bound(state(g,zero=True),refs);h=np.pi/(2*.7);hi=np.zeros(9);hi[2]=.02/.7
        e=joint(b,[(0,1)],[0.],0.,hi=hi);old=approximate(b,[(0,1)],[0.],[0.,2*h]);t=np.unique(np.r_[np.linspace(0.,h+40.,121),h])
        x=sealed_commands(g,refs,[(h,[1.,-1.],[0.,0.],np.zeros(7)),(40.,[1.,1.],[0.,0.],np.zeros(7))],t)
        self.assertLess(e.all_time_absolute_cap[2],old.all_time_absolute_cap[2])
        self.assertAlmostEqual(e.all_time_absolute_cap[2],.02/.7)
        self.assertTrue(np.all(np.abs(x)<=e.all_time_absolute_cap+3e-16))

    def test_06_zero_final_primitive_does_not_bound_its_past_peak(self):
        g=sealed_tents();b=zero_bound(state(g,zero=True));u=volume_vertex(.01);hi=np.zeros(9);hi[2]=.01;e=joint(b,[(0,)],[0.],0.,hi=hi)
        seg=[(1.,[1.],[0.],u),(1.,[1.],[0.],-u),(10.,[1.],[0.],np.zeros(7))]
        x=sealed_commands(g,b.references,seg,[0.,1.,2.,12.])
        self.assertAlmostEqual(x[1,2],.01);self.assertAlmostEqual(x[-1,2],0.)
        self.assertGreater(x[1,2],abs(x[-1,2]))
        self.assertTrue(np.all(np.abs(x)<=e.all_time_absolute_cap+3e-17))

    def test_07_error_primitive_interval_must_include_its_zero_initial_value(self):
        g=sealed_tents();b=zero_bound(state(g))
        for lo,hi in (([.1],[1.]),([-1.],[-.1]),([1.],[-1.])):
            with self.assertRaises(ValueError):joint(b,[(0,)],[0.],0.,lo,hi,R=np.eye(9)[7:8])

    def test_08_fresnel_chirp_has_bounded_primitive_without_absolute_integrability(self):
        g=sealed_tents();refs=middle_refs(g);b=multitone_content_bound(state(g,zero=True),refs);hi=np.zeros(9);hi[2]=.04
        e=joint(b,[(0,1)],[0.],0.,-hi,hi);t=np.linspace(0.,12.,181)
        c=lambda s:np.exp(1j*(s*s-.7*s))
        x=variable_commands(g,refs,[c,lambda s:-c(s)],t)
        expected=.02*np.sqrt(np.pi/2)*fresnel(t*np.sqrt(2/np.pi))[1]
        np.testing.assert_allclose(x[:,2],expected,atol=2e-11)
        self.assertTrue(np.all(np.abs(x)<=e.all_time_absolute_cap+2e-11))
        self.assertEqual(e.residual_excess_energy_cap,0.)
        self.assertGreater(np.max(np.abs(x[:,2])),.01)
        for s in (0.,1.,4.,12.):
            self.assertGreaterEqual(abs(c(s)-1)+abs(-c(s)-1),2.-1e-15)
            self.assertEqual(forcing_dual_norm(g,np.cos(s*s)*.02*volume_vertex(1.)[:5],np.zeros(2)),0.)

    def test_09_bounded_signed_force_integral_does_not_control_resonant_energy(self):
        g=sealed_tents();w=1/np.sqrt(24);F=.0001;times=(np.pi/2+2*np.pi*np.array([0.,10.]))/w
        control=resonant_sealed_control(g,w,[1.,0.],F,times)
        self.assertGreater(abs(control.coordinates[1,0]),10*abs(control.coordinates[0,0]))
        # Integral f is bounded by F/w, but integral |f| grows by 4F/w per cycle.
        dose=quad(lambda t:abs(F*np.cos(w*t)),0.,2*np.pi/w,points=[np.pi/(2*w),3*np.pi/(2*w)])[0]
        self.assertAlmostEqual(dose,4*F/w,delta=3e-18)
        b=zero_bound(state(g,zero=True))
        with self.assertRaises(ValueError):joint(b,[(0,)],[0.],np.inf)

    def test_10_zero_dose_does_not_bound_an_uncontrolled_content_primitive(self):
        g=sealed_tents();refs=middle_refs(g);b=multitone_content_bound(state(g,zero=True),refs);t=np.array([0.,1.,10.])
        c=lambda s:np.exp(-.7j*s);x=variable_commands(g,refs,[c,lambda s:-c(s)],t)
        np.testing.assert_allclose(x[:,2],.02*t,atol=2e-13)
        self.assertEqual(forcing_dual_norm(g,.02*volume_vertex(1.)[:5],np.zeros(2)),0.)
        hi=np.zeros(9);hi[2]=np.inf
        with self.assertRaises(ValueError):joint(b,[(0,1)],[0.],0.,hi=hi)

    def test_11_existing_profile_and_noncutoff_tail_remain_in_nominal(self):
        g=sealed_tents();refs=force_pair(g);b=multitone_content_bound(state(g,zero=True),refs);f=np.r_[np.zeros(5),.0002,0.]
        e=joint(b,[(0,1)],[0.],.0002,sets=[f[None,:]],W=force_segment(),J=2.)
        t=np.linspace(0.,61.,121);x=sealed_commands(g,refs,[(1.,[1.,-1.],[0.,0.],f),(60.,[1.,1.],[0.,0.],np.zeros(7))],t)+exponential_nodes(g,.001,.5,t)
        self.assertTrue(np.all(np.abs(x)<=e.all_time_absolute_cap+3e-17))
        self.assertTrue(np.all(np.abs(x[t>=1.])<=e.after_profile_absolute_cap+3e-17))

    def test_12_opposite_initial_waves_survive_zero_joint_error(self):
        g=geometry();a=content_energy(g,np.zeros(5),np.zeros(2),np.zeros(2),histories(g,.001,-.001));saved=[h.right.copy() for h in a.histories]
        e=joint(multitone_content_bound(a,force_pair(g)),[(0,1)],[0.],0.)
        self.assertAlmostEqual(e.residual_excess_energy_cap,8e-6,delta=3e-20)
        self.assertGreater(e.all_time_absolute_cap[7],0.)
        for h,x in zip(a.histories,saved):np.testing.assert_array_equal(h.right,x)

    def test_13_joint_force_dose_and_volume_primitive_both_contribute(self):
        g=sealed_tents();b=zero_bound(state(g,zero=True));u=volume_vertex(.01);f=np.r_[np.zeros(5),.0002,0.];hi=np.zeros(9);hi[2]=.01
        e=joint(b,[(0,)],[0.],.0002,hi=hi)
        seg=[(1.,[1.],[0.],u+f),(1.,[1.],[0.],-u),(40.,[1.],[0.],np.zeros(7))];t=np.unique(np.r_[np.linspace(0.,42.,121),1.,2.])
        x=sealed_commands(g,b.references,seg,t)
        self.assertGreater(e.error_energy_readout_radius[7],0.);self.assertGreater(e.center_primitive_radius[2],0.)
        self.assertTrue(np.all(np.abs(x)<=e.all_time_absolute_cap+3e-17))
        for v in x[::15]:
            a=content_energy(g,v[:5],v[5:7],v[7:],[])
            self.assertLessEqual(a.excess_energy,e.residual_excess_energy_cap+3e-19)

    def test_14_nonzero_actual_initial_motion_counted_once(self):
        g=sealed_tents();a=state(g);b=multitone_content_bound(a,force_pair(g));e=joint(b,[(0,1)],[0.],0.)
        x=sealed_commands(g,b.references,[(40.,[-1.,-1.],[0.,0.],np.zeros(7))],np.linspace(0.,40.,101),initial=a.physical_state)
        self.assertAlmostEqual(e.residual_excess_energy_cap,a.excess_energy,delta=3e-19)
        self.assertTrue(np.all(np.abs(x)<=e.all_time_absolute_cap+3e-17))

    def test_15_negative_signed_readout_needs_lower_support_as_well_as_upper(self):
        g=sealed_tents();b=zero_bound(state(g,zero=True));R=np.zeros((2,9));R[:,2]=[-2.,3.]
        e=joint(b,[(0,)],[0.],0.,[-.02,0.],[0.,.03],R=R);u=volume_vertex(.01)
        x=sealed_commands(g,b.references,[(1.,[1.],[0.],u),(1.,[1.],[0.],-u)],[0.,1.,2.])
        np.testing.assert_allclose(e.all_time_absolute_cap,[.02,.03],atol=3e-17)
        self.assertTrue(np.all(np.abs(x@R.T)<=e.all_time_absolute_cap+3e-17))

    def test_16_readout_specific_contract_does_not_certify_unobserved_center(self):
        g=sealed_tents();refs=middle_refs(g);b=multitone_content_bound(state(g,zero=True),refs);R=np.eye(9)[7:8]
        e=joint(b,[(0,1)],[0.],0.,R=R);c=lambda s:np.exp(-.7j*s)
        x=variable_commands(g,refs,[c,lambda s:-c(s)],np.array([0.,1.,10.]))
        self.assertAlmostEqual(x[-1,2],.2,delta=3e-13)
        np.testing.assert_array_equal(x@R.T,np.zeros((3,1)))
        self.assertEqual(e.all_time_absolute_cap[0],0.)

    def test_17_larger_dose_and_supports_do_not_reduce_caps(self):
        g=geometry();b=multitone_content_bound(state(g),force_pair(g,-.8));last=None
        for s in (0.,.1,1.):
            e=joint(b,[(0,1)],[2.],s*.001,-s*np.ones(9),s*np.ones(9))
            if last is not None:self.assertTrue(np.all(e.all_time_absolute_cap>=last))
            last=e.all_time_absolute_cap

    def test_18_scaling_sources_dose_and_primitive_supports(self):
        g=sealed_tents();a=state(g,zero=True);out=[]
        for scale in (1.,3.):
            refs=[periodic_reference(g,.7,np.zeros(5),[s*scale*.0001,0.]) for s in (1.,-.8)]
            out.append(joint(multitone_content_bound(a,refs),[(0,1)],[2.],scale*.0001,-scale*.01*np.ones(9),scale*.02*np.ones(9)))
        np.testing.assert_allclose(out[1].all_time_absolute_cap,3*out[0].all_time_absolute_cap,atol=4e-17)
        self.assertAlmostEqual(out[1].residual_excess_energy_cap,9*out[0].residual_excess_energy_cap,delta=4e-19)

    def test_19_residual_norms_added_before_energy_square(self):
        g=sealed_tents();b=multitone_content_bound(state(g,zero=True),force_pair(g,-.8));e=joint(b,[(0,1)],[2.],.00008)
        self.assertGreater(e.residual_excess_energy_cap,e.nominal.envelope.residual_excess_energy_cap+.5*e.joint_dose_cap**2)

    def test_20_prior_nominal_validation_retained(self):
        g=sealed_tents();b=multitone_content_bound(state(g),force_pair(g))
        with self.assertRaises(ValueError):joint(b,[(0,)],[0.],0.)
        with self.assertRaises(ValueError):joint(b,[(0,1)],[np.inf],0.)
        with self.assertRaises(ValueError):joint(b,[(0,1)],[0.],0.,J=np.inf)
        with self.assertRaises(ValueError):joint(b,[(0,1)],[0.],0.,R=np.eye(8))

    def test_21_invalid_joint_dose_rejected(self):
        b=zero_bound(state(sealed_tents()))
        for value in (None,-1.,np.inf,np.nan,True,'1',1j,[1.]):
            with self.assertRaises(ValueError):joint(b,[(0,)],[0.],value)

    def test_22_invalid_primitive_support_rejected(self):
        b=zero_bound(state(sealed_tents()));R=np.eye(9)[7:8]
        for value in (None,[],[0.,0.],[np.inf],[np.nan],[True],['0'],[1j],0.):
            # Pass explicitly to the core so None is not the helper's default.
            with self.assertRaises(ValueError):joint_mismatch_tail(b,[(0,)],[1.],[np.zeros((1,7))],np.zeros((1,7)),0.,[0.],0.,value,[0.],R,'q1')

    def test_23_outputs_are_readonly_and_original_basis_retained(self):
        g=geometry();a=state(g);b=multitone_content_bound(a,force_pair(g,-.8));e=joint(b,[(0,1)],[2.],.0001,-np.ones(9),np.ones(9))
        self.assertIs(e.nominal.original_bound,b);self.assertIs(e.nominal.grouped_bound.initial_analysis,a)
        for x in (e.center_primitive_lower,e.center_primitive_upper,e.center_primitive_radius,e.error_energy_readout_radius,e.all_time_absolute_cap):
            with self.assertRaises(ValueError):x.flat[0]=9.

    def test_24_multiple_carrier_groups_and_joint_error_pulse(self):
        g=sealed_tents();refs=force_pair(g,-.8,.7)+force_pair(g,-.5,.8);b=multitone_content_bound(state(g,zero=True),refs);f=np.r_[np.zeros(5),.0001,0.]
        e=joint(b,[(0,1),(2,3)],[0.,0.],.0001);t=np.linspace(0.,61.,121)
        x=sealed_commands(g,refs,[(1.,[1.]*4,[0.]*4,f),(60.,[1.]*4,[0.]*4,np.zeros(7))],t)
        self.assertTrue(np.all(np.abs(x)<=e.all_time_absolute_cap+3e-17))


if __name__=='__main__':unittest.main(verbosity=2)
