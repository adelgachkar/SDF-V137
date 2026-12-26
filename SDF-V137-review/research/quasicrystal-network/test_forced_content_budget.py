"""Forced identities/envelopes and an explicitly sealed resonance witness."""
import unittest
import numpy as np
from scipy.integrate import quad
from test_constrained_delay_energy import geometry,histories
from pressure_volume_coupling import fan_interface_control
from five_cavity_wave_network import FiveCavityWaveNetwork
from prestressed_delay_network import prestressed_tangent
from constrained_delay_energy import (content_geometry,content_energy,wave_history,
    content_readout_bounds,content_readout_dual_norms)
from forced_content_budget import (content_center,forcing_dual_norm,forced_power_balance,
    piecewise_forcing_envelope,resonant_sealed_control)


def sealed_tents():
    m=fan_interface_control().coupling
    n=FiveCavityWaveNetwork(np.ones(5),np.eye(2),m.G,(),.1,np.zeros(5),np.zeros(2),np.zeros(2))
    return content_geometry(prestressed_tangent(m,n))


def state(g=None,zero=False):
    g=geometry() if g is None else g
    if zero:return content_energy(g,np.zeros(5),np.zeros(2),np.zeros(2),histories(g))
    return content_energy(g,[.001,.002,-.001,0.,.003],[.0002,-.0003],[.003,.001],histories(g,.001,-.0003))


def instantaneous_trial(a,h,u,f):
    """First-order derivative check ONLY, not a trajectory integrator."""
    t=a.geometry.tangent;y=t.transform@a.physical_state;incoming=[]
    for z in a.histories:incoming.extend((z.left[-1],z.right[-1]))
    incoming=np.asarray(incoming);out=t.B.T@y-incoming
    dx=t.physical_map@(t.D@y+2*t.B@incoming+t.source_map@np.concatenate((u,f)))
    new=a.physical_state+h*dx;profiles=[]
    for j,z in enumerate(a.histories):
        d=z.durations.copy();d[-1]-=h
        profiles.append(wave_history(t,j,np.r_[h,d],np.r_[out[2*j],z.right],np.r_[out[2*j+1],z.left]))
    return content_energy(a.geometry,new[:5],new[5:7],new[7:],profiles)


class ForcedContentTests(unittest.TestCase):
    def test_01_shared_dual_norm_reproduces_previous_readout_bound(self):
        a=state();R=np.arange(27,dtype=float).reshape(3,9)/20
        norms=content_readout_dual_norms(a.geometry,R)
        b=content_readout_bounds(a,R,'declared outputs')
        np.testing.assert_allclose(b.radius,np.sqrt(2*a.excess_energy)*norms,atol=2e-17)

    def test_02_power_identity_subtracts_moving_content_minimum(self):
        a=state();u=np.array([.01,-.02,.03,0.,.01]);f=np.array([.002,-.001])
        p=forced_power_balance(a,u,f)
        self.assertAlmostEqual(p.raw_power-p.center_content_power,p.excess_power,delta=2e-20)
        self.assertGreater(abs(p.center_content_power),1e-8)
        self.assertAlmostEqual(p.content_rate[0],u.sum())

    def test_03_dual_source_norm_bounds_actual_signed_excess_power(self):
        a=state();rng=np.random.default_rng(3403)
        for _ in range(30):
            u=rng.normal(size=5);f=rng.normal(size=2);p=forced_power_balance(a,u,f)
            self.assertLessEqual(abs(p.excess_power),p.absolute_excess_power_bound+2e-17)

    def test_04_reversing_input_reverses_power_not_the_norm_budget(self):
        a=state();u=np.arange(5)*.01;f=np.array([.002,-.001])
        x=forced_power_balance(a,u,f);y=forced_power_balance(a,-u,-f)
        self.assertAlmostEqual(x.excess_power,-y.excess_power)
        self.assertAlmostEqual(x.forcing_dual_norm,y.forcing_dual_norm)

    def test_05_content_center_derivative_matches_independent_difference(self):
        a=state();u=np.arange(5)*.01;p=forced_power_balance(a,u,[.002,-.001]);h=1e-5
        derivative=(content_center(a.geometry,a.content+h*p.content_rate)-content_center(a.geometry,a.content-h*p.content_rate))/(2*h)
        np.testing.assert_allclose(derivative,p.center_parameter_rate,atol=8e-13)

    def test_06_full_history_transport_difference_checks_excess_power(self):
        a=state();u=np.array([.01,-.002,.003,0.,.001]);f=np.array([.002,-.001])
        exact=forced_power_balance(a,u,f);errors=[]
        for h in (1e-4,5e-5):
            new=instantaneous_trial(a,h,u,f)
            errors.append(abs((new.excess_energy-a.excess_energy)/h-exact.excess_power))
            np.testing.assert_allclose((new.content-a.content)/h,exact.content_rate,atol=2e-13)
        self.assertLess(errors[1]/errors[0],.501)
        self.assertLess(errors[1],2e-7)

    def test_07_zero_excess_energy_can_hide_a_growing_pressure_center(self):
        g=sealed_tents();a=state(g,zero=True);u=np.array([0.,0.,.01,0.,0.])
        self.assertEqual(forcing_dual_norm(g,u,np.zeros(2)),0.)
        R=np.zeros((1,9));R[0,2]=1
        e=piecewise_forcing_envelope(a,[2.,3.],[u,u],np.zeros((2,2)),R,'declared middle pressure')
        self.assertEqual(e.excess_energy_caps[-1],0.)
        self.assertAlmostEqual(e.readout_centers[-1,0],.05)
        self.assertAlmostEqual(e.prefix_absolute_caps[-1,0],.05)

    def test_08_no_automatic_all_time_bound_without_zero_after_declaration(self):
        a=state();args=([1.],np.zeros((1,5)),np.zeros((1,2)),np.eye(9),'nodes')
        x=piecewise_forcing_envelope(a,*args);y=piecewise_forcing_envelope(a,*args,zero_after=True)
        self.assertIsNone(x.all_time_absolute_cap)
        np.testing.assert_array_equal(y.all_time_absolute_cap,y.prefix_absolute_caps[-1])

    def test_09_zero_inputs_keep_content_center_and_excess_budget_constant(self):
        a=state();e=piecewise_forcing_envelope(a,[1.,2.],np.zeros((2,5)),np.zeros((2,2)),np.eye(9),'nodes')
        np.testing.assert_allclose(e.contents,np.tile(a.content,(3,1)),atol=0.)
        np.testing.assert_allclose(e.center_states,np.tile(a.center_state,(3,1)),atol=2e-17)
        np.testing.assert_allclose(e.excess_energy_caps,a.excess_energy,atol=3e-21)

    def test_10_signed_content_return_does_not_cancel_forcing_dose(self):
        a=state();u=np.array([.001,0.,0.,0.,0.])
        e=piecewise_forcing_envelope(a,[1.,1.],[u,-u],np.zeros((2,2)),np.eye(9),'nodes')
        np.testing.assert_allclose(e.contents[-1],a.content,atol=2e-18)
        self.assertGreater(e.forcing_dose[-1],0.)
        self.assertGreater(e.excess_energy_caps[-1],a.excess_energy)

    def test_11_splitting_same_constant_input_preserves_terminal_bound(self):
        a=state();u=np.array([.001,0.,0.,0.,0.]);f=np.array([.002,-.001])
        x=piecewise_forcing_envelope(a,[2.],[u],[f],np.eye(9),'nodes')
        y=piecewise_forcing_envelope(a,[.5,.5,1.],[u,u,u],[f,f,f],np.eye(9),'nodes')
        np.testing.assert_allclose(x.contents[-1],y.contents[-1],atol=2e-18)
        np.testing.assert_allclose(x.readout_radii[-1],y.readout_radii[-1],atol=3e-17)

    def test_12_prefix_caps_cover_continuous_within_segment_affine_envelopes(self):
        a=state();u=np.array([.001,-.002,0.,0.,.003]);f=np.array([.002,-.001]);R=np.eye(9)
        x=piecewise_forcing_envelope(a,[2.],[u],[f],R,'nodes')
        for h in (.1,.4,.9,1.5):
            midpoint=piecewise_forcing_envelope(a,[h],[u],[f],R,'nodes')
            self.assertTrue(np.all(np.abs(midpoint.readout_centers[-1])+midpoint.readout_radii[-1]<=x.prefix_absolute_caps[-1]+2e-17))

    def test_13_disconnected_component_sources_move_only_their_content(self):
        a=state(geometry(edges=((0,1),(2,3)),impedance=.5));u=np.array([.001,.002,.003,.004,.005])
        p=forced_power_balance(a,u,np.zeros(2))
        for i,c in enumerate(a.geometry.components):self.assertAlmostEqual(p.content_rate[i],u[list(c.nodes)].sum())
        e=piecewise_forcing_envelope(a,[2.],[u],[[0.,0.]],np.eye(9),'nodes')
        np.testing.assert_allclose(e.contents[-1]-a.content,2*p.content_rate,atol=2e-18)

    def test_14_finite_pulse_declared_zero_after_has_finite_global_cap(self):
        a=state();e=piecewise_forcing_envelope(a,[.5,1.,.5],np.zeros((3,5)),[[.001,0.],[0.,.002],[-.001,0.]],np.eye(9),'nodes',zero_after=True)
        self.assertTrue(np.all(np.isfinite(e.all_time_absolute_cap)))
        self.assertTrue(np.all(np.diff(e.excess_energy_caps)>=0.))
        self.assertTrue(np.all(np.diff(e.prefix_absolute_caps,axis=0)>=0.))

    def test_15_negative_or_marginal_geometry_does_not_receive_forced_bound(self):
        for g in (geometry(pressure=.15),geometry(pressure=0.)):
            a=state(g)
            with self.assertRaises(ValueError):forced_power_balance(a,np.zeros(5),np.zeros(2))
            with self.assertRaises(ValueError):piecewise_forcing_envelope(a,[1.],np.zeros((1,5)),np.zeros((1,2)),np.eye(9),'nodes')

    def test_16_bad_profiles_or_unstated_readout_are_not_repaired(self):
        a=state()
        for d in ([0.],[-1.],[np.nan]):
            with self.assertRaises(ValueError):piecewise_forcing_envelope(a,d,np.zeros((1,5)),np.zeros((1,2)),np.eye(9),'nodes')
        with self.assertRaises(ValueError):piecewise_forcing_envelope(a,[1.],[[0.]],[[0.,0.]],np.eye(9),'nodes')
        with self.assertRaises(ValueError):piecewise_forcing_envelope(a,[1.],np.zeros((1,5)),np.zeros((1,2)),np.eye(9),'')
        with self.assertRaises(ValueError):piecewise_forcing_envelope(a,[1.],np.zeros((1,5)),np.zeros((1,2)),np.eye(9),'nodes',zero_after='yes')

    def test_17_supplied_resonant_eigenpair_satisfies_full_sealed_equations(self):
        g=sealed_tents();w=1/np.sqrt(24);r=resonant_sealed_control(g,w,[1.,0.],.0001,[0.,1.,5.,10.])
        np.testing.assert_allclose(r.accelerations@g.tangent.M.T+r.coordinates@g.stiffness.T,r.forces,atol=4e-20)
        np.testing.assert_allclose(r.pressures*g.tangent.C[None,:]+r.coordinates@g.tangent.G.T,0.,atol=3e-21)

    def test_18_bounded_periodic_force_gives_quadratic_energy_at_periods(self):
        g=sealed_tents();w=1/np.sqrt(24);A=.0001;t=2*np.pi*np.array([1.,2.,4.])/w
        r=resonant_sealed_control(g,w,[1.,0.],A,t)
        np.testing.assert_allclose(r.excess_energy,A*A*t*t/8,rtol=3e-15)
        self.assertAlmostEqual(r.excess_energy[-1]/r.excess_energy[-2],4.,places=13)
        self.assertTrue(np.all(np.abs(r.forces)<=A))
        self.assertLess(np.max(np.abs(r.pressures)),1e-16)
        quarter=resonant_sealed_control(g,w,[1.,0.],A,t+np.pi/(2*w))
        self.assertGreater(np.max(np.abs(quarter.pressures[-1])),np.max(np.abs(quarter.pressures[0])))

    def test_19_work_integral_matches_exact_resonant_energy(self):
        g=sealed_tents();w=1/np.sqrt(24);A=.0001;T=3.7*2*np.pi/w
        r=resonant_sealed_control(g,w,[1.,0.],A,[T])
        power=lambda t:float(resonant_sealed_control(g,w,[1.,0.],A,[t]).input_power[0])
        work,_=quad(power,0.,T,epsabs=1e-13)
        self.assertAlmostEqual(work,r.excess_energy[0],delta=2e-17)

    def test_20_resonance_respects_forcing_norm_growth_bound(self):
        g=sealed_tents();w=1/np.sqrt(24);A=.0001;t=2*np.pi*np.arange(1.,5.)/w
        r=resonant_sealed_control(g,w,[1.,0.],A,t)
        dose=2*A*t/np.pi
        self.assertTrue(np.all(r.excess_energy<=.5*dose*dose))
        self.assertAlmostEqual(forcing_dual_norm(g,np.zeros(5),[A,0.]),A)

    def test_21_wrong_frequency_mode_or_connected_reference_is_rejected(self):
        g=sealed_tents()
        for w,phi in ((.3,[1.,0.]),(1/np.sqrt(24),[2.,0.]),(-1.,[1.,0.])):
            with self.assertRaises(ValueError):resonant_sealed_control(g,w,phi,.0001,[1.])
        with self.assertRaises(ValueError):resonant_sealed_control(geometry(),1/np.sqrt(24),[1.,0.],.0001,[1.])

    def test_22_zero_energy_starts_with_zero_power_but_nonzero_future_cap(self):
        a=state(zero=True);p=forced_power_balance(a,np.zeros(5),[.001,0.])
        self.assertEqual(p.excess_power,0.);self.assertEqual(p.absolute_excess_power_bound,0.)
        e=piecewise_forcing_envelope(a,[1.],np.zeros((1,5)),[[.001,0.]],np.eye(9),'nodes')
        self.assertGreater(e.excess_energy_caps[-1],0.)

    def test_23_center_parameter_rate_is_not_a_physical_trajectory_velocity(self):
        p=forced_power_balance(state(),[.001,0.,0.,0.,0.],[0.,0.])
        np.testing.assert_array_equal(p.center_parameter_rate[5:7],np.zeros(2))
        self.assertGreater(np.linalg.norm(p.center_parameter_rate[7:]),0.)

    def test_24_results_are_readonly_and_no_history_or_state_is_reset(self):
        a=state();x=a.physical_state.copy();h=a.histories[0].right.copy()
        e=piecewise_forcing_envelope(a,[1.],np.zeros((1,5)),[[.001,0.]],np.eye(9),'nodes')
        np.testing.assert_array_equal(a.physical_state,x);np.testing.assert_array_equal(a.histories[0].right,h)
        for v in (e.contents,e.center_states,e.excess_energy_caps,e.prefix_absolute_caps):
            with self.assertRaises(ValueError):v.flat[0]=9.


if __name__=='__main__':unittest.main(verbosity=2)
