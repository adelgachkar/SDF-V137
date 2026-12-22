"""Checks of reduced wave handoff; no actual valve cycle is prescribed."""
import math
import unittest
import numpy as np
from tetrahedral_pair_geometry import OpenFan
from cavity_wave_handoff import (triangle_monomial_integral,sealed_bubble_geometry,
    line_parameters,boundary_fields,scattering_matrix,inertial_handoff_step,
    zero_input_tail,BidirectionalDelay,midpoint_scatter)


class WaveHandoffTests(unittest.TestCase):
    def test_01_sealed_shape_work_coefficient(self):
        f=OpenFan();k,_=sealed_bubble_geometry(f)
        self.assertAlmostEqual(k,f.area/60)
    def test_02_uniform_sheet_generalized_mass_fraction(self):
        _,fraction=sealed_bubble_geometry(OpenFan())
        self.assertAlmostEqual(fraction,1/2520)
    def test_03_barycentric_integrals_independent_quadrature(self):
        A=OpenFan().area;xs,ws=np.polynomial.legendre.leggauss(8)
        xs=(xs+1)/2;ws=ws/2
        for power in (1,2):
            value=0.
            for u,wu in zip(xs,ws):
                for v,wv in zip(xs,ws):
                    bubble=u*(1-u)*v*(1-u)*(1-v)
                    value+=2*A*(1-u)*wu*wv*bubble**power
            self.assertAlmostEqual(value,triangle_monomial_integral(A,(power,)*3),places=14)
    def test_04_channel_parameters(self):
        v,Z=line_parameters(2.,3.)
        self.assertAlmostEqual(v,1/math.sqrt(6));self.assertAlmostEqual(Z,math.sqrt(1.5))
    def test_05_pressure_flow_wave_power_identity(self):
        for a,Q in ((1.,.2),(-.3,.4),(.1,-.2)):
            Z=2.;p,b=boundary_fields(a,Z,Q)
            self.assertAlmostEqual(p*Q,(a*a-b*b)/Z)
    def test_06_rigid_stationary_end_reflects_compression(self):
        p,b=boundary_fields(1.,2.,0.)
        self.assertEqual(p,2.);self.assertEqual(b,1.)
    def test_07_pressure_release_reflects_opposite_sign(self):
        p,b=boundary_fields(1.,2.,1.)
        self.assertEqual(p,0.);self.assertEqual(b,-1.)
    def test_08_multiport_exact_energy_balance(self):
        r=inertial_handoff_step(.2,[1.,-.3],[2.,3.],[.4,-.4],1.7,.6)
        self.assertAlmostEqual(r.incoming_energy-r.outgoing_energies.sum(),r.mechanical_energy_change)
    def test_09_portwise_outgoing_energies_nonnegative(self):
        for v in (0.,.2,-.7):
            r=inertial_handoff_step(v,[.4,.3],[1.,2.],[.7,-.7],1.,.3)
            self.assertTrue(np.all(r.outgoing_energies>=-1e-14))
    def test_10_finite_pulse_deposits_then_returns_energy(self):
        r=inertial_handoff_step(0.,[1.],[2.],[.5],1.,.4)
        _,tail=zero_input_tail(r.velocity,[2.],[.5],1.)
        self.assertGreater(r.mechanical_energy_change,0)
        self.assertAlmostEqual(r.incoming_energy,r.outgoing_energies.sum()+tail.sum())
    def test_11_zero_input_tail_is_opposite_pressure_for_outward_flow(self):
        r=inertial_handoff_step(0.,[1.],[2.],[.5],1.,.4)
        p,b=boundary_fields(0.,2.,.5*r.velocity)
        self.assertGreater(r.velocity,0);self.assertLess(p,0);self.assertLess(b,0)
    def test_12_opposite_net_impulses_do_not_reset_position(self):
        k=.5;m=1.;Z=2.;duration=.4
        r=inertial_handoff_step(0.,[1.],[Z],[k],m,duration)
        dx,tail=zero_input_tail(r.velocity,[Z],[k],m)
        first_impulse=float(k*r.pressure_impulses[0])
        tail_impulse=-m*r.velocity
        self.assertAlmostEqual(first_impulse+tail_impulse,0)
        self.assertGreater(r.displacement+dx,0)
        self.assertAlmostEqual(r.displacement+dx,2*duration/(Z*k))
    def test_13_two_sides_of_one_boundary_have_opposite_volume_signs(self):
        r=inertial_handoff_step(0.,[1.,0.],[2.,2.],[.5,-.5],1.,.3)
        self.assertGreater(r.velocity,0.)
        Q=np.array([.5,-.5])*r.velocity
        self.assertAlmostEqual(Q.sum(),0.)
    def test_14_simultaneous_equal_pressure_incidents_cancel_force_not_energy(self):
        r=inertial_handoff_step(0.,[1.,1.],[2.,2.],[.5,-.5],1.,.3)
        self.assertEqual(r.velocity,0.)
        self.assertGreater(r.incoming_energy,0.)
        self.assertAlmostEqual(r.incoming_energy,r.outgoing_energies.sum())
    def test_15_tail_energy_is_partitioned_into_retained_wave_ports(self):
        _,e=zero_input_tail(.4,[1.,3.],[.5,-.5],2.)
        self.assertAlmostEqual(e.sum(),.5*2*.4**2)
        self.assertAlmostEqual(e[1]/e[0],3.)
    def test_16_lossless_scattering_is_unitary(self):
        for w in (0.,.1,1.,10.):
            S=scattering_matrix(w,1.3,[1.,2.,3.],[.2,-.3,.4])
            np.testing.assert_allclose(S.conj().T@S,np.eye(3),atol=1e-13)
    def test_17_reduced_scattering_is_reciprocal(self):
        S=scattering_matrix(2.,1.,[1.,3.],[.5,-.5])
        np.testing.assert_allclose(S,S.T,atol=1e-14)
    def test_18_high_frequency_inertial_end_approaches_rigid(self):
        S=scattering_matrix(1e8,1.,[2.],[.5])
        self.assertLess(abs(S[0,0]-1),1e-7)
    def test_19_zero_frequency_single_port_is_pressure_release_limit(self):
        S=scattering_matrix(0.,1.,[2.],[.5])
        self.assertAlmostEqual(S[0,0],-1)
    def test_20_delay_storage_energy_is_accounted(self):
        d=BidirectionalDelay(3,.2)
        for a,b in ((1.,0.),(.2,-.3),(0.,.5),(0.,0.),(0.,0.)):
            before=d.energy;ol,orr=d.step(a,b)
            self.assertAlmostEqual(d.energy-before,.2*(a*a+b*b-ol*ol-orr*orr))
    def test_21_delay_has_no_premature_arrival(self):
        d=BidirectionalDelay(3,.2)
        self.assertEqual(d.step(1.,0.),(0.,0.))
        self.assertEqual(d.step(0.,0.),(0.,0.))
        self.assertEqual(d.step(0.,0.),(0.,0.))
        self.assertEqual(d.step(0.,0.),(0.,1.))
    def test_22_both_directions_remain_distinct(self):
        d=BidirectionalDelay(2,.1)
        d.step(1.,-2.);d.step(0.,0.)
        self.assertEqual(d.step(0.,0.),(-2.,1.))
    def test_23_retained_delay_energy_does_not_disappear_at_boundary_event(self):
        d=BidirectionalDelay(3,.1);d.step(1.,0.)
        # No boundary event is allowed to silently clear the in-flight arrays.
        energy=d.energy;d.step(0.,0.)
        self.assertAlmostEqual(d.energy,energy)
    def test_24_segment_composition_matches_exact_constant_input_solution(self):
        a=[1.,.2];Z=[2.,3.];k=[.5,-.5];m=1.2
        whole=inertial_handoff_step(.1,a,Z,k,m,.6)
        first=inertial_handoff_step(.1,a,Z,k,m,.2)
        second=inertial_handoff_step(first.velocity,a,Z,k,m,.4)
        self.assertAlmostEqual(whole.velocity,second.velocity)
        self.assertAlmostEqual(whole.displacement,first.displacement+second.displacement)
        np.testing.assert_allclose(whole.outgoing_energies,first.outgoing_energies+second.outgoing_energies,atol=1e-14)
    def test_25_generalized_impulse_matches_mass_velocity_change(self):
        k=np.array([.2,-.4]);m=1.7;v=.3
        r=inertial_handoff_step(v,[1.,.3],[2.,1.],k,m,.8)
        self.assertAlmostEqual(float(k@r.pressure_impulses),m*(r.velocity-v))
    def test_27_midpoint_scattering_preserves_discrete_port_energy(self):
        a=np.array([1.,.2]);Z=np.array([2.,3.]);k=np.array([.5,-.5])
        m,dt,v=1.3,.1,.2
        v1,b=midpoint_scatter(v,a,Z,k,m,dt)
        power=float(np.sum((a*a-b*b)/Z))
        self.assertAlmostEqual(.5*m*(v1*v1-v*v),dt*power)
    def test_28_reflecting_delay_and_moving_boundary_conserve_total_energy(self):
        dt=.05;Z=2.;m=1.3;k=.5
        d=BidirectionalDelay(7,dt)
        d.right[-1]=1.  # Prepared wave packet, not an ongoing external source.
        v=0.;initial=d.energy
        for _ in range(500):
            a_mass=d.right[0]*math.sqrt(Z)
            a_rigid=d.left[0]  # Power-normalized rigid reflection coefficient +1.
            v1,b=midpoint_scatter(v,[a_mass],[Z],[k],m,dt)
            d.step(a_rigid,float(b[0])/math.sqrt(Z))
            v=v1
            self.assertAlmostEqual(d.energy+.5*m*v*v,initial,places=12)
    def test_26_validation(self):
        with self.assertRaises(ValueError):BidirectionalDelay(0,.1)
        with self.assertRaises(ValueError):line_parameters(-1,1)
        with self.assertRaises(ValueError):scattering_matrix(1,0,[1],[1])
        with self.assertRaises(ValueError):inertial_handoff_step(0,[1],[0],[1],1,.1)


if __name__=='__main__':unittest.main(verbosity=2)
