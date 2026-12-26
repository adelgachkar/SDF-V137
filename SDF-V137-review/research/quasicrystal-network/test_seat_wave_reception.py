"""Explicit wave-receiving limits, force-sign events, and energy bridges."""
import math
import unittest
import numpy as np
from cavity_wave_handoff import boundary_fields,zero_input_tail
from valve_seating_conditions import first_seat_arrival
from seat_wave_reception import (seat_boundary,radiative_seat_step,
 ContactReleaseRequired,pre_return_transfer_fraction,incoming_impulse_bound)


class SeatReceptionTests(unittest.TestCase):
    def test_01_pressure_scattering_matches_existing_port_convention(self):
        a=np.array([.1,-.2]);Z=np.array([2.,3.]);k=np.array([.3,-.2]);v=.4
        b=seat_boundary(v,a,Z,k)
        for j in range(2):self.assertAlmostEqual(b.reflected[j],boundary_fields(a[j],Z[j],k[j]*v)[1])
    def test_02_instantaneous_wave_power_equals_reaction_work(self):
        v=.4;b=seat_boundary(v,[.1,-.2],[2.,3.],[.3,-.2])
        self.assertAlmostEqual(b.compression*v,b.outgoing_power-b.incoming_power)
    def test_03_elastic_work_is_accounted_separately(self):
        v=.4;b=seat_boundary(v,[.1,-.2],[2.,3.],[.3,-.2],elastic_force=.7)
        self.assertAlmostEqual(b.compression*v,b.elastic_power+b.outgoing_power-b.incoming_power)
    def test_04_no_input_velocity_decays_without_reset(self):
        r=radiative_seat_step(.2,[0.],[2.],[.5],1.,.3)
        self.assertAlmostEqual(r.velocity,.2*math.exp(-.5*.3))
    def test_05_kinetic_energy_is_carried_by_explicit_outgoing_waves(self):
        r=radiative_seat_step(.2,[0.,0.],[2.,3.],[.5,.3],1.,.3)
        self.assertAlmostEqual(r.mechanical_energy_change+sum(r.outgoing_energies),0.)
        self.assertGreater(sum(r.outgoing_energies),0.)
    def test_06_waveform_retains_time_and_sign_not_only_energy(self):
        a=np.array([-.1,-.2]);Z=np.array([2.,3.]);k=np.array([.5,.3])
        r=radiative_seat_step(.2,a,Z,k,1.,.3)
        for t in (0.,.1,.3):
            np.testing.assert_allclose(r.outgoing_wave(t),a-Z*k*r.velocity_at(t),atol=1e-14)
    def test_07_wave_energy_matches_independent_quadrature_of_waveform(self):
        Z=np.array([2.,3.]);r=radiative_seat_step(.2,[-.1,-.2],Z,[.5,.3],1.,.3)
        nodes,weights=np.polynomial.legendre.leggauss(32)
        integral=sum(w*r.outgoing_wave(.15*(x+1))**2/Z*.15 for x,w in zip(nodes,weights))
        np.testing.assert_allclose(integral,r.outgoing_energies,atol=1e-14)
    def test_08_zero_input_energy_partition_is_by_actual_port_loading(self):
        Z=np.array([2.,3.]);k=np.array([.5,.3]);D=float(Z@(k*k))
        r=radiative_seat_step(.2,[0.,0.],Z,k,1.,.3)
        np.testing.assert_allclose(r.outgoing_energies/sum(r.outgoing_energies),Z*k*k/D)
    def test_09_zero_input_motion_stays_compressive(self):
        r=radiative_seat_step(.2,[0.],[2.],[.5],1.,.3)
        self.assertGreater(r.compression_initial,0.);self.assertGreater(r.compression_final,0.)
    def test_10_no_artificial_finite_time_stop(self):
        for duration in (.1,1.,10.):
            self.assertGreater(radiative_seat_step(.2,[0.],[1.],[1.],1.,duration).velocity,0.)
    def test_11_displacement_limit_matches_existing_lossless_tail(self):
        displacement,energies=zero_input_tail(.2,[2.,3.],[.5,.3],1.)
        r=radiative_seat_step(.2,[0.,0.],[2.,3.],[.5,.3],1.,40.)
        self.assertAlmostEqual(r.displacement,displacement,places=11)
        self.assertAlmostEqual(sum(r.outgoing_energies),sum(energies),places=11)
    def test_12_finite_clearance_leaves_a_calculable_residual_energy(self):
        m,v,D=1.,.2,.5;allowed=.6*m*v/D
        time=-m/D*math.log(1-allowed*D/(m*v))
        r=radiative_seat_step(v,[0.],[D],[1.],m,time)
        self.assertAlmostEqual(r.displacement,allowed)
        self.assertAlmostEqual(r.velocity,v-D*allowed/m)
        self.assertGreater(.5*m*r.velocity**2,0.)
    def test_13_radiation_alone_with_persistent_drive_has_creep_not_static_capture(self):
        r=radiative_seat_step(.2,[0.],[1.],[1.],1.,30.,closing_drive=.1)
        self.assertAlmostEqual(r.velocity,.1,places=12)
        self.assertGreater(r.displacement,2.)
    def test_14_elastic_force_can_supply_a_local_static_balance_if_actually_present(self):
        b=seat_boundary(0.,[0.],[1.],[1.],elastic_force=.1)
        self.assertAlmostEqual(b.compression,.1)
        self.assertEqual(b.incoming_power,0.);self.assertEqual(b.outgoing_power,0.)
    def test_15_return_wave_can_require_immediate_release(self):
        with self.assertRaises(ContactReleaseRequired) as ctx:
            radiative_seat_step(.01,[.1],[1.],[1.],1.,.1)
        self.assertEqual(ctx.exception.time,0.)
    def test_16_later_release_event_is_solved_not_scheduled(self):
        with self.assertRaises(ContactReleaseRequired) as ctx:
            radiative_seat_step(1.,[0.],[1.],[1.],1.,1.5,closing_drive=-.5)
        self.assertAlmostEqual(ctx.exception.time,math.log(3))
        self.assertGreater(radiative_seat_step(1.,[0.],[1.],[1.],1.,.5,closing_drive=-.5).compression_final,0.)
    def test_17_tensile_candidate_is_detected_not_clipped_into_compression(self):
        b=seat_boundary(.01,[.1],[1.],[1.])
        self.assertLess(b.compression,0.)
        with self.assertRaises(ContactReleaseRequired):radiative_seat_step(.01,[.1],[1.],[1.],1.,.1)
    def test_18_pre_return_transfer_fraction_is_exact(self):
        r=radiative_seat_step(.2,[0.],[.5],[1.],1.,.3)
        self.assertAlmostEqual(sum(r.outgoing_energies)/(.5*.2**2),pre_return_transfer_fraction(1.,.5,.3))
    def test_19_return_fraction_depends_on_physical_time_loading_ratio(self):
        self.assertGreater(pre_return_transfer_fraction(1.,.5,1.),pre_return_transfer_fraction(1.,.5,.1))
        self.assertAlmostEqual(pre_return_transfer_fraction(1.,.5,.3),pre_return_transfer_fraction(2.,1.,.3))
        # Coordinate change s=r*q cannot tune the receiving timescale or energy.
        r=.4
        angular=radiative_seat_step(.1,[0.],[1.],[.3],2.,.2)
        linear=radiative_seat_step(r*.1,[0.],[1.],[.3/r],2./r**2,.2)
        np.testing.assert_allclose(angular.outgoing_energies,linear.outgoing_energies,atol=1e-14)
        self.assertAlmostEqual(linear.velocity,r*angular.velocity)
        np.testing.assert_allclose(angular.outgoing_wave(.1),linear.outgoing_wave(.1),atol=1e-14)
    def test_20_constant_incoming_wave_saturates_integrated_impulse_bound(self):
        a,Z,k,T=.2,3.,.5,.4;Ein=a*a/Z*T;D=Z*k*k
        self.assertAlmostEqual(2*k*a*T,incoming_impulse_bound(Ein,D,T))
    def test_21_fixed_energy_does_not_bound_peak_force(self):
        E,Z=1.,1.
        amplitude_long=math.sqrt(E*Z/.1);amplitude_short=math.sqrt(E*Z/.001)
        self.assertGreater(amplitude_short,amplitude_long)
        self.assertLess(2*amplitude_short*.001,2*amplitude_long*.1)
    def test_22_port_orientation_changes_wave_sign_without_losing_energy_identity(self):
        r=radiative_seat_step(.2,[0.,0.],[2.,3.],[.5,-.3],1.,.3)
        self.assertLess(r.outgoing_wave(0.)[0],0.);self.assertGreater(r.outgoing_wave(0.)[1],0.)
        self.assertAlmostEqual(r.mechanical_energy_change+sum(r.outgoing_energies),0.)
    def test_23_driven_energy_includes_external_work(self):
        r=radiative_seat_step(.2,[-.1],[2.],[.5],1.,.3,closing_drive=.1)
        self.assertAlmostEqual(r.mechanical_energy_change+sum(r.outgoing_energies)-r.incoming_energy,r.drive_work)
    def test_24_five_distinct_wave_ports_are_not_forced_empty_or_equal(self):
        a=-np.arange(1.,6.)*.01;Z=np.arange(1.,6.);k=np.arange(1.,6.)*.1
        r=radiative_seat_step(1.,a,Z,k,1.,.1)
        self.assertEqual(len(r.outgoing_energies),5)
        self.assertGreater(r.incoming_energy,0.)
        self.assertAlmostEqual(r.mechanical_energy_change+sum(r.outgoing_energies)-r.incoming_energy,0.)
    def test_25_validation(self):
        with self.assertRaises(ValueError):radiative_seat_step(.2,[0.],[1.],[1.],0.,.1)
        with self.assertRaises(ValueError):pre_return_transfer_fraction(1.,0.,.1)
        with self.assertRaises(ValueError):incoming_impulse_bound(-1.,1.,.1)
        r=radiative_seat_step(.2,[0.],[1.],[1.],1.,.1)
        with self.assertRaises(ValueError):r.outgoing_wave(.2)
    def test_26_arrival_energy_is_connected_to_receiving_waves_without_a_reset(self):
        arrival=first_seat_arrival(.1,0.,-.4,1.)
        v=-arrival.incoming_speed
        r=radiative_seat_step(v,[0.],[1.],[1.],1.,.3)
        self.assertAlmostEqual(arrival.incoming_kinetic_energy,.5*r.velocity**2+sum(r.outgoing_energies))
        self.assertAlmostEqual(r.velocity_at(0.),v)


if __name__=='__main__':unittest.main(verbosity=2)
