"""Conditional network tests; test graphs/coefficients are not substrate choices."""
import unittest
from types import SimpleNamespace
import numpy as np
from five_cavity_wave_network import (FiveCavityWaveNetwork,CavityConnection,
 reference_opening_coupling)
from valve_seating_conditions import FiveCavityPressureTraces,opening_drives


class FiveNetworkTests(unittest.TestCase):
    def make(self,connections=(),dt=.01,pressures=None,G=None,M=None):
        return FiveCavityWaveNetwork([1.,2.,3.,4.,5.],
            np.diag([1.,2.]) if M is None else M,
            reference_opening_coupling(.5) if G is None else G,
            connections,dt,[-.02,.01,-.01,.03,-.04] if pressures is None else pressures,
            [0.,0.],[1.,1.])
    def occupied(self):
        return (CavityConnection(0,1,2.,2,(.02,-.01),(-.03,.02)),
                CavityConnection(1,4,3.,3,(.01,.02,-.01),(.03,-.02,.01)),
                CavityConnection(2,3,1.,1,(.03,),(-.01,)))
    def test_01_reference_pressure_force_matches_previous_five_cavity_convention(self):
        m=self.make();r=m.step();p=r.midpoint_pressures
        old=opening_drives(SimpleNamespace(pressure_moment=.5),FiveCavityPressureTraces(tuple(p),0.,0.))
        np.testing.assert_allclose(r.pressure_drive,old,atol=1e-14)
    def test_02_five_pressure_states_are_not_collapsed(self):
        p=np.arange(1.,6.)*.01;m=self.make(pressures=p,G=np.zeros((5,2)))
        m.step();np.testing.assert_array_equal(m.p,p)
        self.assertEqual(len(set(m.p)),5)
    def test_03_initial_deficits_drive_outlet_closure_and_inlet_opening(self):
        m=self.make();m.step()
        self.assertLess(m.v[0],0.);self.assertGreater(m.v[1],0.)
    def test_04_cooperative_work_is_drawn_from_pressure_storage(self):
        m=self.make();initial=m.cavity_energy;r=m.step()
        self.assertGreater(float(r.pressure_drive@r.midpoint_velocities),0.)
        self.assertLess(m.cavity_energy,initial);self.assertGreater(m.mechanical_energy,0.)
    def test_05_closed_cavity_volume_pressure_invariant(self):
        m=self.make();initial=m.C*m.p+m.G@m.q
        for _ in range(20):m.step()
        np.testing.assert_allclose(m.C*m.p+m.G@m.q,initial,atol=2e-14)
    def test_06_elastic_matrix_comes_from_same_cavity_storage(self):
        m=self.make();K=m.isolated_cavity_stiffness
        np.testing.assert_allclose(K,np.diag([.25,.25/5]))
        self.assertTrue(np.all(np.linalg.eigvalsh(K)>0))
    def test_07_static_stiffness_is_not_added_twice(self):
        m=self.make();p0=m.p.copy();q0=m.q.copy();m.step()
        expected=m.G.T@p0-m.isolated_cavity_stiffness@(m.q-q0)
        np.testing.assert_allclose(m.G.T@m.p,expected,atol=1e-14)
    def test_08_cross_inertia_keeps_reciprocal_energy_balance(self):
        m=self.make(M=np.array([[2.,.2],[.2,1.]]));r=m.step()
        self.assertAlmostEqual(r.energy_after,r.energy_before,places=13)
    def test_09_isolated_free_branch_conserves_energy(self):
        m=self.make();e=m.stored_energy
        for _ in range(100):m.step()
        self.assertAlmostEqual(m.stored_energy,e,places=12)
    def test_10_occupied_paths_are_part_of_initial_energy(self):
        m=self.make(connections=self.occupied())
        expected=.01*(.02**2+.01**2+.03**2+.02**2+
                       .01**2+.02**2+.01**2+.03**2+.02**2+.01**2+.03**2+.01**2)
        self.assertAlmostEqual(m.wave_energy,expected)
        self.assertGreater(m.wave_energy,0.)
    def test_11_many_returns_with_occupied_paths_conserve_total_energy(self):
        m=self.make(connections=self.occupied());e=m.stored_energy
        for _ in range(200):m.step()
        self.assertAlmostEqual(m.stored_energy,e,places=11)
    def test_12_boundary_wave_energy_matches_lumped_energy_change(self):
        m=self.make(connections=self.occupied());e=m.cavity_energy+m.mechanical_energy
        r=m.step()
        self.assertAlmostEqual(m.cavity_energy+m.mechanical_energy-e,
                               r.incoming_wave_energy-r.outgoing_wave_energy,places=13)
    def test_13_external_force_work_is_not_hidden(self):
        m=self.make();r=m.step(other_forces=[.1,-.2])
        self.assertAlmostEqual(r.energy_after-r.energy_before,r.external_work,places=13)
        self.assertNotEqual(r.external_work,0.)
    def test_14_external_volume_source_has_pressure_work(self):
        m=self.make();u=np.array([.01,0.,-.02,0.,0.]);r=m.step(volume_sources=u)
        self.assertAlmostEqual(r.external_work,m.dt*float(r.midpoint_pressures@u))
        self.assertAlmostEqual(r.energy_after-r.energy_before,r.external_work,places=13)
    def test_15_occupied_network_with_both_external_inputs_keeps_work_balance(self):
        m=self.make(connections=self.occupied());total=0.;e=m.stored_energy
        for _ in range(20):total+=m.step([.01,0.,0.,0.,0.],[.02,-.01]).external_work
        self.assertAlmostEqual(m.stored_energy-e,total,places=12)
    def test_16_positive_compliance_required(self):
        with self.assertRaises(ValueError):
            FiveCavityWaveNetwork([0.,1.,1.,1.,1.],np.eye(2),np.zeros((5,2)),[],.1,np.zeros(5),np.zeros(2),np.zeros(2))
    def test_17_positive_definite_inertia_required(self):
        with self.assertRaises(ValueError):self.make(M=np.diag([1.,-1.]))
    def test_18_all_five_cavities_must_be_supplied(self):
        with self.assertRaises(ValueError):self.make(pressures=[1.,2.,3.,4.])
    def test_19_connections_must_be_explicit_and_valid(self):
        with self.assertRaises(ValueError):self.make(connections=[CavityConnection(0,5,1.,2)])
        with self.assertRaises(ValueError):self.make(connections=[CavityConnection(0,4,-1.,2)])
        with self.assertRaises(ValueError):self.make(connections=[CavityConnection(0,4,1.,2,(.1,),())])
    def test_20_no_signal_before_supplied_one_way_delay(self):
        m=self.make(connections=[CavityConnection(0,4,1.,3)],
                    pressures=[.1,0.,0.,0.,0.],G=np.zeros((5,2)))
        for _ in range(3):m.step();self.assertEqual(m.p[4],0.)
        m.step();self.assertGreater(m.p[4],0.)
    def test_21_relabeling_line_direction_cannot_change_physics(self):
        a=CavityConnection(0,4,2.,2,(.01,.02),(-.03,.01))
        b=CavityConnection(4,0,2.,2,(-.03,.01),(.01,.02))
        m=self.make(connections=[a]);n=self.make(connections=[b])
        for _ in range(20):m.step();n.step()
        np.testing.assert_allclose(m.p,n.p,atol=1e-13)
        np.testing.assert_allclose(m.v,n.v,atol=1e-13)
    def test_22_distinct_impedances_and_pressures_preserve_energy(self):
        m=self.make(connections=self.occupied());r=m.step()
        self.assertGreater(len(set(m.Z)),1);self.assertGreater(len(set(m.p)),1)
        self.assertAlmostEqual(r.energy_after,r.energy_before,places=13)
    def test_23_both_open_coordinates_are_not_prohibited(self):
        m=self.make();m.step()
        self.assertTrue(np.all(m.q>0.))
    def test_24_coordinate_changes_cannot_tune_energy_transfer(self):
        m=self.make(connections=self.occupied());S=np.diag([2.,.3]);inv=np.linalg.inv(S)
        n=FiveCavityWaveNetwork(m.C,inv.T@m.M@inv,m.G@inv,self.occupied(),m.dt,m.p,S@m.v,S@m.q)
        for _ in range(20):m.step();n.step()
        np.testing.assert_allclose(n.p,m.p,atol=1e-13)
        np.testing.assert_allclose(n.v,S@m.v,atol=1e-13)
        self.assertAlmostEqual(n.stored_energy,m.stored_energy,places=12)
    def test_25_energy_preservation_is_not_confused_with_exact_phase(self):
        errors=[]
        for h in (.2,.1):
            G=np.zeros((5,2));G[0,0]=1.
            n=FiveCavityWaveNetwork(np.ones(5),np.eye(2),G,[],h,[-.1,0.,0.,0.,0.],[0.,0.],[1.,1.])
            for _ in range(round(1/h)):n.step()
            errors.append(abs(n.v[0]+.1*np.sin(1.)))
        self.assertGreater(errors[0]/errors[1],3.9)
        self.assertLess(errors[0]/errors[1],4.1)
    def test_26_pressure_power_normalization_and_history_are_retained(self):
        m=self.make(connections=self.occupied());a=m.arrivals()
        self.assertAlmostEqual(a[0],-.03*np.sqrt(2.))
        self.assertAlmostEqual(a[1],.02*np.sqrt(2.))
        m.step()
        self.assertTrue(any(abs(x)>0 for line in m.lines for x in (*line.left,*line.right)))
        # Complex phasors must never be silently cast to real and lose phase.
        with self.assertRaises(ValueError):m.step(volume_sources=np.ones(5,dtype=complex)*(1+1j))
        with self.assertRaises(ValueError):self.make(connections=[CavityConnection(0.,4,1.,2)])
        # Two different ports may lie on the same cavity: no graph rule is fitted.
        loop=self.make(connections=[CavityConnection(0,0,1.,2)])
        r=loop.step();self.assertAlmostEqual(r.energy_after,r.energy_before,places=13)


if __name__=='__main__':unittest.main(verbosity=2)
