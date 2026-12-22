"""Sustained-contact checks; no impact restitution or successful timing is fitted."""
import copy
import unittest
import numpy as np
from five_cavity_wave_network import FiveCavityWaveNetwork,CavityConnection,reference_opening_coupling
from cavity_network_contact import contact_network_step,ContactEventRequired


class ContactNetworkTests(unittest.TestCase):
    def make(self,h=.01,occupied=False):
        edges=[CavityConnection(0,4,1.,2,(-.01,-.01),(-.01,-.01))] if occupied else []
        return FiveCavityWaveNetwork(np.ones(5),np.diag([1.,2.]),reference_opening_coupling(.5),
                                    edges,h,[-.02,-.02,-.02,-.02,-.04],[0.,0.],[0.,.2])
    def test_01_no_constraints_reproduces_the_free_network(self):
        m=self.make(occupied=True);n=copy.deepcopy(m)
        a=m.step();b=contact_network_step(n,[],[]).network_step
        np.testing.assert_allclose(m.p,n.p,atol=1e-14)
        np.testing.assert_allclose(m.v,n.v,atol=1e-14)
        self.assertAlmostEqual(a.energy_after,b.energy_after)
    def test_02_outlet_can_stay_seated_while_inlet_keeps_moving(self):
        m=self.make();r=contact_network_step(m,[[1.,0.]],[0.])
        self.assertAlmostEqual(m.q[0],0.);self.assertAlmostEqual(m.v[0],0.)
        self.assertGreater(m.v[1],0.);self.assertGreater(r.reactions[0],0.)
    def test_03_reaction_comes_from_the_same_midpoint_pressure(self):
        m=self.make();r=contact_network_step(m,[[1.,0.]],[0.])
        self.assertAlmostEqual(r.reactions[0],-r.network_step.pressure_drive[0])
    def test_04_reference_pair_contact_releases_under_cooperative_drive_with_diagonal_inertia(self):
        m=self.make();m.q=np.array([.3,.2])
        r=contact_network_step(m,[[-1.,1.]],[.1])
        self.assertEqual(r.reactions[0],0.);self.assertGreater(r.gaps_after[0],0.)
        self.assertLess(m.v[0],0.);self.assertGreater(m.v[1],0.)
    def test_05_separated_pair_cannot_keep_transmitting_contact_force(self):
        m=self.make();m.q=np.array([.3,.2])
        contact_network_step(m,[[-1.,1.]],[.1])
        r=contact_network_step(m,[[-1.,1.]],[.1])
        self.assertEqual(r.reactions[0],0.);self.assertTrue(np.all(m.q>0.))
    def test_06_occupied_wave_history_and_contact_conserve_energy_together(self):
        m=self.make(occupied=True);r=contact_network_step(m,[[1.,0.]],[0.])
        self.assertAlmostEqual(r.network_step.energy_after,r.network_step.energy_before,places=13)
        self.assertGreater(m.wave_energy,0.)
    def test_07_repeated_sustained_contact_steps_do_not_erase_returns(self):
        m=self.make(occupied=True);e=m.stored_energy
        for _ in range(20):contact_network_step(m,[[1.,0.]],[0.])
        self.assertAlmostEqual(m.stored_energy,e,places=12)
        self.assertAlmostEqual(m.q[0],0.,places=12)
    def test_08_dependent_contact_samples_need_no_invented_load_split(self):
        m=self.make();n=copy.deepcopy(m)
        a=contact_network_step(m,[[1.,0.]],[0.])
        J=np.array([[1.,0.],[2.,0.]])
        b=contact_network_step(n,J,[0.,0.])
        np.testing.assert_allclose(J.T@b.reactions,[a.reactions[0],0.],atol=1e-13)
        np.testing.assert_allclose(m.v,n.v,atol=1e-13)
    def test_09_two_independent_existing_contacts_can_be_solved(self):
        m=self.make();m.q[:]=0.;m.p[4]=.04
        r=contact_network_step(m,np.eye(2),[0.,0.])
        self.assertTrue(np.all(r.reactions>0.));np.testing.assert_allclose(m.v,0.,atol=1e-13)
    def test_10_releasing_force_does_not_get_clipped_into_a_tensile_contact(self):
        m=self.make();m.p[0]=.02
        r=contact_network_step(m,[[1.,0.]],[0.])
        self.assertEqual(r.reactions[0],0.);self.assertGreater(m.q[0],0.)
    def test_11_external_force_work_remains_explicit(self):
        m=self.make();r=contact_network_step(m,[[1.,0.]],[0.],other_forces=[-.1,.2])
        s=r.network_step
        self.assertAlmostEqual(s.energy_after-s.energy_before,s.external_work,places=13)
        self.assertAlmostEqual(r.contact_work,0.,places=14)
    def test_12_volume_source_work_is_not_lost_when_a_flap_is_seated(self):
        m=self.make();r=contact_network_step(m,[[1.,0.]],[0.],volume_sources=[-.01,0.,0.,0.,.01])
        s=r.network_step;self.assertAlmostEqual(s.energy_after-s.energy_before,s.external_work,places=13)
    def test_13_pressure_volume_reciprocity_survives_contact(self):
        m=self.make();old=m.C*m.p+m.G@m.q
        contact_network_step(m,[[1.,0.]],[0.])
        np.testing.assert_allclose(m.C*m.p+m.G@m.q,old,atol=1e-13)
    def test_14_closing_arrival_is_not_projected_to_zero_velocity(self):
        m=self.make();m.v[0]=-.1;before=m.v.copy()
        with self.assertRaises(ContactEventRequired) as ctx:contact_network_step(m,[[1.,0.]],[0.])
        self.assertEqual(ctx.exception.fraction,0.);self.assertEqual(ctx.exception.kind,'impact')
        np.testing.assert_array_equal(m.v,before)
    def test_15_finite_gap_first_hit_is_reported_without_committing(self):
        m=self.make(h=.1);m.G[:]=0.;m.A[:5,5:]=0.;m.A[5:,:5]=0.
        m.q[0]=.001;m.v[0]=-.2
        with self.assertRaises(ContactEventRequired) as ctx:contact_network_step(m,[[1.,0.]],[0.])
        self.assertAlmostEqual(ctx.exception.fraction,.05)
        self.assertAlmostEqual(ctx.exception.velocity[0],-.2)
        self.assertAlmostEqual(m.q[0],.001)
    def test_16_positive_endpoint_gaps_do_not_hide_an_intermediate_crossing(self):
        m=self.make(h=1.);m.G[:]=0.;m.A[:5,5:]=0.;m.A[5:,:5]=0.
        m.q[0]=.1;m.v[0]=-1.
        with self.assertRaises(ContactEventRequired) as ctx:
            contact_network_step(m,[[1.,0.]],[0.],other_forces=[2.,0.])
        self.assertAlmostEqual(ctx.exception.fraction,(1-np.sqrt(.6))/2)
    def test_17_grazing_is_distinguished_from_a_closing_impact(self):
        m=self.make(h=1.);m.G[:]=0.;m.A[:5,5:]=0.;m.A[5:,:5]=0.
        m.q[0]=.25;m.v[0]=-1.
        with self.assertRaises(ContactEventRequired) as ctx:
            contact_network_step(m,[[1.,0.]],[0.],other_forces=[2.,0.])
        self.assertAlmostEqual(ctx.exception.fraction,.5);self.assertEqual(ctx.exception.kind,'grazing')
    def test_18_rejected_trial_preserves_every_wave_packet(self):
        m=self.make(h=.1,occupied=True);m.q[0]=.001;m.v[0]=-.2
        before=copy.deepcopy(m)
        with self.assertRaises(ContactEventRequired):contact_network_step(m,[[1.,0.]],[0.])
        np.testing.assert_array_equal(m.p,before.p);np.testing.assert_array_equal(m.v,before.v)
        np.testing.assert_array_equal(m.q,before.q)
        for a,b in zip(m.lines,before.lines):
            self.assertEqual(list(a.left),list(b.left));self.assertEqual(list(a.right),list(b.right))
        self.assertEqual(m.stored_energy,before.stored_energy)
    def test_19_initial_separation_can_be_followed_by_a_new_collision(self):
        m=self.make(h=1.);m.G[:]=0.;m.A[:5,5:]=0.;m.A[5:,:5]=0.;m.v[0]=1.
        with self.assertRaises(ContactEventRequired) as ctx:
            contact_network_step(m,[[1.,0.]],[0.],other_forces=[-4.,0.])
        self.assertAlmostEqual(ctx.exception.fraction,.5)
    def test_20_finite_positive_clearance_gets_no_anticipatory_reaction(self):
        m=self.make();m.q[0]=.1
        r=contact_network_step(m,[[1.,0.]],[0.])
        self.assertEqual(r.reactions[0],0.);self.assertGreater(m.q[0],0.)
    def test_21_coordinate_rescaling_cannot_change_contact_physics(self):
        m=self.make(occupied=True);S=np.diag([2.,.3]);inv=np.linalg.inv(S)
        n=FiveCavityWaveNetwork(m.C,inv.T@m.M@inv,m.G@inv,m.connections,m.dt,m.p,S@m.v,S@m.q)
        a=contact_network_step(m,[[1.,0.]],[0.]);b=contact_network_step(n,np.array([[1.,0.]])@inv,[0.])
        np.testing.assert_allclose(n.p,m.p,atol=1e-13);np.testing.assert_allclose(n.v,S@m.v,atol=1e-13)
        np.testing.assert_allclose(a.reactions,b.reactions,atol=1e-13)
    def test_22_rescaling_clearance_rescales_reaction_not_generalized_force(self):
        m=self.make();n=copy.deepcopy(m)
        a=contact_network_step(m,[[1.,0.]],[0.]);b=contact_network_step(n,[[3.,0.]],[0.])
        self.assertAlmostEqual(a.reactions[0],3*b.reactions[0])
        np.testing.assert_allclose(m.v,n.v,atol=1e-13)
    def test_23_invalid_geometric_normals_are_not_replaced_with_a_chosen_hinge(self):
        with self.assertRaises(ValueError):contact_network_step(self.make(),[[0.,0.]],[0.])
        with self.assertRaises(ValueError):contact_network_step(self.make(),[[1.,0.]],[0.,1.])
    def test_24_initial_penetration_is_rejected_not_repaired(self):
        m=self.make();m.q[0]=-.1
        with self.assertRaises(ValueError):contact_network_step(m,[[1.,0.]],[0.])
        self.assertAlmostEqual(m.q[0],-.1)
    def test_25_effective_contact_mass_includes_pressure_feedback(self):
        m=self.make(h=.2);free=copy.deepcopy(m);free.step()
        W=(m.P/m.Z[None,:])@m.P.T;Kp=np.diag(m.C)+m.dt*W/2
        Meff=m.M+m.dt**2/4*m.G.T@np.linalg.solve(Kp,m.G)
        J=np.array([[1.,0.]])
        expected=-float((J@(m.v+free.v))[0])/(m.dt*float((J@np.linalg.solve(Meff,J.T))[0,0]))
        r=contact_network_step(m,J,[0.])
        self.assertAlmostEqual(r.reactions[0],expected)
    def test_26_coupled_inertia_and_pair_contact_do_no_spurious_work(self):
        m=self.make();m.q=np.array([.3,.2]);m.p[0]=.04;m.p[4]=.04
        # A separate supplied-inertia benchmark, not a fit to the physical pair.
        m.M=np.array([[1.,.1],[.1,2.]]);m.H[5:,5:]=m.M
        r=contact_network_step(m,[[-1.,1.]],[.1])
        self.assertGreater(r.reactions[0],0.);self.assertAlmostEqual(r.contact_work,0.,places=14)
        self.assertAlmostEqual(r.network_step.energy_after,r.network_step.energy_before,places=13)


if __name__=='__main__':unittest.main(verbosity=2)
