"""Returned analytic fields, continuous admissibility and unmodified ledgers."""
from dataclasses import replace
from fractions import Fraction
import math
import unittest
import numpy as np
from scipy.optimize import brentq
from quadratic_wave_transport import QuadraticGaussNetwork,QuadraticCavityConnection
from continuous_wave_handoff import StateSpacePacket,StateSpaceDelay,handoff_certified_release
from analytic_wave_continuation import lift_quadratic_snapshot,advance_analytic_branch,RepresentationLimitRequired
from certified_contact_arrival import ArrivalResolutionRequired
from returned_wave_convergence import AntisymmetricReturnReference


def source(G=None,edges=(),p=None,v=(0.,0.),q=(0.,.5),h=.1):
    if G is None:
        G=np.zeros((5,2));G[0,0]=1.
    return QuadraticGaussNetwork(np.ones(5),np.eye(2),G,edges,h,np.zeros(5) if p is None else p,v,q)


def seed(occupied=False,h=.1):
    if occupied:
        d=.3;A=.1;B=.2;D=-.1
        packet=(d,A+B*d/2+D*d*d/3,B*d/2+D*d*d/2,D*d*d/6)
        m=source(edges=[QuadraticCavityConnection(0,4,1.,d,(),(packet,))])
        return handoff_certified_release(m,.05,[[1.,0.]],[0.],[0],0).state
    m=source(h=h)
    return handoff_certified_release(m,h,[[1.,0.]],[0.],[0],0,volume_sources=[1.,0.,0.,0.,0.]).state


def unit_step(s,h,**kwargs):
    return advance_analytic_branch(s,h,[[1.,0.]],[0.],volume_sources=[1.,0.,0.,0.,0.],**kwargs)


def queue_value(queue,time):
    for packet in queue:
        if time<=packet.duration:return packet.value(time)
        time-=packet.duration
    raise AssertionError('sample outside occupied delay')


def return_probe(cells=1):
    ref=AntisymmetricReturnReference();tau=ref.delay
    m=source(G=np.zeros((5,2)),edges=[QuadraticCavityConnection(0,4,1.,float(tau))],
             p=[.2,0.,0.,0.,-.2],q=(.1,.2),h=float(tau))
    s=lift_quadratic_snapshot(m);energy=s.stored_energy;pe=ae=ee=0.;dimensions=[];paths=[]
    for _ in range(3*cells):
        old=s;r=advance_analytic_branch(s,tau/cells,np.eye(2),[0.,0.]);s=r.state;paths.append(r)
        for theta in (0.,.17,.51,.91,1.):
            t=r.certificate.horizon*Fraction(theta);p,*_=r.path.evaluate(t)
            pe=max(pe,abs(p[0]-ref.values(old.time+t)[0]))
        p,a,*_=ref.values(s.time)
        ae=max(ae,abs(s.arrivals_at(0.)[0]-a),abs(s.arrivals_at(0.)[1]+a))
        ee=max(ee,abs(s.stored_energy-energy));dimensions.append(r.generator_dimension)
    return pe,ae,ee,dimensions,paths,ref


class AnalyticContinuationTests(unittest.TestCase):
    def test_01_lift_changes_neither_time_states_nor_energy(self):
        m=source(p=[.1,.2,0.,0.,0.],q=(.2,.5));s=lift_quadratic_snapshot(m)
        np.testing.assert_array_equal(s.p,m.p);np.testing.assert_array_equal(s.q,m.q)
        self.assertEqual(s.time,m.time);self.assertEqual(s.stored_energy,m.stored_energy)
        with self.assertRaises(ValueError):s.p[0]=0.
    def test_02_explicit_representation_and_branch_are_required(self):
        with self.assertRaises(ValueError):advance_analytic_branch(source(),.1,[[1.,0.]],[0.])
        s=seed()
        with self.assertRaises(NotImplementedError):s.step(.1)
        with self.assertRaises(ValueError):lift_quadratic_snapshot(s)
    def test_03_unit_continuation_matches_sine_and_integrated_work(self):
        s=seed();r=unit_step(s,.2);h=.3
        self.assertAlmostEqual(r.state.p[0],math.sin(h),places=14)
        self.assertAlmostEqual(r.state.v[0],1-math.cos(h),places=14)
        self.assertAlmostEqual(r.state.q[0],h-math.sin(h),places=14)
        self.assertAlmostEqual(r.external_work,math.cos(.1)-math.cos(.3),places=14)
        self.assertGreater(r.certificate.gap_lower[0],0.)
        forced=unit_step(s,.2,other_forces=[0.,.3])
        self.assertAlmostEqual(forced.state.v[1],.06,places=14)
        self.assertAlmostEqual(forced.state.q[1],.506,places=14)
        self.assertAlmostEqual(forced.external_work-r.external_work,.0018,places=14)
    def test_04_continuous_node_solution_has_the_partition_property(self):
        s=seed();once=unit_step(s,Fraction(1,5)).state
        twice=unit_step(unit_step(s,Fraction(1,10)).state,Fraction(1,10)).state
        np.testing.assert_allclose(once.p,twice.p,atol=1e-14)
        np.testing.assert_allclose(once.q,twice.q,atol=1e-14)
        self.assertEqual(once.time,twice.time)
    def test_05_returned_nonpolynomial_inputs_obey_ports_between_nodes(self):
        s=seed(True);s=advance_analytic_branch(s,1.,[[1.,0.]],[0.]).state
        r=advance_analytic_branch(s,1.,[[1.,0.]],[0.])
        self.assertGreater(r.generator_dimension,11)
        for theta in (0.,.13,.49,.88,1.):
            t=r.certificate.horizon*Fraction(theta);p,*_=r.path.evaluate(t)
            expected=np.array([p[0],p[4]])-s.arrivals_at(t)
            actual=[r.state.lines[0].right[-1].value(t),r.state.lines[0].left[-1].value(t)]
            np.testing.assert_allclose(actual,expected,atol=2e-14)
    def test_06_postrelease_returns_keep_one_closed_energy_ledger(self):
        s=seed(True);energy=s.stored_energy
        for _ in range(6):
            r=advance_analytic_branch(s,Fraction(1,4),np.eye(2),[0.,0.]);s=r.state
            self.assertGreater(np.min(r.certificate.gap_lower),0.)
            self.assertEqual(r.external_work,0.);self.assertGreater(s.q[0],0.)
            for value in (r.node_energy_residual,r.field_energy_residual,r.total_energy_residual):self.assertLess(abs(value),2e-14)
            self.assertLess(abs(s.stored_energy-energy),2e-14)
        self.assertLess(s.p[4],0.)
    def test_07_front_capping_keeps_original_queues_and_coverage(self):
        s=seed(True);oldp=s.p.copy();oldfront=s.lines[0].right[0]
        r=advance_analytic_branch(s,1.,[[1.,0.]],[0.])
        self.assertEqual(r.certificate.horizon,s.front_limit)
        self.assertEqual(r.state.lines[0].coverage_residuals,s.lines[0].coverage_residuals)
        self.assertIs(s.lines[0].right[0],oldfront);np.testing.assert_array_equal(s.p,oldp)
        self.assertEqual(s.time,Fraction(.05))
    def test_08_no_receiver_changes_before_the_one_way_delay(self):
        s=seed(True);emitted=s.lines[0].right[-1]
        first=advance_analytic_branch(s,1.,[[1.,0.]],[0.]).state
        self.assertEqual(first.time,Fraction(.3));self.assertEqual(first.p[4],0.)
        self.assertIs(first.lines[0].right[0],emitted)
        later=advance_analytic_branch(first,1.,[[1.,0.]],[0.]).state
        self.assertLess(later.p[4],0.)
    def test_09_field_partition_does_not_mean_averaging_the_history(self):
        s=seed(True);span=Fraction(.3)-s.time
        whole=advance_analytic_branch(s,span,[[1.,0.]],[0.]).state;split=s
        for _ in range(5):split=advance_analytic_branch(split,span/5,[[1.,0.]],[0.]).state
        self.assertEqual(whole.time,split.time);np.testing.assert_allclose(whole.p,split.p,atol=2e-14)
        np.testing.assert_allclose(whole.q,split.q,atol=2e-14)
        for direction in ('right','left'):
            for theta in (0.,.07,.23,.58,.87,1.):
                t=Fraction(.3)*Fraction(theta)
                self.assertAlmostEqual(queue_value(getattr(whole.lines[0],direction),t),queue_value(getattr(split.lines[0],direction),t),places=13)
    def test_10_three_returns_match_an_independent_recurrence(self):
        pe,ae,ee,dims,_,_=return_probe()
        self.assertLess(pe,2e-13);self.assertLess(ae,2e-13);self.assertLess(ee,2e-14)
        self.assertEqual(dims,[11,19,27])
    def test_11_subdividing_windows_stays_at_roundoff_not_an_order_fit(self):
        for cells in (2,4):
            pe,ae,ee,_,_,_=return_probe(cells)
            self.assertLess(pe,2e-13);self.assertLess(ae,2e-13);self.assertLess(ee,2e-14)
    def test_12_pressure_marker_is_recovered_but_not_installed_as_an_event(self):
        _,_,_,_,paths,ref=return_probe();second=paths[1]
        local=brentq(lambda t:second.path.evaluate(t)[0][0],0.,float(second.certificate.horizon),xtol=1e-14)
        self.assertAlmostEqual(float(ref.delay)+local,ref.first_pressure_zero(),places=13)
        self.assertLess(second.state.p[0],0.)
    def test_13_full_five_pressure_coupling_two_delays_and_nondiagonal_mass(self):
        G=np.array([[1.,.2],[.1,.3],[.2,-.1],[-.2,.1],[-.5,.7]])
        edges=[QuadraticCavityConnection(0,4,1.,.037,(),((.037,.1,.01,-.01),)),
               QuadraticCavityConnection(1,3,1.7,.031,(),((.031,.03,-.01,.01),))]
        m=QuadraticGaussNetwork([.8,1.1,.9,1.3,1.],[[2.,.2],[.2,1.]],G,edges,.01,np.zeros(5),[0.,0.],[0.,.5])
        s=handoff_certified_release(m,.01,[[1.,0.]],[0.],[0],0).state
        r=advance_analytic_branch(s,.01,np.eye(2),[0.,0.])
        self.assertTrue(np.all(np.abs(r.state.p)>0));self.assertEqual(r.distinct_input_generators,2)
        self.assertLess(abs(r.total_energy_residual),2e-14)
        t=r.certificate.horizon*Fraction(2,5);p,*_=r.path.evaluate(t)
        for i,edge in enumerate(edges):
            expected=np.array([p[edge.left],p[edge.right]])-s.arrivals_at(t)[2*i:2*i+2]
            packets=(r.state.lines[i].right[-1],r.state.lines[i].left[-1])
            np.testing.assert_allclose([x.value(t)*math.sqrt(edge.impedance) for x in packets],expected,atol=2e-14)
    def test_14_remaining_compressive_contact_has_no_projection_or_work(self):
        G=np.zeros((5,2));G[0,0]=1.;G[4,1]=1.
        m=source(G=G,p=[0.,0.,0.,0.,-.02],q=(0.,0.))
        s=handoff_certified_release(m,.1,np.eye(2),[0.,0.],[0,1],0,volume_sources=[1.,0.,0.,0.,0.]).state
        r=advance_analytic_branch(s,.2,np.eye(2),[0.,0.],[1],volume_sources=[1.,0.,0.,0.,0.],other_forces=[0.,-.01])
        self.assertAlmostEqual(r.certificate.load_lower[0],.03,places=14);self.assertEqual(r.state.q[1],0.);self.assertEqual(r.state.v[1],0.)
        self.assertEqual(r.held_gap_residual[0],0.);self.assertLess(abs(r.total_energy_residual),2e-14)
    def test_15_two_independent_held_contacts_can_stay_loaded(self):
        G=np.zeros((5,2));G[0,0]=1.;G[4,1]=1.
        s=lift_quadratic_snapshot(source(G=G,p=[-.02,0.,0.,0.,-.02],q=(0.,0.)))
        r=advance_analytic_branch(s,.2,np.eye(2),[0.,0.],[0,1])
        np.testing.assert_array_equal(r.state.v,[0.,0.]);np.testing.assert_allclose(r.certificate.load_lower,[.02,.02],atol=1e-15)
        self.assertLess(abs(r.total_energy_residual),2e-14)
    def test_16_zero_held_load_is_not_automatically_released(self):
        s=lift_quadratic_snapshot(source())
        with self.assertRaises(ArrivalResolutionRequired):advance_analytic_branch(s,.1,[[1.,0.]],[0.],[0])
    def test_17_zero_unheld_gap_does_not_authorize_a_contact_schedule(self):
        s=lift_quadratic_snapshot(source())
        with self.assertRaises(ArrivalResolutionRequired):advance_analytic_branch(s,.1,[[1.,0.]],[0.])
        self.assertEqual(s.time,0.)
    def test_18_positive_endpoints_do_not_hide_interior_penetration(self):
        s=lift_quadratic_snapshot(source(v=(-1.,0.),q=(.1,.5)))
        self.assertAlmostEqual(.1-math.sin(2*math.pi),.1)
        with self.assertRaises(ArrivalResolutionRequired):advance_analytic_branch(s,2*math.pi,[[1.,0.]],[0.])
        self.assertEqual(s.time,0.);self.assertEqual(s.q[0],.1)
    def test_19_positive_end_loads_do_not_hide_an_interior_release(self):
        G=np.zeros((5,2));G[0]=[1.,1.]
        s=lift_quadratic_snapshot(source(G=G,p=[-.1,0.,0.,0.,0.],q=(1.,0.)))
        with self.assertRaises(ArrivalResolutionRequired):advance_analytic_branch(s,2*math.pi,np.eye(2),[0.,0.],[1])
        self.assertEqual(s.time,0.)
    def test_20_small_incompatible_held_state_is_not_projected(self):
        G=np.zeros((5,2));G[0,0]=1.;G[4,1]=1.
        s=lift_quadratic_snapshot(source(G=G,p=[-.02,0.,0.,0.,-.02],q=(0.,0.),v=(1e-20,0.)))
        with self.assertRaises(ArrivalResolutionRequired):advance_analytic_branch(s,.1,np.eye(2),[0.,0.],[0,1])
        self.assertEqual(s.v[0],1e-20)
        s=replace(s,v=np.zeros(2))
        with self.assertRaises(ArrivalResolutionRequired):advance_analytic_branch(s,.1,[[1.,0.],[2.,0.]],[0.,0.],[0,1])
    def test_21_dimension_limit_rejects_without_truncating_or_changing_physics(self):
        s=seed(True)
        with self.assertRaises(RepresentationLimitRequired):advance_analytic_branch(s,.1,[[1.,0.]],[0.],max_generator_dimension=3)
        a=advance_analytic_branch(s,.1,[[1.,0.]],[0.],max_generator_dimension=128)
        b=advance_analytic_branch(s,.1,[[1.,0.]],[0.],max_generator_dimension=256)
        for name in ('p','v','q'):self.assertEqual(getattr(a.state,name).tobytes(),getattr(b.state,name).tobytes())
        self.assertEqual(a.generator_dimension,b.generator_dimension)
        self.assertEqual(s.time,Fraction(.05))
    def test_22_only_exactly_shared_input_evolutions_are_coalesced(self):
        _,_,_,_,paths,_=return_probe()
        self.assertEqual(paths[1].distinct_input_generators,1)
        m=source(G=np.zeros((5,2)),edges=[QuadraticCavityConnection(0,4,1.,.3)],q=(.1,.2))
        s=lift_quadratic_snapshot(m)
        a=StateSpacePacket(.3,[[-.2]],[1.],[.1]);b=StateSpacePacket(.3,[[-.2]],[2.],[.1])
        s=replace(s,lines=(StateSpaceDelay(Fraction(.3),(a,),(b,)),))
        r=advance_analytic_branch(s,.01,np.eye(2),[0.,0.])
        self.assertEqual(r.distinct_input_generators,2)
    def test_23_malformed_real_model_geometry_and_controls_are_rejected(self):
        s=seed()
        for bad in (replace(s,M=np.zeros((2,2))),replace(s,C=-np.ones(5)),replace(s,lines=(None,))):
            with self.assertRaises(ValueError):unit_step(bad,.1)
        with np.errstate(over='ignore',invalid='ignore'):
            with self.assertRaises(FloatingPointError):lift_quadratic_snapshot(source(p=[1e200,0.,0.,0.,0.],q=(.1,.2)))
        for arguments in ((.1,[[1j,0.]],[0.]),(.1,[[0.,0.]],[0.]),(-1.,[[1.,0.]],[0.])):
            with self.assertRaises(ValueError):advance_analytic_branch(s,*arguments)
        with self.assertRaises(ValueError):unit_step(s,.1,max_generator_dimension=2.5)
        with self.assertRaises(ValueError):advance_analytic_branch(s,.1,[[1.,0.]],[0.],[True])
        with self.assertRaises(ValueError):advance_analytic_branch(s,.1,[[1.,0.]],[0.],volume_sources=[1j,0.,0.,0.,0.])
    def test_24_exact_tiny_clock_survives_a_second_continuous_step(self):
        tiny=Fraction(1,2**60);s=replace(seed(h=tiny),time=Fraction(1));r=unit_step(s,tiny)
        self.assertEqual(r.state.time,1+tiny);self.assertEqual(float(r.state.time),1.)
        self.assertGreater(r.state.q[0],s.q[0]);self.assertGreater(r.state.p[0],s.p[0])
    def test_25_left_tail_bound_keeps_decoupled_linear_motion_sharp(self):
        s=lift_quadratic_snapshot(source(G=np.zeros((5,2)),edges=[QuadraticCavityConnection(0,4,1.,1.)],v=(-.5,0.),q=(.1,.2)))
        wave=StateSpacePacket(1.,[[0.,100.],[-100.,0.]],[1.,0.],[1e-8,0.])
        s=replace(s,lines=(StateSpaceDelay(Fraction(1),(wave,),(wave,)),))
        r=advance_analytic_branch(s,.1,np.eye(2),[0.,0.])
        self.assertAlmostEqual(r.certificate.gap_lower[0],.05,places=14)
        self.assertEqual(r.certificate.tail_bounds[0],0.)
    def test_26_normal_scaling_and_nonorthogonal_coordinates_preserve_motion(self):
        s=seed();r=unit_step(s,.1)
        scaled=advance_analytic_branch(s,.1,[[7.,0.]],[0.],volume_sources=[1.,0.,0.,0.,0.])
        np.testing.assert_array_equal(scaled.state.p,r.state.p)
        S=np.array([[1.,1.],[0.,1.]]);inv=np.linalg.inv(S)
        transformed=replace(s,M=inv.T@s.M@inv,G=s.G@inv,v=S@s.v,q=S@s.q)
        other=advance_analytic_branch(transformed,.1,np.array([[1.,0.]])@inv,[0.],volume_sources=[1.,0.,0.,0.,0.])
        np.testing.assert_allclose(other.state.q,S@r.state.q,atol=2e-14)
        np.testing.assert_allclose(other.state.v,S@r.state.v,atol=2e-14)
        self.assertAlmostEqual(other.state.stored_energy,r.state.stored_energy,places=13)


if __name__=='__main__':unittest.main(verbosity=2)
