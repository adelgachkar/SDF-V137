"""Actual-state tail tubes: bounded forcing does not imply settling."""
import unittest
import numpy as np
from fractions import Fraction
from test_forced_content_budget import state,sealed_tents
from test_constrained_delay_energy import geometry,histories
from test_sealed_rotating_force_bound import supplied_modes,unequal_mass_control
from test_sealed_rotating_source_bound import quadrature_source,physical_ode
from test_sealed_weighted_modulation import analytic_nodes,physical_jump_ode,jump_budgets,weighted
from constrained_delay_energy import content_energy
from sealed_chirp_tail_tube import (first_square_jump_after,square_time_tail_budget,
    sealed_chirp_tail_tube,unforced_continuation)


def tail_budgets(w,curves,rates,scale,anchor):
    return (np.array([[[square_time_tail_budget(c,b-v,scale,anchor),square_time_tail_budget(c,b+v,scale,anchor)] for v in w] for c,b in zip(curves,rates)]),
            np.array([square_time_tail_budget(c,b,scale,anchor) for c,b in zip(curves,rates)]))


def tube(a,T,curves=(.02,),rates=(0.,),sources=None,groups=((0,),),K=None,K0=None,R=None,w=None,phi=None):
    ww,pp=supplied_modes(a.geometry);w=ww if w is None else w;phi=pp if phi is None else phi
    if sources is None:sources=[quadrature_source(a.geometry)]
    if K is None:K=np.zeros((len(groups),2,2))
    if K0 is None:K0=np.zeros(len(groups))
    return sealed_chirp_tail_tube(a,T,w,phi,curves,rates,sources,groups,K,K0,np.eye(9) if R is None else R,'nodes')


def analyzed(g,x):return content_energy(g,x[:5],x[5:7],x[7:],[])


def flip_nodes(a,times,scale=100.):
    last=first_square_jump_after(scale,float(max(times)))-1
    jumps=scale*np.arange(1,last+1,dtype=float)**2;values=(-1.)**np.arange(last+1)
    return analytic_nodes(a,[.02],[0.],[quadrature_source(a.geometry)],[(jumps,values)],np.asarray(times))[0]


class TailTubeTests(unittest.TestCase):
    def test_01_anchor_zero_recovers_stage49_global_contract(self):
        a=state(sealed_tents());w,_=supplied_modes(a.geometry);K,K0=jump_budgets(w,[.02],[0.],100.)
        old=weighted(a,K=K,K0=K0).envelope;new=tube(a,0.,K=K,K0=K0)
        np.testing.assert_allclose(new.shifted_source_bound.envelope.uniform_absolute_cap,old.uniform_absolute_cap,atol=3e-17)
        np.testing.assert_array_equal(new.local_rotating_amplitude_radii,old.primitive_caps)

    def test_02_zero_future_source_retains_free_state_energy_and_phase(self):
        a=state(sealed_tents());e=tube(a,400.,sources=[np.zeros(7)]);ts=np.linspace(0.,80.,201)
        free=unforced_continuation(e,ts);actual=physical_ode(a,[.02],[0.],[np.zeros(7)],ts)
        np.testing.assert_allclose(free,actual,atol=2e-12)
        np.testing.assert_allclose(free[0],a.physical_state,atol=3e-18)
        self.assertAlmostEqual(e.future_energy_lower,a.excess_energy,delta=3e-20)
        np.testing.assert_array_equal(e.unforced_deviation_caps,np.zeros(9))

    def test_03_absolute_anchor_shifts_the_carrier_not_the_physical_state(self):
        a=state(sealed_tents());e=tube(a,123.,rates=[-.7])
        np.testing.assert_allclose(e.shifted_source_bound.original_linear_rates,[-.7+2*.02*123.],atol=0.)
        np.testing.assert_array_equal(e.original_linear_rates,[-.7])
        self.assertIs(e.shifted_source_bound.envelope.initial_analysis,a)
        np.testing.assert_allclose(unforced_continuation(e,[0.])[0],a.physical_state,atol=3e-18)

    def test_04_open_anchor_uses_exact_future_jump_index(self):
        for scale,n in ((100.,1),(100.,2),(.1,2),(1.,10000)):
            boundary=scale*n*n
            for r in (np.nextafter(boundary,0.),boundary,np.nextafter(boundary,np.inf)):
                N=first_square_jump_after(scale,r)
                self.assertGreater(Fraction(scale)*N*N,Fraction(r))
                if N>1:self.assertLessEqual(Fraction(scale)*(N-1)**2,Fraction(r))
        self.assertEqual(first_square_jump_after(100.,np.nextafter(100.,0.)),1)
        self.assertEqual(first_square_jump_after(100.,100.),2)

    def test_05_analytic_remaining_series_dominates_every_sampled_future_prefix(self):
        from sealed_weighted_modulation import shifted_chirp_weight
        for c,b in ((.02,-.204),(-.02,.204),(.02,.204)):
            for r in (0.,100.,400.,10000.):
                N=first_square_jump_after(100.,r);prefix=sum(2*shifted_chirp_weight(c,b,100*n*n) for n in range(N,N+1000))
                self.assertLessEqual(prefix,square_time_tail_budget(c,b,100.,r)+3e-15)

    def test_06_justified_tail_caps_produce_narrowing_tubes(self):
        a=state(sealed_tents(),zero=True);w,_=supplied_modes(a.geometry);errors=[]
        for T in (100.,10000.,1e6):
            K,K0=tail_budgets(w,[.02],[0.],100.,T);errors.append(tube(a,T,K=K,K0=K0).unforced_deviation_caps[7])
        self.assertTrue(errors[0]>errors[1]>errors[2]>0.)
        self.assertLess(errors[2],errors[0]/50)

    def test_07_retained_anchor_predicts_forced_minus_free_original_ode(self):
        a=state(sealed_tents(),zero=True);S=quadrature_source(a.geometry);times=np.unique(np.r_[np.linspace(0.,450.,451),400.]);sched=[(np.array([100.,400.]),np.array([1.,-1.,1.]))]
        actual=physical_jump_ode(a,[.02],[0.],[S],sched,times);idx=np.searchsorted(times,400.);at=analyzed(a.geometry,actual[idx]);w,_=supplied_modes(a.geometry);K,K0=tail_budgets(w,[.02],[0.],100.,400.);e=tube(at,400.,K=K,K0=K0)
        free=unforced_continuation(e,times[idx:]-400.)
        self.assertTrue(np.all(np.abs(actual[idx:]-free)<=e.unforced_deviation_caps+3e-13))
        np.testing.assert_allclose(free[0],actual[idx],atol=3e-18)

    def test_08_future_rotating_amplitudes_stay_inside_the_limit_disks(self):
        a=state(sealed_tents(),zero=True);T=1600.;ts=np.array([T,2000.,3600.,10000.,14400.]);xs=flip_nodes(a,ts);at=analyzed(a.geometry,xs[0]);w,phi=supplied_modes(a.geometry);K,K0=tail_budgets(w,[.02],[0.],100.,T);e=tube(at,T,K=K,K0=K0)
        for s,x in zip(ts,xs):
            now=analyzed(a.geometry,x);W=phi.T@a.geometry.tangent.M@x[5:7]+1j*w*(phi.T@a.geometry.tangent.M@(x[7:]-now.center_state[7:]))
            local=np.exp(-1j*w*(s-T))*W
            self.assertTrue(np.all(np.abs(local-e.local_rotating_amplitude_centers)<=e.local_rotating_amplitude_radii+3e-13))
            self.assertTrue(np.all(now.center_state>=e.limiting_center_lower-3e-13))
            self.assertTrue(np.all(now.center_state<=e.limiting_center_upper+3e-13))

    def test_09_positive_future_energy_floor_despite_persistent_source_and_infinite_tv(self):
        a=state(sealed_tents(),zero=True);T=10000.;ts=np.array([T,11000.,12100.,14400.,15000.]);xs=flip_nodes(a,ts);at=analyzed(a.geometry,xs[0]);w,_=supplied_modes(a.geometry);K,K0=tail_budgets(w,[.02],[0.],100.,T);e=tube(at,T,K=K,K0=K0)
        self.assertGreater(e.future_energy_lower,1e-9)
        for x in xs:
            E=analyzed(a.geometry,x).excess_energy
            self.assertGreaterEqual(E,e.future_energy_lower-3e-18);self.assertLessEqual(E,e.future_energy_upper+3e-18)
            self.assertLessEqual(abs(E-at.excess_energy),e.energy_change_absolute_cap+3e-18)

    def test_10_zero_lower_floor_is_not_a_claim_of_rest(self):
        a=state(sealed_tents(),zero=True);e=tube(a,0.)
        self.assertEqual(e.future_energy_lower,0.)
        self.assertGreater(e.future_energy_upper,0.)
        self.assertGreater(e.unforced_deviation_caps[7],0.)

    def test_11_constant_command_still_has_nonzero_but_vanishing_carrier_tails(self):
        a=state(sealed_tents(),zero=True);radii=[tube(a,T).unforced_deviation_caps[7] for T in (1000.,10000.)]
        self.assertGreater(radii[0],0.);self.assertLess(radii[1],radii[0]/9)
        S=quadrature_source(a.geometry);x=physical_ode(a,[.02],[0.],[S],np.linspace(0.,40.,121))
        self.assertGreater(np.max(np.abs(x[:,5])),1e-5)

    def test_12_loose_constant_remaining_caps_do_not_imply_a_narrowing_computed_tube(self):
        a=state(sealed_tents(),zero=True);x=tube(a,1000.,K=np.ones((1,2,2)));y=tube(a,1e6,K=np.ones((1,2,2)))
        self.assertGreater(y.local_rotating_amplitude_radii[0],.00004)
        self.assertGreater(y.local_rotating_amplitude_radii[0],.9*x.local_rotating_amplitude_radii[0])

    def test_13_coherent_canceling_sources_preserve_actual_initial_energy(self):
        a=state(sealed_tents());S=quadrature_source(a.geometry);e=tube(a,100.,curves=[.02,.02],rates=[0.,0.],sources=[S,-S],groups=((0,1),),K=np.ones((1,2,2)),K0=[1.])
        np.testing.assert_array_equal(e.unforced_deviation_caps,np.zeros(9))
        self.assertAlmostEqual(e.future_energy_lower,a.excess_energy,delta=3e-20)
        self.assertIs(e.shifted_source_bound.envelope.initial_analysis,a)

    def test_14_separate_same_carrier_commands_cannot_be_silently_merged(self):
        a=state(sealed_tents(),zero=True);S=quadrature_source(a.geometry);e=tube(a,100.,curves=[.02,.02],rates=[0.,0.],sources=[S,-S],groups=((0,),(1,)))
        self.assertGreater(e.unforced_deviation_caps[7],0.)
        self.assertGreater(e.future_energy_upper,0.)

    def test_15_unequal_mass_multicarrier_control_with_real_source_jumps(self):
        a=state(unequal_mass_control());S=quadrature_source(a.geometry);sources=[S,.8j*S];curves=[.02,-.03];rates=[0.,.1];w,_=supplied_modes(a.geometry)
        schedules=[(np.array([10.,40.,90.]),np.array([1.,1j,-1.,1.])),(np.array([10.,40.,90.]),np.array([1.,-1.,-1j,1.]))]
        ts=np.unique(np.r_[np.linspace(0.,95.,191),45.]);actual=physical_jump_ode(a,curves,rates,sources,schedules,ts);j=np.searchsorted(ts,45.);at=analyzed(a.geometry,actual[j]);K,K0=tail_budgets(w,curves,rates,10.,45.)
        e=tube(at,45.,curves,rates,sources,groups=((0,),(1,)),K=K,K0=K0);free=unforced_continuation(e,ts[j:]-45.)
        self.assertTrue(np.all(np.abs(actual[j:]-free)<=e.unforced_deviation_caps+3e-13))

    def test_16_mode_order_and_sign_change_neither_tube_nor_free_orbit(self):
        a=state(unequal_mass_control());w,phi=supplied_modes(a.geometry);K,K0=tail_budgets(w,[.02],[0.],100.,100.)
        x=tube(a,100.,K=K,K0=K0);y=tube(a,100.,K=K[:,::-1,:],K0=K0,w=w[::-1],phi=phi[:,::-1]@np.diag([-1.,1.]))
        np.testing.assert_allclose(x.unforced_deviation_caps,y.unforced_deviation_caps,atol=3e-17)
        np.testing.assert_allclose(unforced_continuation(x,[0.,10.,50.]),unforced_continuation(y,[0.,10.,50.]),atol=3e-17)
        self.assertAlmostEqual(x.future_energy_lower,y.future_energy_lower,delta=3e-20)

    def test_17_signed_sparse_readouts_get_only_their_declared_tubes(self):
        a=state(sealed_tents(),zero=True);T=400.;ts=np.linspace(T,1000.,181);xs=flip_nodes(a,ts);at=analyzed(a.geometry,xs[0]);w,_=supplied_modes(a.geometry);K,K0=tail_budgets(w,[.02],[0.],100.,T)
        R=np.zeros((3,9));R[0,7]=-2.;R[1,[0,5]]=[1.,-.5];R[2,[2,8]]=[-.2,.7]
        e=tube(at,T,K=K,K0=K0,R=R);free=unforced_continuation(e,ts-T)
        self.assertEqual(e.unforced_deviation_caps.shape,(3,))
        self.assertTrue(np.all(np.abs((xs-free)@R.T)<=e.unforced_deviation_caps+3e-13))

    def test_18_bad_inputs_and_nonfuture_times_are_refused(self):
        a=state(sealed_tents())
        for T in (-1.,True,np.nan,np.inf):
            with self.assertRaises(ValueError):tube(a,T)
        S=quadrature_source(a.geometry);near=np.nextafter(.1,1.)
        self.assertEqual(.1+2*.02*1e10,near+2*.02*1e10) # Floating local rates alias; original carriers do not.
        with self.assertRaises(ValueError):tube(a,1e10,curves=[.02,.02],rates=[.1,near],sources=[S,-S],groups=((0,1),))
        for K in (np.full((1,2,2),np.inf),np.full((1,2,2),-1.),np.ones((1,2))):
            with self.assertRaises(ValueError):tube(a,10.,K=K)
        for scale,T in ((0.,1.),(-1.,0.),(True,1.),(1.,-1.),(1.,np.nan)):
            with self.assertRaises(ValueError):first_square_jump_after(scale,T)
        e=tube(a,10.)
        for ts in ([],[-1.],[True],[np.inf],[[1.]]):
            with self.assertRaises(ValueError):unforced_continuation(e,ts)

    def test_19_connected_opposite_waves_cannot_be_reset_to_form_a_tail_tube(self):
        g=geometry();a=content_energy(g,np.zeros(5),np.zeros(2),np.zeros(2),histories(g,.001,-.001));saved=[h.right.copy() for h in a.histories]
        with self.assertRaises(ValueError):sealed_chirp_tail_tube(a,100.,[1.,1.],np.eye(2),[.02],[0.],[np.zeros(7)],[(0,)],np.zeros((1,2,2)),[0.],np.eye(9),'nodes')
        for h,x in zip(a.histories,saved):np.testing.assert_array_equal(h.right,x)
        self.assertAlmostEqual(a.excess_energy,8e-6,delta=3e-20)

    def test_20_homogeneity_and_readonly_tail_results(self):
        g=sealed_tents();a=state(g);aa=analyzed(g,3*a.physical_state);S=quadrature_source(g);x=tube(a,100.);y=tube(aa,100.,sources=[3*S])
        np.testing.assert_allclose(y.unforced_deviation_caps,3*x.unforced_deviation_caps,atol=3e-17)
        self.assertAlmostEqual(y.future_energy_lower,9*x.future_energy_lower,delta=3e-20)
        self.assertAlmostEqual(y.future_energy_upper,9*x.future_energy_upper,delta=3e-19)
        np.testing.assert_allclose(unforced_continuation(y,[0.,1.]),3*unforced_continuation(x,[0.,1.]),atol=3e-17)
        for z in (x.observable,x.unforced_deviation_caps,x.local_rotating_amplitude_centers,x.modal_radius_lower):
            with self.assertRaises(ValueError):z.flat[0]=3.


if __name__=='__main__':unittest.main(verbosity=2)
