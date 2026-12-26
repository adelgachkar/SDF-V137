"""Finite-clock/source uncertainty, independent actual p/v/q ODE checks."""
import unittest
import numpy as np
from constrained_delay_energy import content_energy
from forced_content_budget import content_center
from test_forced_content_budget import state,sealed_tents
from test_constrained_delay_energy import geometry,histories
from test_sealed_rotating_force_bound import supplied_modes,unequal_mass_control
from test_sealed_clock_variation import compensated_clock,account,variable_ode
from test_sealed_periodic_cell import modal
from sealed_clock_horizon import sealed_clock_horizon


def contract(a,N=8,eps=.01,jitter=.002,volume=True):
    base,T,f,_,_,_=compensated_clock(a,N);w,phi=supplied_modes(a.geometry)
    u=a.geometry.tangent.G@phi[:,0]*2e-5 if volume else np.zeros(5)
    source=np.column_stack((np.tile(u,(N,1)),f));d=source@base.envelope.rotating_source_map.T
    D=d*(-np.expm1(-1j*T[:,None]*w))/(1j*w)
    dt=np.repeat(jitter,N);eD=abs(d)*(dt[:,None]+eps*(T+dt)[:,None]);P=abs(d)*(1+eps)*(T+dt)[:,None]
    rate=np.array([content_center(a.geometry,s[:5]) for s in source]);sign=(-1.)**np.arange(N)[:,None]
    C=sign*T[:,None]*rate;eC=abs(rate)*(dt[:,None]+eps*(T+dt)[:,None])
    args=dict(nominal_durations=T,duration_errors=dt,integral_centers=D,integral_errors=eD,actual_cell_prefix_caps=P,
              center_increment_centers=C,center_increment_errors=eC,center_cell_prefix_lower=np.minimum(0.,C-eC),center_cell_prefix_upper=np.maximum(0.,C+eC),observable=np.eye(9),observable_name='all physical node coordinates')
    actualT=T+jitter*.8*np.sin(np.arange(N)+.4);gain=1+eps*.8*np.cos(np.arange(N)+.2)
    actualD=d*gain[:,None]*(-np.expm1(-1j*actualT[:,None]*w))/(1j*w)
    actualC=sign*(actualT*gain)[:,None]*rate
    return args,actualT,source*gain[:,None],actualD,actualC


def run(a,args,w=None,phi=None):
    ww,pp=supplied_modes(a.geometry)
    return sealed_clock_horizon(a,ww if w is None else w,pp if phi is None else phi,**args)


def simple(a,N=1):
    z=np.zeros((N,2));c=np.zeros((N,9))
    return dict(nominal_durations=np.ones(N),duration_errors=np.zeros(N),integral_centers=z.copy(),integral_errors=z.copy(),actual_cell_prefix_caps=z.copy(),center_increment_centers=c.copy(),center_increment_errors=c.copy(),center_cell_prefix_lower=c.copy(),center_cell_prefix_upper=c.copy(),observable=np.eye(9),observable_name='nodes')


class ClockHorizonTests(unittest.TestCase):
    def test_01_exact_horizon_matches_previous_direct_actual_integral_account(self):
        a=state(sealed_tents());args,T,s,D,C=contract(a,eps=0.,jitter=0.);h=run(a,args);p=account(a,T,D,np.zeros_like(D),C)
        np.testing.assert_allclose(h.nominal_modal_state_values,p.modal_state_values,rtol=0.,atol=3e-17)
        np.testing.assert_allclose(h.boundary_energy_caps,p.excess_energy_values,rtol=0.,atol=3e-18)
        np.testing.assert_allclose(h.nominal_readout_values[0],a.physical_state,rtol=0.,atol=3e-17)
        np.testing.assert_array_equal(h.modal_state_error_caps,0.)

    def test_02_random_joint_duration_and_complex_integral_disks_enclose_actual_boundaries(self):
        a=state(unequal_mass_control());rng=np.random.default_rng(56);args=simple(a,6)
        self.assertGreater(np.ptp(supplied_modes(a.geometry)[0]),0.)
        args['nominal_durations']=rng.uniform(.5,2.,6);args['duration_errors']=np.full(6,.1)
        args['integral_centers']=(rng.normal(size=(6,2))+1j*rng.normal(size=(6,2)))*.001
        args['integral_errors']=np.full((6,2),.0002);args['actual_cell_prefix_caps']=np.full((6,2),.01)
        h=run(a,args)
        for _ in range(80):
            T=args['nominal_durations']+rng.uniform(-1.,1.,6)*args['duration_errors']
            D=args['integral_centers']+args['integral_errors']*rng.random((6,2))*np.exp(2j*np.pi*rng.random((6,2)))
            p=account(a,T,D,np.zeros_like(D))
            self.assertTrue(np.all(abs(p.rotating_primitives-h.rotating_primitive_centers)<=h.rotating_primitive_error_caps+3e-17))
            self.assertTrue(np.all(abs(p.modal_state_values-h.nominal_modal_state_values)<=h.modal_state_error_caps+3e-17))
            self.assertTrue(np.all(p.excess_energy_values<=h.boundary_energy_caps+3e-18))
            self.assertTrue(np.all(p.excess_energy_values>=h.boundary_energy_lower_bounds-3e-18))

    def test_03_free_initial_state_has_phase_error_but_no_energy_uncertainty(self):
        a=state(sealed_tents());args=simple(a,3);args['duration_errors']=np.full(3,.1);h=run(a,args)
        np.testing.assert_allclose(h.boundary_energy_caps,a.excess_energy,rtol=0.,atol=3e-18)
        np.testing.assert_allclose(h.boundary_energy_lower_bounds,a.excess_energy,rtol=0.,atol=3e-18)
        self.assertGreater(np.max(h.modal_state_error_caps[-1]),0.)
        T=args['nominal_durations']+.08;p=account(a,T,np.zeros((3,2)),np.zeros((3,2)))
        self.assertGreater(np.max(abs(p.modal_state_values[-1]-h.nominal_modal_state_values[-1])),1e-7)
        self.assertTrue(np.all(abs(p.modal_state_values-h.nominal_modal_state_values)<=h.modal_state_error_caps+3e-17))

    def test_04_uncertain_full_seven_source_original_ode_stays_in_every_cell_and_boundary_tube(self):
        a=state(sealed_tents(),zero=True);args,T,s,D,C=contract(a);h=run(a,args);p=account(a,T,D,np.zeros_like(D),C)
        ts,x=variable_ode(a,T,lambda n,tau:s[n]);W=np.array([modal(a,xx) for xx in x])
        for n in range(8):
            block=x[n*20:(n+1)*20+1]
            self.assertTrue(np.all(abs(block)<=h.cell_readout_absolute_caps[n]+3e-12))
            self.assertTrue(np.all(.5*np.sum(abs(W[n*20:(n+1)*20+1])**2,axis=1)<=h.cell_energy_caps[n]+3e-18))
        boundaries=x[::20]
        self.assertTrue(np.all(abs(boundaries-h.nominal_readout_values)<=h.boundary_readout_error_caps+3e-12))
        self.assertTrue(np.all(abs(p.modal_state_values-h.nominal_modal_state_values)<=h.modal_state_error_caps+3e-17))
        np.testing.assert_allclose(W[::20],p.modal_state_values,rtol=0.,atol=3e-12)

    def test_05_signed_uncertain_centers_accumulate_without_reset(self):
        a=state(sealed_tents());args,T,s,D,C=contract(a);h=run(a,args);p=account(a,T,D,np.zeros_like(D),C)
        nominal_center=h.initial.initial_readout_centers+np.vstack((np.zeros(9),np.cumsum(args['center_increment_centers'],axis=0)))
        ecenter=np.vstack((np.zeros(9),np.cumsum(args['center_increment_errors'],axis=0)))
        self.assertTrue(np.all(abs(p.readout_center_values-nominal_center)<=ecenter+3e-17))
        self.assertGreater(ecenter[-1,7],ecenter[1,7])
        self.assertGreater(abs(p.readout_center_values[-1,7]-nominal_center[-1,7]),0.)

    def test_06_persistent_bounded_cell_errors_get_a_finite_growing_not_infinite_future_cap(self):
        a=state(sealed_tents(),zero=True);w,_=supplied_modes(a.geometry);N=128;T0=2*np.pi/w[0];D0=.0001*T0/2;args=simple(a,N)
        args['nominal_durations']=np.repeat(T0,N);args['integral_centers'][:,0]=D0;args['integral_errors'][:,0]=.01*D0;args['actual_cell_prefix_caps'][:,0]=1.01*.0001*T0
        h=run(a,args);D=args['integral_centers'].copy();D[:,0]*=1+.01*(-1.)**np.arange(N);p=account(a,np.repeat(T0,N),D,np.zeros_like(D))
        self.assertAlmostEqual(h.rotating_primitive_error_caps[-1,0],N*.01*D0,delta=3e-17)
        self.assertAlmostEqual(h.boundary_energy_caps[-1],p.excess_energy_values[-1],delta=3e-17)
        self.assertEqual(h.scope,'finite_actual_cell_horizon_only');self.assertEqual(h.cell_count,128)
        self.assertGreater(h.boundary_energy_caps[-1],h.boundary_energy_caps[64])

    def test_07_zero_endpoint_integral_does_not_remove_actual_intracycle_motion(self):
        a=state(sealed_tents(),zero=True);w,_=supplied_modes(a.geometry);T0=2*np.pi/w[0];args=simple(a,2)
        args['nominal_durations']=np.repeat(T0,2);args['actual_cell_prefix_caps'][:,0]=.0001*T0
        h=run(a,args);ts,x=variable_ode(a,args['nominal_durations'],lambda n,tau:np.r_[np.zeros(5),.0001,0.])
        self.assertGreater(np.max(abs(x[:,7])),.001);self.assertGreater(h.horizon_energy_cap,0.)
        self.assertTrue(np.all(abs(x)<=h.horizon_readout_absolute_cap+3e-12))

    def test_08_zero_modal_endpoint_source_does_not_erase_finite_center_drift(self):
        a=state(sealed_tents(),zero=True);w,phi=supplied_modes(a.geometry);N=8;T0=2*np.pi/w[0];gamma=.0002
        mu=content_center(a.geometry,a.geometry.tangent.G@phi[:,0]*gamma*T0);args=simple(a,N)
        args['nominal_durations']=np.repeat(T0,N);args['actual_cell_prefix_caps'][:,0]=w[0]*gamma*T0
        args['center_increment_centers']=np.tile(mu,(N,1));args['center_cell_prefix_lower']=np.minimum(0.,args['center_increment_centers']);args['center_cell_prefix_upper']=np.maximum(0.,args['center_increment_centers'])
        h=run(a,args)
        self.assertAlmostEqual(h.nominal_readout_values[-1,7],N*gamma*T0)
        self.assertGreaterEqual(h.horizon_readout_absolute_cap[7],N*gamma*T0)

    def test_09_invalid_duration_uncertainty_and_prefix_caps_are_rejected(self):
        a=state(sealed_tents());base=simple(a)
        for key,value in [('duration_errors',[1.]),('duration_errors',[-.1]),('duration_errors',[True]),('actual_cell_prefix_caps',[[-1.,0.]]),('integral_errors',[[-1.,0.]])]:
            args={**base,key:value}
            with self.assertRaises(ValueError):run(a,args)
        with self.assertRaises(ValueError):run(a,{**base,'nominal_durations':[]})

    def test_10_disjoint_endpoint_and_intracycle_contracts_are_rejected_not_whole_overlapping_disks(self):
        a=state(sealed_tents());args=simple(a);args['integral_centers'][0,0]=.1
        with self.assertRaises(ValueError):run(a,args)
        args['integral_errors'][0,0]=.2;h=run(a,args) # zero actual D remains compatible.
        self.assertGreater(h.boundary_energy_caps[-1],0.)
        args=simple(a);args['center_increment_centers'][0,7]=.1
        with self.assertRaises(ValueError):run(a,args)

    def test_11_unresolved_nominal_or_interval_boundary_times_are_refused(self):
        a=state(sealed_tents());args=simple(a,2);args['nominal_durations']=np.array([1e16,1.])
        with self.assertRaises(FloatingPointError):run(a,args)

    def test_12_smaller_input_uncertainty_shrinks_boundary_and_cell_enclosures(self):
        a=state(sealed_tents());args,*_=contract(a);h=run(a,args)
        small={**args,**{key:args[key]/2 for key in ['duration_errors','integral_errors','center_increment_errors']}};hh=run(a,small)
        self.assertTrue(np.all(hh.boundary_energy_caps<=h.boundary_energy_caps+3e-18))
        self.assertTrue(np.all(hh.boundary_readout_error_caps<=h.boundary_readout_error_caps+3e-17))
        self.assertTrue(np.all(hh.cell_readout_absolute_caps<=h.cell_readout_absolute_caps+3e-17))

    def test_13_unequal_mass_mode_permutation_and_sign_do_not_change_physical_bounds(self):
        a=state(unequal_mass_control());args,*_=contract(a);w,phi=supplied_modes(a.geometry);h=run(a,args)
        other={**args,'integral_centers':-args['integral_centers'][:,::-1],'integral_errors':args['integral_errors'][:,::-1],'actual_cell_prefix_caps':args['actual_cell_prefix_caps'][:,::-1]}
        hh=run(a,other,w=w[::-1],phi=-phi[:,::-1])
        np.testing.assert_allclose(hh.nominal_readout_values,h.nominal_readout_values,rtol=0.,atol=3e-17)
        np.testing.assert_allclose(hh.horizon_readout_absolute_cap,h.horizon_readout_absolute_cap,rtol=0.,atol=3e-17)

    def test_14_joint_source_state_scaling_preserves_homogeneity(self):
        a=state(sealed_tents());args,*_=contract(a);h=run(a,args)
        aa=content_energy(a.geometry,3*a.physical_state[:5],3*a.physical_state[5:7],3*a.physical_state[7:],[])
        keys=['integral_centers','integral_errors','actual_cell_prefix_caps','center_increment_centers','center_increment_errors','center_cell_prefix_lower','center_cell_prefix_upper']
        hh=run(aa,{**args,**{key:3*args[key] for key in keys}})
        np.testing.assert_allclose(hh.horizon_readout_absolute_cap,3*h.horizon_readout_absolute_cap,rtol=0.,atol=3e-17)
        self.assertAlmostEqual(hh.horizon_energy_cap,9*h.horizon_energy_cap,delta=3e-18)

    def test_15_occupied_opposite_wave_histories_are_not_erased_for_finite_bounds(self):
        g=geometry();a=content_energy(g,np.zeros(5),np.zeros(2),np.zeros(2),histories(g,.001,-.001));saved=[h.right.copy() for h in a.histories]
        with self.assertRaises(ValueError):sealed_clock_horizon(a,[1.,1.],np.eye(2),**simple(a))
        for h,z in zip(a.histories,saved):np.testing.assert_array_equal(h.right,z)
        self.assertAlmostEqual(a.excess_energy,8e-6,delta=3e-20)

    def test_16_all_published_arrays_are_readonly(self):
        a=state(sealed_tents());args,*_=contract(a);h=run(a,args)
        for value in vars(h).values():
            if isinstance(value,np.ndarray):
                self.assertFalse(value.flags.writeable)
                with self.assertRaises(ValueError):value.flat[0]=0.

    def test_17_tiny_actual_integral_or_error_is_not_projected_to_zero(self):
        a=state(sealed_tents(),zero=True);args=simple(a);args['integral_centers'][0,0]=1e-30;args['actual_cell_prefix_caps'][0,0]=1e-30
        h=run(a,args);self.assertEqual(h.rotating_primitive_centers[1,0],1e-30);self.assertGreater(abs(h.nominal_modal_state_values[1,0]),0.)
        args['integral_centers'][0,0]=0.;args['integral_errors'][0,0]=1e-30;h=run(a,args)
        self.assertEqual(h.rotating_primitive_error_caps[1,0],1e-30);self.assertGreater(h.boundary_energy_caps[1],0.)

    def test_18_earlier_clock_uncertainty_affects_later_rotating_integrals(self):
        a=state(sealed_tents(),zero=True);args=simple(a,2);args['duration_errors']=np.array([.01,0.]);args['integral_centers'][1]=[.01,.01];args['actual_cell_prefix_caps'][1]=[.02,.02]
        h=run(a,args);T=np.array([1.01,1.]);p=account(a,T,args['integral_centers'],np.zeros((2,2)))
        self.assertTrue(np.all(abs(p.rotating_primitives[-1]-h.rotating_primitive_centers[-1])>1e-7))
        self.assertTrue(np.all(abs(p.rotating_primitives[-1]-h.rotating_primitive_centers[-1])<=h.rotating_primitive_error_caps[-1]+3e-17))
        self.assertGreater(np.min(h.phase_weight_error_caps[-1]),0.)
        np.testing.assert_allclose(h.boundary_time_lower[-1],1.99);np.testing.assert_allclose(h.boundary_time_upper[-1],2.01)

    def test_19_only_declared_mixed_readouts_need_matching_signed_center_contracts(self):
        a=state(sealed_tents());args,T,s,D,C=contract(a);full=run(a,args)
        R=np.array([[1.,0.,0.,0.,0.,0.,0.,3.,0.],[0.,0.,0.,0.,0.,2.,-1.,0.,0.]])
        pos=np.maximum(R,0.);neg=np.minimum(R,0.)
        small={**args,'observable':R,'observable_name':'mixed pressure displacement and velocity',
               'center_increment_centers':args['center_increment_centers']@R.T,
               'center_increment_errors':args['center_increment_errors']@abs(R).T,
               'center_cell_prefix_lower':args['center_cell_prefix_lower']@pos.T+args['center_cell_prefix_upper']@neg.T,
               'center_cell_prefix_upper':args['center_cell_prefix_upper']@pos.T+args['center_cell_prefix_lower']@neg.T}
        h=run(a,small);ts,x=variable_ode(a,T,lambda n,tau:s[n])
        self.assertEqual(h.horizon_readout_absolute_cap.shape,(2,))
        np.testing.assert_allclose(h.nominal_readout_values,full.nominal_readout_values@R.T,rtol=0.,atol=3e-17)
        self.assertTrue(np.all(abs(x@R.T)<=h.horizon_readout_absolute_cap+3e-12))
        self.assertTrue(np.all(abs(x[::20]@R.T-h.nominal_readout_values)<=h.boundary_readout_error_caps+3e-12))


if __name__=='__main__':unittest.main(verbosity=2)
