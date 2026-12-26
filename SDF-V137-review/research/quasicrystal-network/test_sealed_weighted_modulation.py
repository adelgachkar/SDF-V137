"""Weighted phase variation: infinitely many late jumps without state resets."""
import unittest
import numpy as np
from scipy.integrate import solve_ivp,quad
from test_forced_content_budget import state,sealed_tents
from test_constrained_delay_energy import geometry,histories
from test_sealed_rotating_force_bound import supplied_modes,unequal_mass_control,quadratic_integral
from test_sealed_rotating_source_bound import source_chirp,quadrature_source,physical_ode as unmodulated_ode
from constrained_delay_energy import content_energy
from sealed_weighted_modulation import (shifted_chirp_weight,square_time_jump_budget,sealed_weighted_modulation_bound)


def jump_budgets(w,curves,rates,scale):
    K=np.array([[[square_time_jump_budget(c,b-v,scale),square_time_jump_budget(c,b+v,scale)] for v in w] for c,b in zip(curves,rates)])
    K0=np.array([square_time_jump_budget(c,b,scale) for c,b in zip(curves,rates)])
    return K,K0


def weighted(a,curves=(.02,),rates=(0.,),sources=None,groups=((0,),),K=None,K0=None,R=None,w=None,phi=None):
    ww,pp=supplied_modes(a.geometry);w=ww if w is None else w;phi=pp if phi is None else phi
    if sources is None:sources=[quadrature_source(a.geometry)]
    if K is None:K=np.zeros((len(groups),2,2))
    if K0 is None:K0=np.zeros(len(groups))
    return sealed_weighted_modulation_bound(a,w,phi,curves,rates,sources,groups,K,K0,np.eye(9) if R is None else R,'nodes')


def jump_integral(c,b,times,jumps,values):
    t=np.asarray(times);out=values[0]*quadratic_integral(c,b,t)
    for r,delta in zip(jumps,np.diff(values)):
        mask=t>=r
        out[mask]+=delta*(quadratic_integral(c,b,t[mask])-quadratic_integral(c,b,r))
    return out


def analytic_nodes(a,curves,rates,sources,schedules,times):
    t=a.geometry.tangent;w,phi=supplied_modes(a.geometry);times=np.asarray(times)
    L=np.linalg.solve(a.geometry.stiffness,t.G.T/t.C[None,:]);k0=t.C*a.physical_state[:5]+t.G@a.physical_state[7:]
    k=np.tile(k0,(len(times),1));I=np.zeros((len(times),2),dtype=complex)
    for c,b,S,(jumps,values) in zip(curves,rates,sources,schedules):
        S=np.asarray(S,dtype=complex);h=S[5:]@phi;gamma=(L@S[:5])@t.M@phi
        k+=np.real(jump_integral(c,b,times,jumps,values)[:,None]*S[:5])
        for j in range(2):
            plus=h[j]-1j*w[j]*gamma[j];minus=h[j].conjugate()-1j*w[j]*gamma[j].conjugate()
            I[:,j]+=.5*(plus*jump_integral(c,b-w[j],times,jumps,values)+minus*jump_integral(c,b+w[j],times,jumps,values).conjugate())
    qc=k@L.T;z0=phi.T@t.M@(a.physical_state[7:]-a.center_state[7:]);y0=phi.T@t.M@a.physical_state[5:7]
    W=np.exp(1j*np.outer(times,w))*(y0+1j*w*z0+I);q=qc+(W.imag/w)@phi.T;v=W.real@phi.T;p=(k-q@t.G.T)/t.C
    return np.column_stack((p,v,q)),I


def physical_jump_ode(a,curves,rates,sources,schedules,times):
    """Original p/v/q ODE, split at actual source jumps, retaining the state."""
    t=a.geometry.tangent;times=np.asarray(times);curves=np.asarray(curves);rates=np.asarray(rates);S=np.asarray(sources,dtype=complex)
    breaks=sorted({0.,float(times[-1]),*(float(r) for jumps,_ in schedules for r in jumps if 0<r<times[-1])})
    result=np.zeros((len(times),9));initial=a.physical_state.copy()
    for start,end in zip(breaks[:-1],breaks[1:]):
        command=np.array([values[np.searchsorted(jumps,start,side='right')] for jumps,values in schedules])
        def rhs(s,x):
            source=np.real((command*np.exp(1j*(curves*s*s+rates*s)))@S)
            return np.r_[(source[:5]-t.G@x[5:7])/t.C,np.linalg.solve(t.M,t.G.T@x[:5]-t.geometric_tangent@x[7:]+source[5:]),x[5:7]]
        out=solve_ivp(rhs,(start,end),initial,method='DOP853',rtol=2e-10,atol=1e-13,max_step=.2,dense_output=True)
        assert out.success
        mask=(times>=start)&(times<=end);result[mask]=out.sol(times[mask]).T;initial=out.y[:,-1]
    return result


class WeightedModulationTests(unittest.TestCase):
    def test_01_zero_weighted_variation_recovers_stage48(self):
        a=state(sealed_tents());S=quadrature_source(a.geometry);old=source_chirp(a,sources=[S]).envelope;new=weighted(a,sources=[S]).envelope
        np.testing.assert_allclose(new.uniform_absolute_cap,old.uniform_absolute_cap,atol=3e-17)
        self.assertAlmostEqual(new.excess_energy_cap,old.excess_energy_cap,delta=3e-20)

    def test_02_finite_total_variation_is_a_special_case(self):
        a=state(sealed_tents(),zero=True);old=weighted(a);V=4.;K=V*old.base_sideband_caps;K0=V*old.base_center_caps;e=weighted(a,K=K,K0=K0)
        np.testing.assert_allclose(e.envelope.primitive_caps,(1+V)*old.envelope.primitive_caps,atol=3e-18)
        np.testing.assert_allclose(e.envelope.uniform_absolute_cap,(1+V)*old.envelope.uniform_absolute_cap,atol=3e-17)
        self.assertAlmostEqual(e.envelope.excess_energy_cap,(1+V)**2*old.envelope.excess_energy_cap,delta=3e-19)

    def test_03_shifted_kernel_bounds_every_future_interval_and_is_nonincreasing(self):
        for c in (.02,-.02):
            for b in (-.7,0.,.7):
                weights=[]
                for r in (0.,1.,10.,100.):
                    W=shifted_chirp_weight(c,b,r);weights.append(W)
                    for h in (1.,5.):self.assertLessEqual(abs(quadratic_integral(c,b,r+h)-quadratic_integral(c,b,r)),W+3e-13)
                self.assertTrue(np.all(np.diff(weights)<=1e-14))

    def test_04_square_time_jumps_have_summable_weight_but_infinite_total_variation(self):
        for c,b in ((.02,-.204),(.02,.204),(-.02,.204),(-.02,-.204)):
            cap=square_time_jump_budget(c,b,100.);prefix=sum(2*shifted_chirp_weight(c,b,100*n*n) for n in range(1,201))
            self.assertLessEqual(prefix,cap+3e-15)
            values=(-1.)**np.arange(201)
            self.assertEqual(np.sum(np.abs(np.diff(values))),400.) # Full sequence TV diverges.
            self.assertGreater(cap,0.)

    def test_05_early_jump_refusal_is_not_an_instability_verdict(self):
        for c,b,T in ((0.,0.,100.),(.02,0.,0.),(.02,0.,-1.),(.02,-1.,1.)):
            with self.assertRaises(ValueError):square_time_jump_budget(c,b,T)
        self.assertGreater(square_time_jump_budget(.02,-1.,100.),0.)

    def test_06_infinite_flip_contract_controls_finite_prefixes_without_erasing_memory(self):
        a=state(sealed_tents(),zero=True);w,_=supplied_modes(a.geometry);K,K0=jump_budgets(w,[.02],[0.],100.);e=weighted(a,K=K,K0=K0).envelope
        jumps=100*np.arange(1,13,dtype=float)**2;values=(-1.)**np.arange(13);times=np.unique(np.r_[np.linspace(0.,450.,301),jumps-1e-5,jumps,jumps+1e-5])
        x,I=analytic_nodes(a,[.02],[0.],[quadrature_source(a.geometry)],[(jumps,values)],times)
        self.assertEqual(np.sum(abs(np.diff(values))),24.)
        self.assertTrue(np.all(np.abs(x)<=e.uniform_absolute_cap+3e-12))
        self.assertTrue(np.all(np.abs(I)<=e.primitive_caps+3e-13))
        self.assertGreater(np.max(np.abs(x[times>400.,7])),1e-5)

    def test_07_original_ode_matches_fresnel_across_actual_source_jumps(self):
        a=state(sealed_tents(),zero=True);S=quadrature_source(a.geometry);jumps=np.array([100.,400.]);values=np.array([1.,-1.,1.]);times=np.unique(np.r_[np.linspace(0.,450.,451),jumps])
        x=physical_jump_ode(a,[.02],[0.],[S],[(jumps,values)],times);exact,_=analytic_nodes(a,[.02],[0.],[S],[(jumps,values)],times)
        np.testing.assert_allclose(x,exact,atol=2e-11)
        w,_=supplied_modes(a.geometry);K,K0=jump_budgets(w,[.02],[0.],100.);e=weighted(a,K=K,K0=K0).envelope
        self.assertTrue(np.all(np.abs(x)<=e.uniform_absolute_cap+3e-13))

    def test_08_jump_changes_source_not_physical_state(self):
        a=state(sealed_tents(),zero=True);S=quadrature_source(a.geometry);times=np.array([10.-1e-7,10.,10.+1e-7]);x,_=analytic_nodes(a,[.02],[0.],[S],[(np.array([10.]),np.array([1.,-1.]))],times)
        self.assertLess(np.max(np.abs(x[-1]-x[0])),1e-9)
        self.assertGreater(np.linalg.norm(x[1]),1e-5)

    def test_09_single_pi_jump_budget_uses_chord_two_not_angle_pi(self):
        a=state(sealed_tents(),zero=True);w,_=supplied_modes(a.geometry);r=10.
        K=np.array([[[2*shifted_chirp_weight(.02,-v,r),2*shifted_chirp_weight(.02,v,r)] for v in w]])
        K0=[2*shifted_chirp_weight(.02,0.,r)];e=weighted(a,K=K,K0=K0).envelope
        t=np.linspace(0.,60.,241);x,_=analytic_nodes(a,[.02],[0.],[quadrature_source(a.geometry)],[(np.array([r]),np.array([1.,-1.]))],t)
        self.assertTrue(np.all(np.abs(x)<=e.uniform_absolute_cap+3e-14))

    def test_10_identical_carriers_do_not_imply_shared_modulation(self):
        a=state(sealed_tents(),zero=True);S=np.r_[np.zeros(5),.0001,0.]
        separate=weighted(a,[.02,.02],[0.,0.],[S,-S],groups=((0,),(1,))).envelope
        common=weighted(a,[.02,.02],[0.,0.],[S,-S],groups=((0,1),)).envelope
        self.assertGreater(separate.excess_energy_cap,0.);self.assertEqual(common.excess_energy_cap,0.)
        x=unmodulated_ode(a,[.02,.02],[0.,0.],[S,S],np.linspace(0.,60.,181)) # Original second command is -1.
        self.assertGreater(np.max(np.abs(x[:,7])),1e-5)
        self.assertTrue(np.all(np.abs(x)<=separate.uniform_absolute_cap+3e-14))

    def test_11_nonconjugate_sideband_coefficients_survive_common_modulation(self):
        a=state(sealed_tents(),zero=True);base=weighted(a);K=np.zeros((1,2,2));K[:,:,0]=100.
        e=weighted(a,K=K)
        np.testing.assert_allclose(base.positive_sideband_phasors,0.,atol=3e-20)
        np.testing.assert_allclose(e.envelope.primitive_caps,base.envelope.primitive_caps,atol=3e-18)
        K[:,:,1]=100.;f=weighted(a,K=K)
        self.assertGreater(f.envelope.primitive_caps[0],e.envelope.primitive_caps[0])

    def test_12_unknown_constant_initial_phase_needs_no_state_reset(self):
        a=state(sealed_tents());S=quadrature_source(a.geometry);e=weighted(a).envelope;t=np.linspace(0.,60.,181)
        x=unmodulated_ode(a,[.02],[0.],[1j*S],t)
        np.testing.assert_array_equal(x[0],a.physical_state)
        self.assertTrue(np.all(np.abs(x)<=e.uniform_absolute_cap+3e-14))

    def test_13_center_and_rotating_weight_contracts_remain_separate(self):
        a=state(sealed_tents(),zero=True);base=weighted(a).envelope;center=weighted(a,K0=[10.]).envelope;side=weighted(a,K=np.ones((1,2,2))*10).envelope
        np.testing.assert_array_equal(base.primitive_caps,center.primitive_caps)
        np.testing.assert_array_equal(base.center_absolute_caps,side.center_absolute_caps)
        self.assertGreater(center.center_absolute_caps[7],base.center_absolute_caps[7])
        self.assertGreater(side.excess_energy_cap,base.excess_energy_cap)

    def test_14_logarithmic_phase_winding_has_finite_weighted_variation(self):
        a=state(sealed_tents(),zero=True);w,_=supplied_modes(a.geometry);eps=.1;c=.02
        def cap(lam):
            T=max(1.,abs(lam)/abs(c))
            return 4/np.sqrt(abs(c))*eps*np.log1p(T)+2*eps/abs(c)*np.log1p(1/T)
        K=np.array([[[cap(-v),cap(v)] for v in w]]);K0=[cap(0.)];e=weighted(a,K=K,K0=K0).envelope;S=quadrature_source(a.geometry);t=a.geometry.tangent
        def rhs(s,x):
            src=np.real(S*np.exp(1j*(c*s*s+eps*np.log1p(s))))
            return np.r_[(src[:5]-t.G@x[5:7])/t.C,np.linalg.solve(t.M,t.G.T@x[:5]-t.geometric_tangent@x[7:]+src[5:]),x[5:7]]
        ts=np.linspace(0.,80.,241);out=solve_ivp(rhs,(0.,80.),a.physical_state,t_eval=ts,method='DOP853',rtol=2e-10,atol=1e-13,max_step=.2)
        self.assertTrue(out.success);self.assertTrue(np.all(np.abs(out.y.T)<=e.uniform_absolute_cap+3e-14))
        # Integral eps/(1+t) diverges, whereas the weighted tail is O(1/t²).
        T=30.;x=out.y[:,np.searchsorted(ts,T)];k=t.C*x[:5]+t.G@x[7:];qc=np.linalg.solve(a.geometry.stiffness,t.G.T@(k/t.C));W=x[5]+1j*w[0]*(x[7]-qc[0])
        fun=lambda s:np.exp(-1j*w[0]*s)*(e.rotating_source_map@np.real(S*np.exp(1j*(c*s*s+eps*np.log1p(s)))))[0]
        I=quad(lambda s:fun(s).real,0.,T,epsabs=1e-12,limit=1000)[0]+1j*quad(lambda s:fun(s).imag,0.,T,epsabs=1e-12,limit=1000)[0]
        self.assertAlmostEqual(abs(np.exp(-1j*w[0]*T)*W-I),0.,delta=3e-12)

    def test_15_unequal_mass_original_ode_and_source_jumps(self):
        a=state(unequal_mass_control());w,_=supplied_modes(a.geometry);K,K0=jump_budgets(w,[.02],[0.],10.);S=quadrature_source(a.geometry);e=weighted(a,K=K,K0=K0).envelope
        schedules=[(np.array([10.,40.]),np.array([1.,1j,-1.]))];t=np.linspace(0.,45.,181)
        x=physical_jump_ode(a,[.02],[0.],[S],schedules,t);exact,_=analytic_nodes(a,[.02],[0.],[S],schedules,t)
        np.testing.assert_allclose(x,exact,atol=2e-11)
        self.assertTrue(np.all(np.abs(x)<=e.uniform_absolute_cap+3e-14))

    def test_16_multiple_chirps_and_modulators_keep_energy_cross_allowance(self):
        a=state(sealed_tents(),zero=True);S=quadrature_source(a.geometry);w,_=supplied_modes(a.geometry);K,K0=jump_budgets(w,[.02,-.03],[0.,.1],100.)
        e=weighted(a,[.02,-.03],[0.,.1],[S,.8j*S],groups=((0,),(1,)),K=K,K0=K0).envelope
        one=weighted(a,K=K[:1],K0=K0[:1]).envelope;two=weighted(a,[-.03],[.1],[.8j*S],K=K[1:],K0=K0[1:]).envelope
        self.assertGreater(e.excess_energy_cap,one.excess_energy_cap+two.excess_energy_cap)
        schedules=[(np.array([100.,400.]),np.array([1.,-1.,1.])),(np.array([100.,400.]),np.exp(1j*np.array([.3,.8,1.6])))];t=np.linspace(0.,450.,301)
        x,_=analytic_nodes(a,[.02,-.03],[0.,.1],[S,.8j*S],schedules,t)
        self.assertTrue(np.all(np.abs(x)<=e.uniform_absolute_cap+3e-13))

    def test_17_mode_permutation_permutes_weight_budget_rows(self):
        a=state(unequal_mass_control());w,phi=supplied_modes(a.geometry);K,K0=jump_budgets(w,[.02],[0.],100.)
        x=weighted(a,K=K,K0=K0).envelope;y=weighted(a,w=w[::-1],phi=phi[:,::-1]@np.diag([-1.,1.]),K=K[:,::-1,:],K0=K0).envelope
        np.testing.assert_allclose(x.uniform_absolute_cap,y.uniform_absolute_cap,atol=3e-17)

    def test_18_zero_aggregate_future_source_does_not_erase_actual_initial_energy(self):
        a=state(sealed_tents());S=quadrature_source(a.geometry);K=np.ones((1,2,2))*100.;e=weighted(a,[.02,.02],[0.,0.],[S,-S],groups=((0,1),),K=K,K0=[100.]).envelope
        self.assertAlmostEqual(e.excess_energy_cap,a.excess_energy,delta=3e-20)
        self.assertGreater(e.uniform_absolute_cap[7],0.)

    def test_19_partition_and_shared_carrier_validation_retained(self):
        a=state(sealed_tents());S=quadrature_source(a.geometry)
        for groups in (((0,),),((0,0),(1,)),((0,),(0,1)),((True,),(1,)),((0.,),(1,))):
            with self.assertRaises(ValueError):weighted(a,[.02,.02],[0.,0.],[S,S],groups=groups)
        with self.assertRaises(ValueError):weighted(a,[.02,np.nextafter(.02,1.)],[0.,0.],[S,S],groups=((0,1),))

    def test_20_invalid_weighted_contracts_rejected(self):
        a=state(sealed_tents())
        for K in (np.full((1,2,2),-1.),np.full((1,2,2),np.inf),np.full((1,2,2),np.nan),np.ones((1,2,2),dtype=bool),[[[1j,0.],[0.,0.]]],np.zeros((1,2))):
            with self.assertRaises(ValueError):weighted(a,K=K)
        for K0 in ([-1.],[np.inf],[np.nan],[True],['1'],[1j],[]):
            with self.assertRaises(ValueError):weighted(a,K0=K0)

    def test_21_invalid_carrier_kernel_and_readouts_rejected(self):
        a=state(sealed_tents())
        with self.assertRaises(ValueError):weighted(a,curves=[0.])
        with self.assertRaises(ValueError):weighted(a,R=np.eye(8))
        for c,b,r in ((0.,0.,0.),(.02,0.,-1.),(True,0.,0.),(.02,'1',0.),(.02,0.,1j)):
            with self.assertRaises(ValueError):shifted_chirp_weight(c,b,r)

    def test_22_delay_histories_and_incomplete_basis_cannot_be_removed(self):
        g=geometry();a=content_energy(g,np.zeros(5),np.zeros(2),np.zeros(2),histories(g,.001,-.001));saved=[h.right.copy() for h in a.histories]
        with self.assertRaises(ValueError):sealed_weighted_modulation_bound(a,[1.,1.],np.eye(2),[.02],[0.],[np.zeros(7)],[(0,)],np.zeros((1,2,2)),[0.],np.eye(9),'nodes')
        for h,x in zip(a.histories,saved):np.testing.assert_array_equal(h.right,x)
        self.assertAlmostEqual(a.excess_energy,8e-6,delta=3e-20)
        aa=state(sealed_tents());w,phi=supplied_modes(aa.geometry)
        with self.assertRaises(ValueError):weighted(aa,w=w[:1],phi=phi[:,:1])

    def test_23_homogeneity_readonly_and_original_group_identity(self):
        g=sealed_tents();a=state(g);aa=content_energy(g,3*a.physical_state[:5],3*a.physical_state[5:7],3*a.physical_state[7:],[]);S=quadrature_source(g);w,_=supplied_modes(g);K,K0=jump_budgets(w,[.02],[0.],100.)
        x=weighted(a,K=K,K0=K0);y=weighted(aa,sources=[3*S],K=K,K0=K0)
        np.testing.assert_allclose(y.envelope.uniform_absolute_cap,3*x.envelope.uniform_absolute_cap,atol=4e-17)
        self.assertAlmostEqual(y.envelope.excess_energy_cap,9*x.envelope.excess_energy_cap,delta=3e-19)
        self.assertIs(x.envelope.initial_analysis,a)
        for z in (x.weighted_sideband_variation_caps,x.grouped_source_phasors,x.modulated_center_caps,x.envelope.uniform_absolute_cap):
            with self.assertRaises(ValueError):z.flat[0]=99.

    def test_24_unit_modulation_alone_can_cancel_chirp_into_sustained_resonance(self):
        a=state(sealed_tents(),zero=True);w,_=supplied_modes(a.geometry);S=quadrature_source(a.geometry);gamma=.0002;T=2*np.pi*np.array([1.,5.])/w[0]
        # c=exp(-i(.02*t²+omega*t)); actual full source is Re S exp(-i omega*t).
        x=unmodulated_ode(a,[0.],[-w[0]],[S],np.r_[0.,T])
        np.testing.assert_allclose(x[1:,7],-gamma*T,atol=2e-11)
        for t in (0.,10.,100.):self.assertAlmostEqual(shifted_chirp_weight(.02,w[0],t)*(2*.02*t+w[0]),2.,delta=3e-15)
        K=np.zeros((1,2,2));K[0,0,1]=np.inf
        with self.assertRaises(ValueError):weighted(a,K=K)


if __name__=='__main__':unittest.main(verbosity=2)
