"""Independent clocked source integrals, Abel accounts and original p/v/q ODE."""
import unittest
import numpy as np
from scipy.integrate import solve_ivp
from test_forced_content_budget import state,sealed_tents
from test_constrained_delay_energy import geometry,histories
from test_sealed_rotating_force_bound import supplied_modes,unequal_mass_control
from test_sealed_periodic_cell import modal
from constrained_delay_energy import content_energy
from forced_content_budget import content_center
from sealed_clock_variation import sealed_clock_variation,clock_prefix_account,response_budget_from_gap


def bound(a,a0=(0.,0.),M=(0.,0.),V=(0.,0.),P=(.01,.01),Tmin=1.,lo=None,hi=None,E=(0.,0.),elo=None,ehi=None,R=None,w=None,phi=None):
    ww,pp=supplied_modes(a.geometry);w=ww if w is None else w;phi=pp if phi is None else phi
    if R is None:R=np.eye(9)
    z=np.zeros(len(R))
    return sealed_clock_variation(a,w,phi,Tmin,a0,M,V,P,z if lo is None else lo,z if hi is None else hi,E,z if elo is None else elo,z if ehi is None else ehi,R,'nodes')


def account(a,T,D,A,centers=None,R=None,w=None,phi=None):
    ww,pp=supplied_modes(a.geometry);w=ww if w is None else w;phi=pp if phi is None else phi
    if R is None:R=np.eye(9)
    if centers is None:centers=np.zeros((len(T),len(R)))
    return clock_prefix_account(a,w,phi,T,D,A,centers,R,'nodes')


def constant_cell_data(a,T,forces,volumes=None,R=None):
    """Unsigned canonical s_n; independent constant-source integral formula."""
    w,phi=supplied_modes(a.geometry);N=len(T)
    if volumes is None:volumes=np.zeros((N,5))
    if R is None:R=np.eye(9)
    rate=np.array([content_center(a.geometry,u) for u in volumes]);gamma=rate[:,7:]@a.geometry.tangent.M@phi
    d=np.asarray(forces)@phi-1j*w*gamma
    D=d*(-np.expm1(-1j*np.asarray(T)[:,None]*w))/(1j*w)
    increments=(-1.)**np.arange(N)[:,None]*np.asarray(T)[:,None]*(rate@R.T)
    return D,increments


def variable_ode(a,T,source,points=21):
    """Original nine-state equations, actual endpoint handed into next cell."""
    tangent=a.geometry.tangent;ends=np.r_[0.,np.cumsum(T)];initial=a.physical_state.copy();times=[];states=[]
    for n,(left,right) in enumerate(zip(ends[:-1],ends[1:])):
        def rhs(t,x):
            src=(-1.)**n*source(n,t-left)
            return np.r_[(src[:5]-tangent.G@x[5:7])/tangent.C,np.linalg.solve(tangent.M,tangent.G.T@x[:5]-tangent.geometric_tangent@x[7:]+src[5:]),x[5:7]]
        ts=np.linspace(left,right,points);run=solve_ivp(rhs,(left,right),initial,t_eval=ts,method='DOP853',rtol=2e-10,atol=1e-13,max_step=.2)
        assert run.success
        times.extend(ts if n==0 else ts[1:]);states.extend(run.y.T if n==0 else run.y.T[1:]);initial=run.y[:,-1]
    return np.asarray(times),np.asarray(states)


def harmonic_clock(a,N,F=.0001,delta0=.2):
    w,_=supplied_modes(a.geometry);delta=delta0/(np.arange(N)+1);T=(2*np.pi+delta)/w[0];forces=np.zeros((N,2));forces[:,0]=F
    D,centers=constant_cell_data(a,T,forces);A=np.zeros((N,2),complex);A[:,0]=F/w[0]*np.tan(delta/2)
    cap=A[0,0].real;P=F*(2*np.pi+delta0)/w[0]
    b=bound(a,a0=[cap,0.],M=[cap,0.],V=[cap,0.],P=[P,0.],Tmin=2*np.pi/w[0])
    return b,T,forces,D,A,centers


def compensated_clock(a,N,F=.0001):
    w,_=supplied_modes(a.geometry);delta=np.array([.1+.1*(n.bit_count()%2) for n in range(N)]);T=(2*np.pi+delta)/w[0]
    Astar=F/w[0]*np.tan(.1);forces=np.zeros((N,2));forces[:,0]=Astar*w[0]/np.tan(delta/2)
    D,centers=constant_cell_data(a,T,forces);A=np.zeros((N,2),complex);A[:,0]=Astar
    Fmax=Astar*w[0]/np.tan(.05);P=Fmax*(2*np.pi+.2)/w[0]
    b=bound(a,a0=[Astar,0.],M=[Astar,0.],P=[P,0.],Tmin=(2*np.pi+.1)/w[0])
    return b,T,forces,D,A,centers


class ClockVariationTests(unittest.TestCase):
    def test_01_finite_abel_identity_with_nonuniform_durations_and_complex_responses(self):
        a=state(sealed_tents());rng=np.random.default_rng(54);T=rng.uniform(.5,3.,30);w,_=supplied_modes(a.geometry);A=(rng.normal(size=(30,2))+1j*rng.normal(size=(30,2)))*.001
        q=-np.exp(-1j*T[:,None]*w);D=(1-q)*A;p=account(a,T,D,A)
        np.testing.assert_allclose(p.rotating_primitives,p.abel_primitives,rtol=0.,atol=3e-17)
        np.testing.assert_array_equal(p.factorization_residuals,np.zeros_like(D))

    def test_02_small_or_large_factorization_residual_is_not_used_to_repair_actual_data(self):
        a=state(sealed_tents(),zero=True);T=np.ones(4);A=np.zeros((4,2),complex)
        for value in (1e-30,.001):
            D=A.copy();D[0,0]=value;p=account(a,T,D,A)
            self.assertEqual(p.factorization_residuals[0,0],value)
            self.assertEqual(p.rotating_primitives[1,0],value);self.assertEqual(p.abel_primitives[1,0],0.)
            self.assertGreater(abs(p.modal_state_values[1,0]),0.)

    def test_03_actual_initial_phase_center_and_free_energy_are_retained(self):
        a=state(sealed_tents());T=np.linspace(1.,2.,8);p=account(a,T,np.zeros((8,2)),np.zeros((8,2)));w,_=supplied_modes(a.geometry);W0=modal(a,a.physical_state)
        np.testing.assert_allclose(p.modal_state_values,np.exp(1j*p.boundary_times[:,None]*w)*W0,rtol=0.,atol=3e-18)
        np.testing.assert_allclose(p.excess_energy_values,a.excess_energy,rtol=0.,atol=3e-20)
        np.testing.assert_array_equal(p.readout_center_values,np.tile(a.center_state,(9,1)))
        self.assertIs(p.initial.initial_analysis,a)

    def test_04_harmonic_clock_has_infinite_accumulated_lag_but_finite_joint_variation(self):
        a=state(sealed_tents(),zero=True);b,T,f,D,A,c=harmonic_clock(a,1024);p=account(a,T,D,A,c);w,_=supplied_modes(a.geometry)
        self.assertLessEqual(p.response_prefix_variation[-1,0],b.response_variation_caps[0])
        self.assertLessEqual(p.response_absolute_caps[0],b.response_absolute_caps[0])
        self.assertTrue(np.all(abs(p.rotating_primitives)<=b.primitive_caps+3e-16))
        lag=p.boundary_times-np.arange(len(T)+1)*2*np.pi/w[0]
        self.assertGreater(lag[-1],lag[512]);self.assertGreater(lag[-1],7.)

    def test_05_original_p_v_q_ode_with_nonzero_start_obeys_variable_clock_bound(self):
        a=state(sealed_tents());b,T,f,D,A,c=harmonic_clock(a,8);p=account(a,T,D,A,c)
        ts,x=variable_ode(a,T,lambda n,tau:np.r_[np.zeros(5),f[n]])
        self.assertTrue(np.all(abs(x)<=b.envelope.uniform_absolute_cap+3e-12))
        for n in range(9):np.testing.assert_allclose(modal(a,x[n*20]),p.modal_state_values[n],rtol=0.,atol=3e-12)
        self.assertGreater(np.linalg.norm(x[2*20]-a.physical_state),1e-5)

    def test_06_correlated_compensation_works_for_arbitrary_binary_clock_words(self):
        a=state(sealed_tents(),zero=True);b,T,f,D,A,c=compensated_clock(a,128);p=account(a,T,D,A,c)
        np.testing.assert_array_equal(p.response_prefix_variation,0.)
        np.testing.assert_allclose(p.rotating_primitives,A[0]*(1-p.phase_weights),rtol=0.,atol=3e-17)
        self.assertTrue(np.all(p.excess_energy_values<=b.envelope.excess_energy_cap+3e-17))
        self.assertGreater(np.sum(abs(np.diff(T))),20.)

    def test_07_compensated_clock_original_ode_keeps_actual_state_and_intracycle_motion(self):
        a=state(sealed_tents(),zero=True);b,T,f,D,A,c=compensated_clock(a,8);p=account(a,T,D,A,c)
        ts,x=variable_ode(a,T,lambda n,tau:np.r_[np.zeros(5),f[n]])
        self.assertTrue(np.all(abs(x)<=b.envelope.uniform_absolute_cap+3e-12))
        self.assertGreater(np.max(abs(x[:,7])),.001)
        for n in range(9):np.testing.assert_allclose(modal(a,x[n*20]),p.modal_state_values[n],rtol=0.,atol=3e-12)

    def test_08_stage53_unequal_clock_counterexample_has_unbounded_response_variation(self):
        a=state(sealed_tents(),zero=True);w,_=supplied_modes(a.geometry);Tp=(2*np.pi+.2)/w[0];Tm=(2*np.pi-.2)/w[0];F=.0001;r=Tp/Tm
        T=np.tile([Tp,Tm],40);forces=np.zeros((80,2));forces[:,0]=np.tile([F,r*F],40);D,c=constant_cell_data(a,T,forces)
        q=-np.exp(-1j*T[:,None]*w);A=D/(1-q);p=account(a,T,D,A,c)
        self.assertGreater(p.response_prefix_variation[-1,0],10*p.response_prefix_variation[7,0])
        self.assertLess(p.response_absolute_caps[0],.0001)
        Dpair=F*(1+r)*(1-np.exp(-.2j))/(1j*w[0])
        np.testing.assert_allclose(p.rotating_primitives[-1],[40*Dpair,0.],rtol=0.,atol=3e-16)

    def test_09_modal_bound_does_not_justify_a_global_center_bound(self):
        a=state(sealed_tents(),zero=True);w,phi=supplied_modes(a.geometry);T0=2*np.pi/w[0];gamma=.0002;u=a.geometry.tangent.G@phi[:,0]*gamma
        R=np.eye(9);mu=content_center(a.geometry,u*T0);T=np.repeat(T0,10)
        p=account(a,T,np.zeros((10,2)),np.zeros((10,2)),np.tile(mu,(10,1)))
        self.assertAlmostEqual(p.readout_center_values[-1,7],10*gamma*T0)
        velocity_rows=np.eye(9)[[5,6]];b=bound(a,P=[w[0]*gamma*T0,0.],R=velocity_rows)
        self.assertGreater(b.envelope.excess_energy_cap,0.)
        self.assertGreater(p.readout_center_values[-1,7],p.readout_center_values[1,7])

    def test_10_global_signed_center_contracts_certify_only_declared_rows(self):
        a=state(sealed_tents());R=np.eye(9)[[7,5]].copy();R[0]*=-2
        b=bound(a,a0=[.001,0.],M=[.002,0.],V=[.003,0.],lo=[-.01,0.],hi=[.02,0.],R=R)
        self.assertEqual(b.envelope.uniform_absolute_cap.shape,(2,))
        self.assertAlmostEqual(b.envelope.center_readout_lower[0],(R@a.center_state)[0]-.01)
        self.assertAlmostEqual(b.envelope.center_readout_upper[0],(R@a.center_state)[0]+.02)

    def test_11_optional_gap_budget_bounds_joint_response_variation(self):
        a=state(sealed_tents());b,T,f,D,A,c=harmonic_clock(a,60);w,_=supplied_modes(a.geometry);q=-np.exp(-1j*T[:,None]*w);eta=np.repeat(1.9,2)
        d0=abs(D[0]);M=np.max(abs(D),axis=0);VD=np.sum(abs(np.diff(D,axis=0)),axis=0);Vq=np.sum(abs(np.diff(q,axis=0)),axis=0)
        budget=response_budget_from_gap(d0,M,VD,Vq,eta)
        self.assertTrue(np.all(abs(A[0])<=budget.initial_caps+3e-18))
        self.assertTrue(np.all(np.sum(abs(np.diff(A,axis=0)),axis=0)<=budget.variation_caps+3e-18))

    def test_12_separate_clock_source_variations_can_be_much_worse_than_joint_one(self):
        a=state(sealed_tents());b,T,f,D,A,c=compensated_clock(a,128);w,_=supplied_modes(a.geometry);q=-np.exp(-1j*T[:,None]*w)
        VD=np.sum(abs(np.diff(D,axis=0)),axis=0);Vq=np.sum(abs(np.diff(q,axis=0)),axis=0)
        budget=response_budget_from_gap(abs(D[0]),np.max(abs(D),axis=0),VD,Vq,[1.9,1.9])
        self.assertEqual(b.response_variation_caps[0],0.)
        self.assertGreater(budget.variation_caps[0],abs(A[0,0]))

    def test_13_zero_boundary_integrals_never_remove_intracycle_prefix_cap(self):
        a=state(sealed_tents(),zero=True);w,_=supplied_modes(a.geometry);T=np.repeat(2*np.pi/w[0],2);F=.0001
        b=bound(a,P=[F*T[0],0.]);p=account(a,T,np.zeros((2,2)),np.zeros((2,2)))
        ts,x=variable_ode(a,T,lambda n,tau:np.r_[np.zeros(5),F,0.])
        np.testing.assert_array_equal(p.modal_state_values,0.)
        self.assertGreater(np.max(abs(x[:,7])),.001)
        self.assertTrue(np.all(abs(x)<=b.envelope.uniform_absolute_cap+3e-12))

    def test_14_residual_primitive_and_signed_center_budgets_are_separate(self):
        a=state(sealed_tents());base=bound(a);lo=np.zeros(9);hi=np.zeros(9);lo[7]=-.001;hi[7]=.002
        b=bound(a,E=[.0001,0.],elo=lo,ehi=hi)
        self.assertAlmostEqual(b.primitive_caps[0]-base.primitive_caps[0],.0001)
        self.assertAlmostEqual(b.envelope.center_readout_lower[7]-base.envelope.center_readout_lower[7],-.001)
        self.assertAlmostEqual(b.envelope.center_readout_upper[7]-base.envelope.center_readout_upper[7],.002)
        self.assertIs(b.initial.initial_analysis,a)

    def test_15_invalid_time_budgets_shapes_and_nonincreasing_resolved_times_are_rejected(self):
        a=state(sealed_tents())
        for t in (0.,-1.,True,np.inf):
            with self.assertRaises(ValueError):bound(a,Tmin=t)
        for args in (dict(a0=[.1,0.]),dict(V=[-.1,0.]),dict(P=[True,0.]),dict(E=[-.1,0.]),dict(lo=np.ones(9))):
            with self.assertRaises(ValueError):bound(a,**args)
        for T in ([],[0.],[-1.],[[1.,1.]]):
            with self.assertRaises(ValueError):account(a,T,np.zeros((len(T),2)),np.zeros((len(T),2)))
        with self.assertRaises(FloatingPointError):account(a,[1e20,1.],np.zeros((2,2)),np.zeros((2,2)))
        for eta in ([0.,1.],[3.,1.],[True,1.]):
            with self.assertRaises(ValueError):response_budget_from_gap([0.,0.],[0.,0.],[0.,0.],[0.,0.],eta)

    def test_16_occupied_opposite_histories_are_preserved_and_refused(self):
        g=geometry();a=content_energy(g,np.zeros(5),np.zeros(2),np.zeros(2),histories(g,.001,-.001));saved=[h.right.copy() for h in a.histories]
        with self.assertRaises(ValueError):sealed_clock_variation(a,[1.,1.],np.eye(2),1.,[0.,0.],[0.,0.],[0.,0.],[0.,0.],np.zeros(9),np.zeros(9),[0.,0.],np.zeros(9),np.zeros(9),np.eye(9),'nodes')
        for h,z in zip(a.histories,saved):np.testing.assert_array_equal(h.right,z)
        self.assertAlmostEqual(a.excess_energy,8e-6,delta=3e-20)

    def test_17_unequal_mass_mode_permutation_and_sign_covariance(self):
        a=state(unequal_mass_control());w,phi=supplied_modes(a.geometry);T=np.array([2.,3.,4.]);A=np.array([[.001+.001j,.002],[.001+.0009j,.0019],[.0009+.0009j,.0018]]);D=(1+np.exp(-1j*T[:,None]*w))*A
        x=account(a,T,D,A);y=account(a,T,-D[:,::-1],-A[:,::-1],w=w[::-1],phi=-phi[:,::-1])
        np.testing.assert_allclose(x.excess_energy_values,y.excess_energy_values,rtol=0.,atol=3e-18)
        b=bound(a,a0=[.002,.003],M=[.003,.004],V=[.001,.002]);c=bound(a,a0=[.003,.002],M=[.004,.003],V=[.002,.001],w=w[::-1],phi=-phi[:,::-1])
        np.testing.assert_allclose(b.envelope.uniform_absolute_cap,c.envelope.uniform_absolute_cap,rtol=0.,atol=3e-17)

    def test_18_homogeneity_and_readonly_do_not_mutate_the_initial_state(self):
        a=state(sealed_tents());aa=content_energy(a.geometry,3*a.physical_state[:5],3*a.physical_state[5:7],3*a.physical_state[7:],[])
        b=bound(a,a0=[.001,0.],M=[.002,0.],V=[.003,0.]);c=bound(aa,a0=[.003,0.],M=[.006,0.],V=[.009,0.],P=[.03,.03])
        np.testing.assert_allclose(c.envelope.uniform_absolute_cap,3*b.envelope.uniform_absolute_cap,rtol=0.,atol=3e-17)
        self.assertAlmostEqual(c.envelope.excess_energy_cap,9*b.envelope.excess_energy_cap,delta=3e-18)
        p=account(a,[1.],[[0.,0.]],[[0.,0.]])
        for arr in (b.response_variation_caps,b.primitive_caps,p.cell_responses,p.modal_state_values,p.response_prefix_variation):
            with self.assertRaises(ValueError):arr.flat[0]=2.

    def test_19_identical_finite_past_cannot_establish_all_future_variation(self):
        a=state(sealed_tents(),zero=True);w,_=supplied_modes(a.geometry);T=np.repeat(2*np.pi/w[0],40);A=np.zeros((40,2));A[:,0]=.001;A[8:,0]*=(-1.)**np.arange(8,40)
        D=(1+np.exp(-1j*T[:,None]*w))*A;p=account(a,T,D,A)
        np.testing.assert_array_equal(p.response_prefix_variation[:8],0.)
        self.assertGreater(p.response_prefix_variation[-1,0],.05)
        self.assertGreater(abs(p.rotating_primitives[-1,0]),.05)

    def test_20_no_positive_local_gap_is_required_if_resonant_cell_integral_vanishes(self):
        a=state(sealed_tents(),zero=True);w,_=supplied_modes(a.geometry);T=np.array([np.pi/w[0],3*np.pi/w[0],np.pi/w[0]]);F=.0001
        b=bound(a,P=[F*max(T),0.],Tmin=min(T));p=account(a,T,np.zeros((3,2)),np.zeros((3,2)))
        np.testing.assert_array_equal(p.rotating_primitives,0.)
        ts,x=variable_ode(a,T,lambda n,tau:np.r_[np.zeros(5),F*np.cos(3*w[0]*tau),0.])
        self.assertTrue(np.all(abs(x)<=b.envelope.uniform_absolute_cap+3e-12))
        tiny=bound(a,a0=[0.,0.],M=[1e-30,0.],V=[1e-30,0.],P=[1e-30,0.])
        self.assertGreater(tiny.primitive_caps[0],0.)


if __name__=='__main__':unittest.main(verbosity=2)
