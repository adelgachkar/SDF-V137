"""Imperfect joint responses: shared error, summable error, coherent growth."""
import unittest
import numpy as np
from test_forced_content_budget import state,sealed_tents
from test_constrained_delay_energy import geometry,histories
from test_sealed_rotating_force_bound import supplied_modes,unequal_mass_control
from test_sealed_periodic_cell import modal
from test_sealed_clock_variation import bound,account,compensated_clock,variable_ode
from constrained_delay_energy import content_energy
from forced_content_budget import content_center
from sealed_clock_defect import sealed_clock_defect_bound,clock_defect_disks,defect_budget_from_disks,square_defect_tail_caps


def defect_bound(a,a0=(0.,0.),M=(0.,0.),V=(0.,0.),K=(0.,0.),P=(.01,.01),Tmin=1.,lo=None,hi=None,E=(0.,0.),elo=None,ehi=None,R=None,w=None,phi=None):
    ww,pp=supplied_modes(a.geometry);w=ww if w is None else w;phi=pp if phi is None else phi
    if R is None:R=np.eye(9)
    z=np.zeros(len(R))
    return sealed_clock_defect_bound(a,w,phi,Tmin,a0,M,V,K,P,z if lo is None else lo,z if hi is None else hi,E,z if elo is None else elo,z if ehi is None else ehi,R,'nodes')


def imperfect_clock(a,N,kind='common',eps=.01):
    base,T,f,D,A,c=compensated_clock(a,N)
    if kind=='common':e=np.repeat(eps,N);K=2*abs(A[0])*abs(eps)
    else:
        e=np.array([eps*(-1.)**n.bit_count()/(n+1)**2 for n in range(N)])
        K=square_defect_tail_caps(2*abs(A[0])*abs(eps),0)
    actualD=D*(1+e[:,None]);actualf=f*(1+e[:,None])
    b=defect_bound(a,a0=base.initial_response_caps,M=base.response_absolute_caps,V=base.response_variation_caps,K=K,P=(1+abs(eps))*base.uniform_cell_prefix_caps,Tmin=base.minimum_cell_duration)
    return b,base,T,actualf,actualD,A,c,e


class ClockDefectTests(unittest.TestCase):
    def test_01_zero_defect_budget_recovers_stage54_without_relabeling_residual_sources(self):
        a=state(sealed_tents());args=dict(a0=[.001,0.],M=[.002,0.],V=[.003,0.],E=[.0001,0.])
        x=bound(a,**args);y=defect_bound(a,**args)
        np.testing.assert_array_equal(x.primitive_caps,y.primitive_caps)
        np.testing.assert_array_equal(x.envelope.uniform_absolute_cap,y.envelope.uniform_absolute_cap)
        self.assertIs(y.initial.initial_analysis,a)

    def test_02_defect_and_ordinary_source_budgets_remain_separate(self):
        a=state(sealed_tents());b=defect_bound(a,K=[.001,0.],E=[.002,0.])
        np.testing.assert_array_equal(b.defect_rotating_prefix_caps,[.001,0.])
        np.testing.assert_array_equal(b.mismatch_primitive_caps,[.002,0.])
        self.assertAlmostEqual(b.primitive_caps[0],.013)

    def test_03_joint_time_source_response_disks_enclose_sampled_uncertainties(self):
        rng=np.random.default_rng(55);w=np.array([.7,1.1]);T=np.array([2.,3.,4.]);dt=np.repeat(.1,3)
        D=(rng.normal(size=(3,2))+1j*rng.normal(size=(3,2)))*.01;A=D/3;ed=np.full((3,2),.002);ea=np.full((3,2),.001)
        disks=clock_defect_disks(w,T,dt,D,ed,A,ea)
        for _ in range(100):
            actualT=T+rng.uniform(-1,1,3)*dt # ONE common clock for both modes.
            actualD=D+ed*rng.random((3,2))*np.exp(2j*np.pi*rng.random((3,2)))
            actualA=A+ea*rng.random((3,2))*np.exp(2j*np.pi*rng.random((3,2)))
            actualq=-np.exp(-1j*actualT[:,None]*w);rho=actualD-(1-actualq)*actualA
            self.assertTrue(np.all(abs(rho-disks.defect_centers)<=disks.defect_error_caps+3e-17))

    def test_04_phase_response_error_product_is_not_dropped(self):
        disks=clock_defect_disks([1.,2.],[np.pi],[.1],[[0.,0.]],[[0.,0.]],[[0.,0.]],[[.01,0.]])
        q=-np.exp(-1j*(np.pi+.1));actualrho=-(1-q)*.01
        self.assertGreater(abs(actualrho),.0009)
        self.assertGreaterEqual(disks.defect_error_caps[0,0],.001)
        self.assertLessEqual(abs(actualrho),disks.defect_error_caps[0,0])

    def test_05_nonzero_tiny_defect_is_retained_not_certified_zero(self):
        disks=clock_defect_disks([1.,1.],[1.],[0.],[[1e-30,0.]],[[0.,0.]],[[0.,0.]],[[0.,0.]])
        self.assertEqual(disks.defect_centers[0,0],1e-30)
        budget=defect_budget_from_disks(disks,[0.,0.]) # Explicit supplied zero continuation only.
        self.assertEqual(budget.rotating_prefix_caps[0],1e-30)

    def test_06_future_tail_is_required_and_not_guessed_from_finite_disks(self):
        disks=clock_defect_disks([1.,1.],[1.],[0.],[[0.,0.]],[[0.,0.]],[[0.,0.]],[[0.,0.]])
        with self.assertRaises(TypeError):defect_budget_from_disks(disks)
        x=defect_budget_from_disks(disks,[0.,0.]);y=defect_budget_from_disks(disks,[.1,0.])
        self.assertEqual(x.rotating_prefix_caps[0],0.);self.assertEqual(y.rotating_prefix_caps[0],.1)

    def test_07_square_tail_integral_comparison_includes_all_future_indices(self):
        C=np.array([.001,.002])
        np.testing.assert_array_equal(square_defect_tail_caps(C,0),2*C)
        for N in (1,2,16,128):
            cap=square_defect_tail_caps(C,N);partial=np.sum(1/np.arange(N+1,100001,dtype=float)**2)*C
            self.assertTrue(np.all(partial<cap));np.testing.assert_array_equal(cap,C/N)

    def test_08_square_tail_rejects_underflow_and_unresolved_indices(self):
        for N in (-1,True,1.,2**53+1):
            with self.assertRaises(ValueError):square_defect_tail_caps([.001,0.],N)
        with self.assertRaises(FloatingPointError):square_defect_tail_caps([1e-320,0.],2**53)
        with self.assertRaises(ValueError):square_defect_tail_caps([-.1,0.],0)

    def test_09_persistent_common_calibration_has_bounded_coherent_defect_but_infinite_l1(self):
        a=state(sealed_tents(),zero=True);b,base,T,f,D,A,c,e=imperfect_clock(a,128);p=account(a,T,D,A,c)
        defectsum=p.rotating_primitives-p.abel_primitives
        np.testing.assert_allclose(defectsum,e[0]*A[0]*(1-p.phase_weights),rtol=0.,atol=3e-17)
        self.assertTrue(np.all(abs(defectsum)<=b.defect_rotating_prefix_caps+3e-17))
        self.assertGreater(np.sum(abs(p.factorization_residuals[:,0])),10*b.defect_rotating_prefix_caps[0])
        np.testing.assert_allclose(b.primitive_caps,1.01*base.primitive_caps,rtol=0.,atol=3e-18)

    def test_10_common_calibration_original_ode_preserves_nonzero_initial_state(self):
        a=state(sealed_tents());b,base,T,f,D,A,c,e=imperfect_clock(a,8);p=account(a,T,D,A,c)
        ts,x=variable_ode(a,T,lambda n,tau:np.r_[np.zeros(5),f[n]])
        self.assertTrue(np.all(abs(x)<=b.envelope.uniform_absolute_cap+3e-12))
        for n in range(9):np.testing.assert_allclose(modal(a,x[n*20]),p.modal_state_values[n],rtol=0.,atol=3e-12)
        self.assertGreater(np.max(abs(p.factorization_residuals)),0.)

    def test_11_unknown_decaying_cell_errors_admit_finite_disks_plus_analytic_tail(self):
        a=state(sealed_tents(),zero=True);b,base,T,f,D,A,c,e=imperfect_clock(a,64,kind='decay');w,_=supplied_modes(a.geometry)
        Dref=D/(1+e[:,None]);C=2*abs(A[0])*.01;radii=C/(np.arange(64)[:,None]+1)**2
        disks=clock_defect_disks(w,T,np.zeros(64),Dref,radii,A,np.zeros_like(radii))
        budget=defect_budget_from_disks(disks,square_defect_tail_caps(C,64));p=account(a,T,D,A,c)
        self.assertTrue(np.all(abs(p.rotating_primitives-p.abel_primitives)<=budget.rotating_prefix_caps+3e-17))
        self.assertTrue(np.all(budget.rotating_prefix_caps<=b.defect_rotating_prefix_caps+3e-17))
        self.assertGreater(budget.remaining_absolute_caps[0],0.)

    def test_12_actual_decaying_error_ode_is_not_replaced_by_the_exact_reference(self):
        a=state(sealed_tents(),zero=True);b,base,T,f,D,A,c,e=imperfect_clock(a,8,kind='decay');p=account(a,T,D,A,c)
        ts,x=variable_ode(a,T,lambda n,tau:np.r_[np.zeros(5),f[n]])
        self.assertTrue(np.all(abs(x)<=b.envelope.uniform_absolute_cap+3e-12))
        for n in range(9):np.testing.assert_allclose(modal(a,x[n*20]),p.modal_state_values[n],rtol=0.,atol=3e-12)
        self.assertGreater(abs(p.rotating_primitives[-1,0]-p.abel_primitives[-1,0]),1e-8)

    def test_13_bounded_per_cell_errors_can_add_coherently_instead(self):
        a=state(sealed_tents(),zero=True);w,_=supplied_modes(a.geometry);N=128;T=np.repeat(2*np.pi/w[0],N);F=.0001;eps=.01;D0=F*T[0]/2
        A=np.zeros((N,2),complex);A[:,0]=D0/2;D=np.zeros_like(A);D[:,0]=D0*(1+eps*(-1.)**np.arange(N))
        p=account(a,T,D,A);error=p.rotating_primitives-p.abel_primitives
        np.testing.assert_allclose(error[:,0],np.arange(N+1)*eps*D0,rtol=0.,atol=3e-16)
        self.assertGreater(abs(error[-1,0]),100*eps*D0)

    def test_14_actual_intracycle_cap_cannot_be_inferred_from_zero_defect(self):
        a=state(sealed_tents(),zero=True);w,_=supplied_modes(a.geometry);T=np.repeat(2*np.pi/w[0],2);F=.0001
        b=defect_bound(a,P=[F*T[0],0.]);p=account(a,T,np.zeros((2,2)),np.zeros((2,2)))
        ts,x=variable_ode(a,T,lambda n,tau:np.r_[np.zeros(5),F,0.])
        np.testing.assert_array_equal(p.factorization_residuals,0.)
        self.assertGreater(np.max(abs(x[:,7])),.001)
        self.assertTrue(np.all(abs(x)<=b.envelope.uniform_absolute_cap+3e-12))

    def test_15_center_drift_is_not_erased_by_a_zero_rotating_defect(self):
        a=state(sealed_tents(),zero=True);w,phi=supplied_modes(a.geometry);T0=2*np.pi/w[0];gamma=.0002;u=a.geometry.tangent.G@phi[:,0]*gamma;mu=content_center(a.geometry,u*T0)
        p=account(a,np.repeat(T0,8),np.zeros((8,2)),np.zeros((8,2)),np.tile(mu,(8,1)))
        b=defect_bound(a,P=[w[0]*gamma*T0,0.],R=np.eye(9)[[5,6]])
        self.assertAlmostEqual(p.readout_center_values[-1,7],8*gamma*T0)
        self.assertEqual(b.envelope.uniform_absolute_cap.shape,(2,))

    def test_16_duration_phase_error_is_a_chord_cap_and_never_exceeds_two(self):
        disks=clock_defect_disks([1.,2.],[10.],[9.],[[0.,0.]],[[0.,0.]],[[1.,1.]],[[0.,0.]])
        np.testing.assert_array_equal(disks.phase_error_caps,[[2.,2.]])
        for actualT in (1.1,7.,18.9):
            q=-np.exp(-1j*actualT*np.array([1.,2.]))
            self.assertTrue(np.all(abs(q-disks.phase_centers[0])<=disks.phase_error_caps[0]))

    def test_17_invalid_clock_disks_and_future_budgets_are_rejected(self):
        a=state(sealed_tents())
        for args in (dict(Tmin=0.),dict(K=[-.1,0.]),dict(a0=[.1,0.]),dict(P=[True,0.]),dict(elo=np.ones(9))):
            with self.assertRaises(ValueError):defect_bound(a,**args)
        for dt in ([-.1],[1.],[True]):
            with self.assertRaises(ValueError):clock_defect_disks([1.,1.],[1.],dt,[[0.,0.]],[[0.,0.]],[[0.,0.]],[[0.,0.]])
        with self.assertRaises(ValueError):clock_defect_disks([0.,1.],[1.],[0.],[[0.,0.]],[[0.,0.]],[[0.,0.]],[[0.,0.]])
        disks=clock_defect_disks([1.,1.],[1.],[0.],[[0.,0.]],[[0.,0.]],[[0.,0.]],[[0.,0.]])
        with self.assertRaises(ValueError):defect_budget_from_disks(disks,[-1.,0.])

    def test_18_occupied_wave_history_is_preserved_and_refused(self):
        g=geometry();a=content_energy(g,np.zeros(5),np.zeros(2),np.zeros(2),histories(g,.001,-.001));saved=[h.right.copy() for h in a.histories]
        with self.assertRaises(ValueError):sealed_clock_defect_bound(a,[1.,1.],np.eye(2),1.,[0.,0.],[0.,0.],[0.,0.],[0.,0.],[0.,0.],np.zeros(9),np.zeros(9),[0.,0.],np.zeros(9),np.zeros(9),np.eye(9),'nodes')
        for h,z in zip(a.histories,saved):np.testing.assert_array_equal(h.right,z)
        self.assertAlmostEqual(a.excess_energy,8e-6,delta=3e-20)

    def test_19_unequal_mass_permutation_homogeneity_and_readonly(self):
        a=state(unequal_mass_control());w,phi=supplied_modes(a.geometry);args=dict(a0=[.001,.002],M=[.003,.004],V=[.001,.002],K=[.0001,.0002])
        x=defect_bound(a,**args);y=defect_bound(a,a0=args['a0'][::-1],M=args['M'][::-1],V=args['V'][::-1],K=args['K'][::-1],w=w[::-1],phi=-phi[:,::-1])
        np.testing.assert_allclose(x.envelope.uniform_absolute_cap,y.envelope.uniform_absolute_cap,rtol=0.,atol=3e-17)
        aa=content_energy(a.geometry,3*a.physical_state[:5],3*a.physical_state[5:7],3*a.physical_state[7:],[])
        z=defect_bound(aa,a0=np.array(args['a0'])*3,M=np.array(args['M'])*3,V=np.array(args['V'])*3,K=np.array(args['K'])*3,P=[.03,.03])
        np.testing.assert_allclose(z.envelope.uniform_absolute_cap,3*x.envelope.uniform_absolute_cap,rtol=0.,atol=3e-17)
        self.assertAlmostEqual(z.envelope.excess_energy_cap,9*x.envelope.excess_energy_cap,delta=3e-18)
        for arr in (x.primitive_caps,x.defect_rotating_prefix_caps,square_defect_tail_caps([.001,0.],1)):
            with self.assertRaises(ValueError):arr.flat[0]=2.

    def test_20_identical_finite_past_does_not_justify_a_zero_future_defect_tail(self):
        a=state(sealed_tents(),zero=True);w,_=supplied_modes(a.geometry);N=40;T=np.repeat(2*np.pi/w[0],N);A=np.zeros((N,2),complex);A[:,0]=.001
        D=(1+np.exp(-1j*T[:,None]*w))*A;D[8:,0]+=.00001*(-1.)**np.arange(8,N)
        p=account(a,T,D,A);error=p.rotating_primitives-p.abel_primitives
        np.testing.assert_allclose(error[:9],0.,rtol=0.,atol=3e-18)
        self.assertGreater(abs(error[-1,0]),.0003)
        disks=clock_defect_disks(w,T[:8],np.zeros(8),D[:8],np.zeros((8,2)),A[:8],np.zeros((8,2)))
        # A hypothetical zero future tail is an extra false premise for this continuation.
        self.assertLess(defect_budget_from_disks(disks,[0.,0.]).rotating_prefix_caps[0],1e-17)


if __name__=='__main__':unittest.main(verbosity=2)
