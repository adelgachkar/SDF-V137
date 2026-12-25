"""Moving content and physical velocity: sealed joint volume/force controls."""
import unittest
import numpy as np
from scipy.integrate import solve_ivp
from test_forced_content_budget import state,sealed_tents
from test_constrained_delay_energy import geometry,histories
from test_sealed_rotating_force_bound import supplied_modes,unequal_mass_control,quadratic_integral,chirp as force_chirp
from test_phasor_variation_multitone_tail import sealed_commands
from test_disturbed_multitone_envelope import zero_bound
from constrained_delay_energy import content_energy
from forced_content_budget import forcing_dual_norm,forced_power_balance
from sealed_rotating_source_bound import sealed_rotating_source_bound,sealed_chirp_source_bound


def source_chirp(a,curves=(.02,),rates=(0.,),sources=None,R=None,w=None,phi=None):
    ww,pp=supplied_modes(a.geometry)
    if sources is None:sources=[np.r_[np.zeros(5),.0001,0.]]
    return sealed_chirp_source_bound(a,ww if w is None else w,pp if phi is None else phi,curves,rates,sources,np.eye(9) if R is None else R,'nodes')


def generic(a,B,lo=None,hi=None,R=None):
    if R is None:R=np.eye(9)
    if lo is None:lo=np.zeros(len(R))
    if hi is None:hi=np.zeros(len(R))
    w,phi=supplied_modes(a.geometry)
    return sealed_rotating_source_bound(a,w,phi,B,lo,hi,R,'nodes')


def physical_ode(a,curves,rates,sources,times):
    """Independent original pressure/velocity/coordinate equations."""
    t=a.geometry.tangent;c=np.asarray(curves);b=np.asarray(rates);S=np.asarray(sources,dtype=complex)
    def rhs(s,x):
        src=np.real(np.exp(1j*(c*s*s+b*s))@S)
        return np.r_[(src[:5]-t.G@x[5:7])/t.C,np.linalg.solve(t.M,t.G.T@x[:5]-t.geometric_tangent@x[7:]+src[5:]),x[5:7]]
    out=solve_ivp(rhs,(0.,float(times[-1])),a.physical_state,t_eval=times,method='DOP853',rtol=2e-10,atol=1e-13,max_step=.2)
    assert out.success
    return out.y.T


def analytic_nodes(a,curves,rates,sources,times):
    """Independent Fresnel/oscillator solution, from original K,G,C,M."""
    t=a.geometry.tangent;w,phi=supplied_modes(a.geometry);times=np.asarray(times)
    k0=t.C*a.physical_state[:5]+t.G@a.physical_state[7:]
    L=np.linalg.solve(a.geometry.stiffness,t.G.T/t.C[None,:])
    k=np.tile(k0,(len(times),1));I=np.zeros((len(times),2),dtype=complex)
    for c,b,S in zip(curves,rates,sources):
        S=np.asarray(S,dtype=complex);h=S[5:]@phi;gamma=(L@S[:5])@t.M@phi
        k+=np.real(quadratic_integral(c,b,times)[:,None]*S[:5])
        for j in range(2):
            plus=h[j]-1j*w[j]*gamma[j];minus=h[j].conjugate()-1j*w[j]*gamma[j].conjugate()
            I[:,j]+=.5*(plus*quadratic_integral(c,b-w[j],times)+minus*quadratic_integral(c,b+w[j],times).conjugate())
    qc=k@L.T;z0=phi.T@t.M@(a.physical_state[7:]-a.center_state[7:]);y0=phi.T@t.M@a.physical_state[5:7]
    W=np.exp(1j*np.outer(times,w))*(y0+1j*w*z0+I)
    q=qc+(W.imag/w)@phi.T;v=W.real@phi.T;p=(k-q@t.G.T)/t.C
    return np.column_stack((p,v,q)),I,qc


def coupled_volume(g,gamma=.0002):
    _,phi=supplied_modes(g)
    return g.tangent.G@phi[:,0]*gamma


def quadrature_source(g,gamma=.0002):
    w,phi=supplied_modes(g);u=coupled_volume(g,gamma)
    f=1j*(g.tangent.M@phi[:,0])*w[0]*gamma
    return np.r_[u,f]


class RotatingSourceTests(unittest.TestCase):
    def test_01_force_only_recovers_stage47(self):
        a=state(sealed_tents());F=[[.0001+.00003j,-.00007j]];S=[np.r_[np.zeros(5),F[0]]]
        old=force_chirp(a,[.02],[.1],F).envelope;new=source_chirp(a,[.02],[.1],S).envelope
        np.testing.assert_allclose(new.uniform_absolute_cap,old.uniform_absolute_cap,atol=3e-17)
        self.assertAlmostEqual(new.excess_energy_cap,old.excess_energy_cap,delta=3e-20)

    def test_02_zero_sources_retain_initial_center_and_energy(self):
        a=state(sealed_tents());e=generic(a,[0.,0.])
        self.assertIs(e.initial_analysis,a);self.assertAlmostEqual(e.excess_energy_cap,a.excess_energy,delta=3e-20)
        np.testing.assert_array_equal(e.initial_readout_centers,a.center_state)

    def test_03_joint_modal_map_reproduces_dual_source_norm(self):
        for g in (sealed_tents(),unequal_mass_control()):
            e=generic(state(g),[0.,0.]);rng=np.random.default_rng(4803)
            for _ in range(20):
                s=rng.normal(size=7)*.001
                self.assertAlmostEqual(np.linalg.norm(e.rotating_source_map@s),forcing_dual_norm(g,s[:5],s[5:]),delta=3e-17)

    def test_04_moving_center_rotation_identity_matches_original_derivative(self):
        a=state(unequal_mass_control());e=generic(a,[0.,0.]);t=a.geometry.tangent;s=np.array([.001,-.002,.0003,.0004,-.0007,.0002,-.0001])
        w=e.frequencies;phi=e.modes;qcdot=np.linalg.solve(a.geometry.stiffness,t.G.T@(s[:5]/t.C))
        zdot=phi.T@t.M@(a.physical_state[5:7]-qcdot)
        acceleration=np.linalg.solve(t.M,t.G.T@a.physical_state[:5]-t.geometric_tangent@a.physical_state[7:]+s[5:])
        Wdot=phi.T@t.M@acceleration+1j*w*zdot
        W=e.initial_modal_velocities+1j*w*e.initial_modal_coordinates
        np.testing.assert_allclose(Wdot,1j*w*W+e.rotating_source_map@s,atol=3e-18)
        power=forced_power_balance(a,s[:5],s[5:])
        self.assertAlmostEqual(np.real(np.vdot(W,e.rotating_source_map@s)),power.excess_power,delta=3e-19)

    def test_05_discontinuous_volume_is_not_a_velocity_impulse(self):
        a=state(sealed_tents(),zero=True);u=coupled_volume(a.geometry);s=np.r_[u,np.zeros(2)];base=generic(a,[0.,0.]);D=base.rotating_source_map
        B=2*np.abs(D@s);center=base.center_rate_map@s
        e=generic(a,B,np.minimum(0.,center),np.maximum(0.,center))
        times=np.unique(np.r_[0.,1.-1e-7,1.,1.+1e-7,2.,np.linspace(0.,42.,161)])
        seg=[(1.,[1.],[0.],s),(1.,[1.],[0.],-s),(40.,[1.],[0.],np.zeros(7))]
        x=sealed_commands(a.geometry,zero_bound(a).references,seg,times)
        self.assertTrue(np.all(np.abs(x)<=e.uniform_absolute_cap+3e-15))
        self.assertLess(np.max(np.abs(x[np.searchsorted(times,1.+1e-7),5:7]-x[np.searchsorted(times,1.-1e-7),5:7])),1e-10)
        self.assertGreater(np.max(np.abs(x[:,5:7])),1e-6)

    def test_06_mixed_complex_sources_match_physical_ode_and_fresnel(self):
        a=state(sealed_tents());S=[np.r_[(1+.3j)*coupled_volume(a.geometry),.0001j,-.00003]];t=np.linspace(0.,60.,241)
        e=source_chirp(a,[.03],[.1],S).envelope;x=physical_ode(a,[.03],[.1],S,t);exact,_,_=analytic_nodes(a,[.03],[.1],S,t)
        np.testing.assert_allclose(x,exact,atol=2e-11)
        self.assertTrue(np.all(np.abs(x)<=e.uniform_absolute_cap+3e-14))

    def test_07_coupled_volume_alone_excites_positive_excess_energy(self):
        a=state(sealed_tents(),zero=True);S=[np.r_[coupled_volume(a.geometry),np.zeros(2)]];e=source_chirp(a,sources=S).envelope;t=np.linspace(0.,80.,321)
        x=physical_ode(a,[.02],[0.],S,t);exact,_,_=analytic_nodes(a,[.02],[0.],S,t)
        np.testing.assert_allclose(x,exact,atol=2e-11)
        E=[content_energy(a.geometry,v[:5],v[5:7],v[7:],[]).excess_energy for v in x]
        self.assertGreater(max(E),1e-10);self.assertLessEqual(max(E),e.excess_energy_cap+3e-18)

    def test_08_uncoupled_middle_volume_moves_center_with_zero_modal_budget(self):
        a=state(sealed_tents(),zero=True);S=np.zeros(7);S[2]=.02;e=source_chirp(a,[1.],[0.],[S]).envelope;t=np.linspace(0.,12.,121)
        x=physical_ode(a,[1.],[0.],[S],t)
        self.assertEqual(e.excess_energy_cap,0.);self.assertGreater(e.center_absolute_caps[2],0.)
        self.assertTrue(np.all(np.abs(x)<=e.uniform_absolute_cap+2e-11))

    def test_09_known_joint_quadratures_reduce_budget_before_absolute_values(self):
        a=state(sealed_tents(),zero=True);S=quadrature_source(a.geometry);e=source_chirp(a,sources=[S]);t=np.linspace(0.,80.,321)
        np.testing.assert_allclose(e.positive_sideband_phasors,0.,atol=3e-20)
        self.assertGreater(abs(e.negative_sideband_phasors[0,0]),1e-5)
        # Portwise separation loses the known relative quadrature.
        vol=source_chirp(a,sources=[np.r_[S[:5],0.,0.]]).envelope.primitive_caps
        force=source_chirp(a,sources=[np.r_[np.zeros(5),S[5:]]]).envelope.primitive_caps
        self.assertLess(e.envelope.primitive_caps[0],(vol+force)[0])
        beta=[]
        for z in (0.,.3,1.7,4.):
            s=np.real(S*np.exp(1j*z));beta.append(forcing_dual_norm(a.geometry,s[:5],s[5:]))
        np.testing.assert_allclose(beta,beta[0],rtol=2e-14)
        self.assertGreater(beta[0],0.) # Constant positive beta => infinite total dose.
        x=physical_ode(a,[.02],[0.],[S],t)
        self.assertTrue(np.all(np.abs(x)<=e.envelope.uniform_absolute_cap+3e-14))

    def test_10_negative_sideband_is_not_conjugate_of_positive(self):
        a=state(sealed_tents(),zero=True);S=quadrature_source(a.geometry);e=source_chirp(a,sources=[S]);t=np.linspace(0.,80.,321)
        _,I,_=analytic_nodes(a,[.02],[0.],[S],t)
        wrong=.5*np.abs(e.positive_sideband_phasors[0,0])*np.sum(e.sideband_integral_caps[0,0])
        self.assertGreater(np.max(np.abs(I[:,0])),100*wrong+1e-6)
        self.assertLessEqual(np.max(np.abs(I[:,0])),e.envelope.primitive_caps[0]+3e-16)

    def test_11_negative_curvature_and_both_modal_sidebands(self):
        a=state(sealed_tents(),zero=True);w,_=supplied_modes(a.geometry);S=quadrature_source(a.geometry);t=np.linspace(0.,60.,241)
        e=source_chirp(a,[-.02],[-w[0]],[S]).envelope;x=physical_ode(a,[-.02],[-w[0]],[S],t);exact,_,_=analytic_nodes(a,[-.02],[-w[0]],[S],t)
        np.testing.assert_allclose(x,exact,atol=2e-11)
        self.assertTrue(np.all(np.abs(x)<=e.uniform_absolute_cap+3e-14))

    def test_12_exact_joint_seven_source_cancellation_not_near_cancellation(self):
        a=state(sealed_tents(),zero=True);S=quadrature_source(a.geometry);e=source_chirp(a,[.02,.02],[0.,0.],[S,-S])
        self.assertEqual(e.coherent_groups,((0,1),));self.assertEqual(e.envelope.excess_energy_cap,0.)
        np.testing.assert_array_equal(e.envelope.uniform_absolute_cap,np.zeros(9))
        near=source_chirp(a,[.02,.02],[0.,0.],[S,-.999*S])
        self.assertGreater(near.envelope.primitive_caps[0],0.)
        split=source_chirp(a,[.02,np.nextafter(.02,1.)],[0.,0.],[S,-S]);self.assertEqual(len(split.coherent_groups),2)

    def test_13_multiple_chirps_keep_modal_energy_cross_terms(self):
        a=state(sealed_tents(),zero=True);S=quadrature_source(a.geometry);e=source_chirp(a,[.02,-.03],[0.,.1],[S,.8j*S]).envelope
        one=source_chirp(a,[.02],[0.],[S]).envelope;two=source_chirp(a,[-.03],[.1],[.8j*S]).envelope
        self.assertGreater(e.excess_energy_cap,one.excess_energy_cap+two.excess_energy_cap)
        x=physical_ode(a,[.02,-.03],[0.,.1],[S,.8j*S],np.linspace(0.,60.,241))
        self.assertTrue(np.all(np.abs(x)<=e.uniform_absolute_cap+3e-14))

    def test_14_nonzero_initial_center_is_added_not_replaced(self):
        a=state(sealed_tents());S=quadrature_source(a.geometry);e=source_chirp(a,sources=[S]).envelope
        self.assertIs(e.initial_analysis,a)
        np.testing.assert_allclose(e.center_readout_lower,a.center_state+e.center_increment_lower,atol=0.)
        self.assertGreater(e.excess_energy_cap,a.excess_energy)

    def test_15_unequal_supplied_masses_match_original_equations(self):
        a=state(unequal_mass_control());S=(1+.2j)*quadrature_source(a.geometry);t=np.linspace(0.,60.,241)
        e=source_chirp(a,[.025],[.03],[S]).envelope;x=physical_ode(a,[.025],[.03],[S],t);exact,_,_=analytic_nodes(a,[.025],[.03],[S],t)
        np.testing.assert_allclose(x,exact,atol=2e-11)
        self.assertTrue(np.all(np.abs(x)<=e.uniform_absolute_cap+3e-14))

    def test_16_mode_permutation_and_sign_preserve_caps(self):
        a=state(unequal_mass_control());S=quadrature_source(a.geometry);w,phi=supplied_modes(a.geometry)
        e=source_chirp(a,sources=[S]).envelope;other=source_chirp(a,sources=[S],w=w[::-1],phi=phi[:,::-1]@np.diag([-1.,1.])).envelope
        np.testing.assert_allclose(e.uniform_absolute_cap,other.uniform_absolute_cap,atol=3e-17)
        self.assertAlmostEqual(e.excess_energy_cap,other.excess_energy_cap,delta=3e-20)

    def test_17_signed_center_increments_are_relative_to_actual_initial_center(self):
        g=sealed_tents();p=np.zeros(5);p[2]=.003;a=content_energy(g,p,np.zeros(2),np.zeros(2),[]);R=np.zeros((2,9));R[:,2]=[-2.,3.]
        e=generic(a,[0.,0.],[-.02,0.],[0.,.03],R=R)
        np.testing.assert_allclose(e.uniform_absolute_cap,[.026,.039],atol=3e-17)
        s=np.zeros(7);s[2]=.01;times=np.array([0.,1.,2.,12.])
        x=sealed_commands(g,zero_bound(a).references,[(1.,[1.],[0.],s),(1.,[1.],[0.],-s),(10.,[1.],[0.],np.zeros(7))],times,initial=a.physical_state)
        self.assertTrue(np.all(np.abs(x@R.T)<=e.uniform_absolute_cap+3e-17))

    def test_18_selected_velocity_does_not_certify_drifting_coordinate_center(self):
        a=state(sealed_tents(),zero=True);s=np.r_[coupled_volume(a.geometry),0.,0.];R=np.eye(9)[5:6];base=generic(a,[0.,0.]);w=base.frequencies
        B=2*np.abs(base.rotating_source_map@s)/w;e=generic(a,B,R=R)
        times=np.linspace(0.,80.,321);x=physical_ode(a,[0.],[0.],[s],times)
        self.assertTrue(np.all(np.abs(x@R.T)<=e.uniform_absolute_cap+3e-15))
        self.assertGreater(x[-1,7],.005)
        self.assertGreater(max(content_energy(a.geometry,z[:5],z[5:7],z[7:],[]).excess_energy for z in x),1e-10)

    def test_19_zero_modal_budget_does_not_bound_uncontrolled_pressure_center(self):
        a=state(sealed_tents(),zero=True);s=np.zeros(7);s[2]=.01;x=physical_ode(a,[0.],[0.],[s],[0.,1.,10.])
        np.testing.assert_allclose(x[:,2],[0.,.01,.1],atol=3e-14)
        hi=np.zeros(9);hi[2]=np.inf
        with self.assertRaises(ValueError):generic(a,[0.,0.],hi=hi)

    def test_20_invalid_primitive_and_center_contracts_rejected(self):
        a=state(sealed_tents())
        for B in ([-1.,0.],[np.inf,0.],[np.nan,0.],[True,0.],['1',0.],[1j,0.],[0.],None):
            with self.assertRaises(ValueError):generic(a,B)
        for lo,hi in (([.1],[1.]),([-1.],[-.1]),([0.,0.],[0.]),([True],[0.]),([0.],[np.nan])):
            with self.assertRaises(ValueError):generic(a,[0.,0.],lo,hi,R=np.eye(9)[7:8])

    def test_21_invalid_chirp_and_readout_data_rejected(self):
        a=state(sealed_tents());S=quadrature_source(a.geometry)
        for c,b,F in (([],[],[]),([0.],[1.],[S]),([.02],[0.,1.],[S]),([True],[0.],[S]),([.02],['0'],[S]),([.02],[0.],[[1.,0.]]),([.02],[0.],[[np.inf]*7])):
            with self.assertRaises(ValueError):source_chirp(a,c,b,F)
        with self.assertRaises(ValueError):source_chirp(a,R=np.eye(8))

    def test_22_connected_histories_and_incomplete_modes_are_not_removed(self):
        g=geometry();a=content_energy(g,np.zeros(5),np.zeros(2),np.zeros(2),histories(g,.001,-.001));saved=[h.left.copy() for h in a.histories]
        with self.assertRaises(ValueError):sealed_rotating_source_bound(a,[1.,1.],np.eye(2),[0.,0.],np.zeros(9),np.zeros(9),np.eye(9),'nodes')
        for h,x in zip(a.histories,saved):np.testing.assert_array_equal(h.left,x)
        self.assertAlmostEqual(a.excess_energy,8e-6,delta=3e-20)
        aa=state(sealed_tents());w,phi=supplied_modes(aa.geometry)
        with self.assertRaises(ValueError):source_chirp(aa,w=w[:1],phi=phi[:,:1])
        with self.assertRaises(ValueError):source_chirp(aa,w=w*1.1)

    def test_23_scaling_readonly_and_retained_original_sources(self):
        g=sealed_tents();a=state(g);aa=content_energy(g,3*a.physical_state[:5],3*a.physical_state[5:7],3*a.physical_state[7:],[]);S=quadrature_source(g)
        x=source_chirp(a,sources=[S]);y=source_chirp(aa,sources=[3*S])
        np.testing.assert_allclose(y.envelope.uniform_absolute_cap,3*x.envelope.uniform_absolute_cap,atol=4e-17)
        self.assertAlmostEqual(y.envelope.excess_energy_cap,9*x.envelope.excess_energy_cap,delta=3e-19)
        np.testing.assert_array_equal(x.original_source_phasors[0],S)
        for z in (x.envelope.rotating_source_map,x.envelope.center_rate_map,x.envelope.primitive_caps,x.envelope.uniform_absolute_cap,x.original_source_phasors,x.negative_sideband_phasors):
            with self.assertRaises(ValueError):z.flat[0]=9.

    def test_24_bounded_volume_primitive_can_still_drive_modal_resonance(self):
        a=state(sealed_tents(),zero=True);w,phi=supplied_modes(a.geometry);gamma=.0002;S=np.r_[coupled_volume(a.geometry,gamma),0.,0.]
        T=2*np.pi*np.array([1.,5.])/w[0];times=np.r_[0.,T]
        x=physical_ode(a,[0.],[w[0]],[S],times)
        # qc=phi1*(gamma/omega)*sin(omega*t) is bounded, but q(T)=-gamma*T/2.
        np.testing.assert_allclose(x[1:,7],-gamma*T/2,atol=2e-11)
        self.assertGreater(abs(x[-1,7]),4*abs(x[1,7]))
        I_at_T=-.5j*w[0]*gamma*T
        self.assertAlmostEqual(abs(I_at_T[1]),5*abs(I_at_T[0]),delta=3e-17)
        with self.assertRaises(ValueError):generic(a,[np.inf,0.])


if __name__=='__main__':unittest.main(verbosity=2)
