"""Rotating source primitives: supplied sealed modes, no L1-force assumption."""
import unittest
import numpy as np
from scipy.integrate import solve_ivp,quad
from scipy.special import fresnel
from test_forced_content_budget import state,sealed_tents
from test_constrained_delay_energy import geometry,histories
from pressure_volume_coupling import fan_interface_control
from five_cavity_wave_network import FiveCavityWaveNetwork
from prestressed_delay_network import prestressed_tangent
from constrained_delay_energy import content_geometry,content_energy
from forced_content_budget import forcing_dual_norm
from sealed_rotating_force_bound import (quadratic_primitive_cap,
    sealed_rotating_force_bound,sealed_chirp_force_bound)


def supplied_modes(g):
    # These TEST controls have explicitly diagonal supplied K and M.
    np.testing.assert_allclose(g.stiffness,np.diag(np.diag(g.stiffness)),atol=2e-16)
    np.testing.assert_allclose(g.tangent.M,np.diag(np.diag(g.tangent.M)),atol=0.)
    return np.sqrt(np.diag(g.stiffness)/np.diag(g.tangent.M)),np.diag(1/np.sqrt(np.diag(g.tangent.M)))


def unequal_mass_control():
    model=fan_interface_control().coupling
    net=FiveCavityWaveNetwork(np.ones(5),np.diag([4.,9.]),model.G,(),.1,np.zeros(5),np.zeros(2),np.zeros(2))
    return content_geometry(prestressed_tangent(model,net))


def chirp(a,curves=(.02,),rates=(0.,),forces=((.0001,0.),),R=None,frequencies=None,modes=None):
    w,phi=supplied_modes(a.geometry)
    return sealed_chirp_force_bound(a,w if frequencies is None else frequencies,phi if modes is None else modes,
        curves,rates,forces,np.eye(9) if R is None else R,'declared nodes')


def physical_ode(a,curves,rates,forces,times):
    """Independent ORIGINAL p/v/q equations, NOT a modal envelope integrator."""
    t=a.geometry.tangent;curves=np.array(curves);rates=np.array(rates);forces=np.asarray(forces,dtype=complex)
    def rhs(s,x):
        f=np.real(np.exp(1j*(curves*s*s+rates*s))@forces)
        return np.r_[-t.G@x[5:7]/t.C,np.linalg.solve(t.M,t.G.T@x[:5]-t.geometric_tangent@x[7:]+f),x[5:7]]
    out=solve_ivp(rhs,(0.,float(times[-1])),a.physical_state,t_eval=times,method='DOP853',rtol=2e-10,atol=1e-13,max_step=.2)
    assert out.success
    return out.y.T


def quadratic_integral(a,b,t):
    """Independent closed Fresnel integral, for bounded test scales only."""
    t=np.asarray(t)
    if a<0:return np.conj(quadratic_integral(-a,-b,t))
    root=np.sqrt(a);z0=b/(2*root);z1=root*t+z0
    def primitive(z):
        S,C=fresnel(z*np.sqrt(2/np.pi))
        return np.sqrt(np.pi/2)*(C+1j*S)
    return np.exp(-1j*b*b/(4*a))/root*(primitive(z1)-primitive(z0))


def analytic_nodes(a,curves,rates,forces,times):
    w,phi=supplied_modes(a.geometry);z0=phi.T@a.geometry.tangent.M@(a.physical_state[7:]-a.center_state[7:]);v0=phi.T@a.geometry.tangent.M@a.physical_state[5:7]
    I=np.zeros((len(times),2),dtype=complex)
    for c,b,F in zip(curves,rates,forces):
        h=np.asarray(F)@phi
        for j in range(2):I[:,j]+=.5*(h[j]*quadratic_integral(c,b-w[j],times)+h[j].conjugate()*quadratic_integral(c,b+w[j],times).conjugate())
    W=np.exp(1j*np.outer(times,w))*(v0+1j*w*z0+I);q=a.center_state[7:]+(W.imag/w)@phi.T;v=W.real@phi.T
    p=a.center_state[:5]-(q-a.center_state[7:])@a.geometry.tangent.G.T/a.geometry.tangent.C
    return np.column_stack((p,v,q)),I


class RotatingForceTests(unittest.TestCase):
    def test_01_free_initial_content_and_motion_are_retained(self):
        a=state(sealed_tents());w,phi=supplied_modes(a.geometry)
        e=sealed_rotating_force_bound(a,w,phi,[0.,0.],np.eye(9),'nodes',zero_volume_sources=True)
        self.assertAlmostEqual(e.excess_energy_cap,a.excess_energy,delta=3e-20)
        x=physical_ode(a,[.02],[0.],[[0.,0.]],np.linspace(0.,80.,121))
        self.assertTrue(np.all(np.abs(x)<=e.uniform_absolute_cap+3e-15))
        self.assertGreater(np.linalg.norm(e.readout_centers),0.)

    def test_02_explicit_zero_volume_contract_is_required(self):
        a=state(sealed_tents());w,phi=supplied_modes(a.geometry)
        for flag in (False,None,1,'yes'):
            with self.assertRaises(ValueError):sealed_rotating_force_bound(a,w,phi,[0.,0.],np.eye(9),'nodes',zero_volume_sources=flag)

    def test_03_delay_histories_cannot_be_silently_sealed(self):
        g=geometry();a=content_energy(g,np.zeros(5),np.zeros(2),np.zeros(2),histories(g,.001,-.001));saved=[h.right.copy() for h in a.histories]
        with self.assertRaises(ValueError):sealed_rotating_force_bound(a,[1.,1.],np.eye(2),[0.,0.],np.eye(9),'nodes',zero_volume_sources=True)
        with self.assertRaises(ValueError):sealed_chirp_force_bound(a,[1.,1.],np.eye(2),[.02],[0.],[[.0001,0.]],np.eye(9),'nodes')
        for h,x in zip(a.histories,saved):np.testing.assert_array_equal(h.right,x)
        self.assertAlmostEqual(a.excess_energy,8e-6,delta=3e-20)

    def test_04_complete_supplied_basis_is_checked_not_repaired(self):
        a=state(sealed_tents());w,phi=supplied_modes(a.geometry)
        for ww,pp in ((w*1.01,phi),(w,2*phi),(w[:1],phi[:,:1]),([-1.,w[1]],phi),(w,[[1.,0.],[0.,0.]])):
            with self.assertRaises(ValueError):chirp(a,frequencies=ww,modes=pp)

    def test_05_quadratic_primitive_caps_cover_both_signs_and_stationary_crossings(self):
        for a in (.02,-.02,1.):
            for b in (-2.,0.,2.):
                cap=quadratic_primitive_cap(a,b)
                for T in (.2,1.,12.):
                    actual=quad(lambda t:np.cos(a*t*t+b*t),0.,T,limit=1000)[0]+1j*quad(lambda t:np.sin(a*t*t+b*t),0.,T,limit=1000)[0]
                    self.assertLessEqual(abs(actual),cap+3e-13)
                    self.assertAlmostEqual(abs(actual-quadratic_integral(a,b,T)),0.,delta=5e-13)

    def test_06_away_from_stationary_point_bound_is_sharper(self):
        self.assertAlmostEqual(quadratic_primitive_cap(.02,3.),2/3)
        self.assertAlmostEqual(quadratic_primitive_cap(-.02,-3.),2/3)
        self.assertGreater(quadratic_primitive_cap(.02,-3.),quadratic_primitive_cap(.02,3.))
        t=np.linspace(0.,100.,201)
        self.assertLess(np.max(np.abs(quadratic_integral(.02,3.,t))),2/3)

    def test_07_slow_sweep_cost_and_zero_curvature_refusal_are_explicit(self):
        self.assertAlmostEqual(quadratic_primitive_cap(.0001,0.),10*quadratic_primitive_cap(.01,0.))
        with self.assertRaises(ValueError):quadratic_primitive_cap(0.,1.)

    def test_08_positive_force_dose_diverges_but_chirped_response_is_bounded(self):
        a=state(sealed_tents(),zero=True);e=chirp(a).envelope;t=np.linspace(0.,80.,401);x=physical_ode(a,[.02],[0.],[[.0001,0.]],t)
        self.assertTrue(np.all(np.abs(x)<=e.uniform_absolute_cap+3e-14))
        energies=[content_energy(a.geometry,z[:5],z[5:7],z[7:],[]).excess_energy for z in x]
        self.assertGreater(max(energies),1e-9);self.assertLessEqual(max(energies),e.excess_energy_cap+3e-18)
        self.assertGreater(forcing_dual_norm(a.geometry,np.zeros(5),[.0001,0.]),0.)
        # Infinite-dose proof is the weighted |cos| series, not these windows.
        dose=[]
        for T in (20.,80.):
            zeros=np.sqrt((np.pi/2+np.pi*np.arange(100))/.02);zeros=zeros[zeros<T]
            dose.append(quad(lambda s:.0001*abs(np.cos(.02*s*s)),0.,T,points=zeros,limit=1000)[0])
        self.assertGreater(dose[1],2*dose[0])

    def test_09_complex_force_fresnel_solution_matches_physical_ode(self):
        a=state(sealed_tents());F=[[.0001+.00003j,-.00007+.00002j]];t=np.linspace(0.,60.,241)
        x=physical_ode(a,[.03],[.1],F,t);exact,_=analytic_nodes(a,[.03],[.1],F,t)
        np.testing.assert_allclose(x,exact,atol=2e-11)
        e=chirp(a,[.03],[.1],F).envelope
        self.assertTrue(np.all(np.abs(x)<=e.uniform_absolute_cap+3e-14))

    def test_10_counterrotating_sideband_must_not_be_dropped(self):
        a=state(sealed_tents(),zero=True);w,_=supplied_modes(a.geometry);e=chirp(a,[-.02],[-w[0]])
        t=np.linspace(0.,80.,401);_,I=analytic_nodes(a,[-.02],[-w[0]],[[.0001,0.]],t)
        wrong_one_side=.5*.0001*e.sideband_integral_caps[0,0,0]
        self.assertGreater(np.max(np.abs(I[:,0])),wrong_one_side)
        self.assertLessEqual(np.max(np.abs(I[:,0])),e.envelope.primitive_caps[0]+3e-16)

    def test_11_conjugate_description_gives_identical_real_force_and_caps(self):
        a=state(sealed_tents(),zero=True);F=np.array([[.0001+.00003j,-.00002j]])
        x=chirp(a,[.02],[.1],F).envelope;y=chirp(a,[-.02],[-.1],F.conjugate()).envelope
        np.testing.assert_allclose(x.uniform_absolute_cap,y.uniform_absolute_cap,atol=3e-17)
        self.assertAlmostEqual(x.excess_energy_cap,y.excess_energy_cap,delta=3e-20)

    def test_12_exact_coherent_force_cancellation_is_preserved(self):
        a=state(sealed_tents(),zero=True);F=np.array([.0001+.00003j,-.00002j]);e=chirp(a,[.02,.02],[.1,.1],[F,-F])
        self.assertEqual(e.coherent_groups,((0,1),));np.testing.assert_array_equal(e.envelope.primitive_caps,np.zeros(2))
        self.assertEqual(e.envelope.excess_energy_cap,0.)
        near=chirp(a,[.02,.02],[.1,.1],[F,-.999*F])
        self.assertGreater(near.envelope.excess_energy_cap,0.)

    def test_13_near_curvatures_are_not_binned_as_one_command(self):
        a=state(sealed_tents(),zero=True);e=chirp(a,[.02,np.nextafter(.02,1.)],[0.,0.],[[.0001,0.],[-.0001,0.]])
        self.assertEqual(e.coherent_groups,((0,),(1,)))
        self.assertGreater(e.envelope.primitive_caps[0],0.)

    def test_14_known_phase_offsets_combine_before_norms(self):
        a=state(sealed_tents(),zero=True);F=np.array([.0001,0.]);x=chirp(a,[.02,.02],[0.,0.],[F,1j*F]);y=chirp(a,forces=[(1+1j)*F])
        np.testing.assert_array_equal(x.envelope.uniform_absolute_cap,y.envelope.uniform_absolute_cap)
        single=chirp(a,forces=[F]).envelope.primitive_caps[0]
        self.assertAlmostEqual(x.envelope.primitive_caps[0],np.sqrt(2)*single)
        self.assertLess(x.envelope.primitive_caps[0],2*single)

    def test_15_distinct_chirps_keep_energy_cross_allowance(self):
        a=state(sealed_tents(),zero=True);F=[[.0001,0.],[.00008j,0.]];e=chirp(a,[.02,-.03],[0.,1.],F).envelope
        separate=sum(chirp(a,[c],[b],[f]).envelope.excess_energy_cap for c,b,f in zip([.02,-.03],[0.,1.],F))
        self.assertGreater(e.excess_energy_cap,separate)
        x=physical_ode(a,[.02,-.03],[0.,1.],F,np.linspace(0.,60.,241))
        self.assertTrue(np.all(np.abs(x)<=e.uniform_absolute_cap+3e-14))

    def test_16_nontrivial_mass_normalization_matches_original_equations(self):
        a=state(unequal_mass_control());F=[[.0001+.00002j,-.0002j]];t=np.linspace(0.,50.,201)
        e=chirp(a,[.025],[.03],F).envelope;x=physical_ode(a,[.025],[.03],F,t);exact,_=analytic_nodes(a,[.025],[.03],F,t)
        np.testing.assert_allclose(x,exact,atol=2e-11)
        self.assertTrue(np.all(np.abs(x)<=e.uniform_absolute_cap+3e-14))

    def test_17_mode_permutation_and_sign_do_not_change_caps(self):
        a=state(unequal_mass_control());w,phi=supplied_modes(a.geometry);x=chirp(a).envelope
        y=chirp(a,frequencies=w[::-1],modes=phi[:,::-1]@np.diag([-1.,1.])).envelope
        np.testing.assert_allclose(x.uniform_absolute_cap,y.uniform_absolute_cap,atol=3e-17)
        self.assertAlmostEqual(x.excess_energy_cap,y.excess_energy_cap,delta=3e-20)

    def test_18_degenerate_basis_rotation_preserves_zero_initial_energy_cap(self):
        a=state(sealed_tents(),zero=True);theta=.4;phi=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]]);F=[[.0001+.00002j,-.0002j]]
        x=chirp(a,forces=F).envelope;y=chirp(a,forces=F,modes=phi).envelope
        self.assertAlmostEqual(x.excess_energy_cap,y.excess_energy_cap,delta=3e-20)
        # Rowwise conservative caps need not be invariant under degeneracy.
        z=physical_ode(a,[.02],[0.],F,np.linspace(0.,40.,121))
        self.assertTrue(np.all(np.abs(z)<=y.uniform_absolute_cap+3e-14))

    def test_19_signed_general_readouts_keep_conserved_combinations(self):
        a=state(sealed_tents());R=np.zeros((2,9));R[0,0]=1.;R[0,7:]=a.geometry.tangent.G[0]/a.geometry.tangent.C[0];R[1,7]=-2.;R[1,5]=3.;R[1,2]=.2
        e=chirp(a,R=R).envelope;x=physical_ode(a,[.02],[0.],[[.0001,0.]],np.linspace(0.,60.,201))
        np.testing.assert_allclose(e.modal_readout_norms[0],0.,atol=3e-16)
        self.assertTrue(np.all(np.abs(x@R.T)<=e.uniform_absolute_cap+3e-14))
        np.testing.assert_allclose(x@R[0],e.readout_centers[0],atol=3e-15)

    def test_20_invalid_primitive_budgets_and_readouts_rejected(self):
        a=state(sealed_tents());w,phi=supplied_modes(a.geometry)
        for B in ([-1.,0.],[np.inf,0.],[np.nan,0.],[True,0.],['1',0.],[1j,0.],[0.],None):
            with self.assertRaises(ValueError):sealed_rotating_force_bound(a,w,phi,B,np.eye(9),'nodes',zero_volume_sources=True)
        for R,name in ((np.eye(8),'nodes'),(np.eye(9),'')):
            with self.assertRaises(ValueError):sealed_rotating_force_bound(a,w,phi,[0.,0.],R,name,zero_volume_sources=True)

    def test_21_invalid_chirp_data_rejected(self):
        a=state(sealed_tents())
        for c,b,F in (([],[],[]),([0.],[1.],[[1.,0.]]),([.02],[0.,1.],[[1.,0.]]),([True],[0.],[[1.,0.]]),([.02],['1'],[[1.,0.]]),([1j],[0.],[[1.,0.]]),([.02],[0.],[[np.inf,0.]]),([.02],[0.],[1.,0.])):
            with self.assertRaises(ValueError):chirp(a,c,b,F)
        for a,b in ((True,0.),('1',0.),(np.nan,0.),(.02,1j)):
            with self.assertRaises(ValueError):quadratic_primitive_cap(a,b)

    def test_22_scaling_preserves_homogeneity_and_outputs_are_readonly(self):
        g=sealed_tents();a=state(g);aa=content_energy(g,3*a.physical_state[:5],3*a.physical_state[5:7],3*a.physical_state[7:],[])
        x=chirp(a);y=chirp(aa,forces=[[.0003,0.]])
        np.testing.assert_allclose(y.envelope.uniform_absolute_cap,3*x.envelope.uniform_absolute_cap,atol=3e-17)
        self.assertAlmostEqual(y.envelope.excess_energy_cap,9*x.envelope.excess_energy_cap,delta=3e-19)
        self.assertIs(x.envelope.initial_analysis,a)
        for z in (x.envelope.primitive_caps,x.envelope.modes,x.envelope.uniform_absolute_cap,x.grouped_force_phasors,x.sideband_integral_caps):
            with self.assertRaises(ValueError):z.flat[0]=99.

    def test_23_persistent_chirp_leaves_nonzero_free_oscillation_amplitude(self):
        # Known Fresnel limits give a nonzero limiting ROTATING integral.
        a=state(sealed_tents(),zero=True);w,_=supplied_modes(a.geometry);c=.02;F=.0001
        def Jinf(b):
            z=b/(2*np.sqrt(c));S,C=fresnel(z*np.sqrt(2/np.pi));P=np.sqrt(np.pi/2)*(C+1j*S)
            return np.exp(-1j*b*b/(4*c))/np.sqrt(c)*(np.sqrt(np.pi/8)*(1+1j)-P)
        limit=.5*F*(Jinf(-w[0])+Jinf(w[0]).conjugate())
        self.assertGreater(abs(limit),1e-5)
        for T in (80.,160.):
            _,I=analytic_nodes(a,[c],[0.],[[F,0.]],[T])
            tail_bound=F*(1/abs(2*c*T-w[0])+1/abs(2*c*T+w[0]))
            self.assertLessEqual(abs(I[0,0]-limit),tail_bound+3e-15)

    def test_24_resonant_sinusoid_fails_primitive_contract_but_offresonant_fits(self):
        a=state(sealed_tents(),zero=True);w,phi=supplied_modes(a.geometry);F=.0001;T=2*np.pi*np.array([1.,10.])/w[0]
        resonant_I=.5*F*(T+(np.exp(-2j*w[0]*T)-1)/(-2j*w[0]))
        self.assertAlmostEqual(abs(resonant_I[1]),10*abs(resonant_I[0]),delta=3e-17)
        b=.7;B=np.array([F*(1/abs(b-w[0])+1/abs(b+w[0])),0.])
        e=sealed_rotating_force_bound(a,w,phi,B,np.eye(9),'offresonant nodes',zero_volume_sources=True)
        x=physical_ode(a,[0.],[b],[[F,0.]],np.linspace(0.,60.,201))
        self.assertTrue(np.all(np.abs(x)<=e.uniform_absolute_cap+3e-14))


if __name__=='__main__':unittest.main(verbosity=2)
