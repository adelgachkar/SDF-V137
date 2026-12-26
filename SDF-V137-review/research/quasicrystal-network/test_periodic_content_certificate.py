"""Independent history integrals, exact-delay identities and sealed trajectories."""
import unittest
import numpy as np
from scipy.integrate import quad
from test_constrained_delay_energy import geometry,histories
from test_forced_content_budget import state,sealed_tents
from constrained_delay_energy import content_energy,content_readout_bounds,wave_history
from periodic_content_certificate import (harmonic_interval_moments,periodic_reference,
    periodic_readout_certificate,periodic_readout_tube)


U=np.array([.001+.0002j,0.,-.0003j,0.,.0002])
F=np.array([.0004-.0001j,.0002j])


def quadrature_residual(a,r,t0):
    """Independent direct integrals of the actual-minus-periodic wave field."""
    g=a.geometry;t=g.tangent;phase=np.exp(1j*r.frequency*t0)
    x=a.physical_state-np.real(r.physical_phasor*phase);k=[];deviation=0.
    for c in g.components:
        ids=list(c.nodes);ell=float(t.C[ids]@x[ids]);pieces=[]
        for j in c.edges:
            h=a.histories[j];start=0.
            for duration,right,left in zip(h.durations,h.right,h.left):
                for index,value in ((2*j,right),(2*j+1,left)):
                    b=r.outgoing_phasor[index]*phase
                    fun=lambda s,b=b,value=value: value-np.real(b*np.exp(-1j*r.frequency*s))
                    integral=quad(fun,start,start+duration,epsabs=1e-14)[0]
                    ell+=integral/np.sqrt(t.Z[2*j]);pieces.append((fun,start,start+duration,t.Z[2*j]))
                start+=duration
        mean=ell/c.compliance;k.append(ell+c.volume_gradient@x[7:])
        deviation+=.5*float(t.C[ids]@((x[ids]-mean)**2))
        for fun,start,end,Z in pieces:
            offset=mean/(2*np.sqrt(Z))
            deviation+=quad(lambda s:(fun(s)-offset)**2,start,end,epsabs=1e-14)[0]
    k=np.asarray(k);rhs=sum((c.volume_gradient*k[i]/c.compliance for i,c in enumerate(g.components)),np.zeros(2))
    qe=np.linalg.solve(g.stiffness,rhs);dq=x[7:]-qe
    E=.5*float(x[5:7]@t.M@x[5:7])+.5*float(dq@g.stiffness@dq)+deviation
    return k,E


class PeriodicContentTests(unittest.TestCase):
    def test_01_reference_satisfies_exact_return_and_node_kinematics(self):
        g=geometry();r=periodic_reference(g,.7,U,F);t=g.tangent;out=r.outgoing_phasor
        incoming=np.empty_like(out)
        for j,tau in enumerate(t.delays):incoming[2*j:2*j+2]=np.exp(-1j*.7*tau)*out[2*j:2*j+2][::-1]
        y=t.transform@r.physical_phasor
        np.testing.assert_allclose(1j*.7*y,t.D@y+2*t.B@incoming+t.source_map@r.source_phasor,atol=8e-18)
        np.testing.assert_allclose(out,t.B.T@y-incoming,atol=8e-18)
        np.testing.assert_allclose(r.physical_phasor[5:7],1j*.7*r.physical_phasor[7:],atol=4e-18)

    def test_02_content_phasor_includes_line_compliance_and_source(self):
        for g in (geometry(),geometry(edges=((0,1),(2,3)),impedance=.5)):
            r=periodic_reference(g,.7,U,F)
            expected=[sum(U[list(c.nodes)])/(1j*.7) for c in g.components]
            np.testing.assert_allclose(r.content_phasor,expected,atol=4e-18)
            self.assertLess(r.relative_content_residual,1e-12)

    def test_03_interval_moments_match_independent_quadrature(self):
        for w,start,h in ((.7,.2,.3),(3.,1.,2.),(11.,0.,.7)):
            b=.7+.4j;mean,var=harmonic_interval_moments(b,w,start,h)
            fun=lambda s:float(np.real(b*np.exp(-1j*w*s)))
            qm=quad(fun,start,start+h,epsabs=1e-13)[0]/h
            qv=quad(lambda s:(fun(s)-qm)**2,start,start+h,epsabs=1e-13)[0]/h
            self.assertAlmostEqual(mean,qm,delta=2e-15);self.assertAlmostEqual(var,qv,delta=2e-15)

    def test_04_small_cosine_variance_is_not_cancelled_or_clipped(self):
        w=1.;h=2e-5;b=np.exp(1j*w*h/2)
        _,var=harmonic_interval_moments(b,w,0.,h)
        self.assertGreater(var,0.);self.assertAlmostEqual(var/((w*h/2)**4/45),1.,delta=2e-10)

    def test_05_small_sine_variance_retains_quadratic_order(self):
        w=1.;h=2e-5;b=1j*np.exp(1j*w*h/2)
        _,var=harmonic_interval_moments(b,w,0.,h)
        self.assertAlmostEqual(var/((w*h/2)**2/3),1.,delta=2e-10)

    def test_06_full_residual_content_energy_matches_independent_quadrature(self):
        g=geometry(edges=((0,1),(2,3)),impedance=.5);old=state(g)
        profiles=tuple(wave_history(g.tangent,j,tau*np.array([.1,.2,.3,.4]),
            .001*np.array([1.,-.2,.4,-1.])*(j+1),.001*np.array([.2,-.3,.7,.4]))
            for j,tau in enumerate(g.tangent.delays))
        x=old.physical_state;a=content_energy(g,x[:5],x[5:7],x[7:],profiles)
        r=periodic_reference(a.geometry,.7,U,F)
        c=periodic_readout_certificate(a,r,np.eye(9),'declared nodes',initial_time=1.7)
        k,E=quadrature_residual(a,r,1.7)
        np.testing.assert_allclose(c.residual_content,k,atol=4e-18)
        self.assertAlmostEqual(c.residual_excess_energy,E,delta=2e-19)

    def test_07_initial_state_and_every_occupied_history_remain_unchanged(self):
        a=state();x=a.physical_state.copy();old=[(z.right.copy(),z.left.copy()) for z in a.histories]
        r=periodic_reference(a.geometry,.7,U,F);c=periodic_readout_certificate(a,r,np.eye(9),'nodes')
        np.testing.assert_array_equal(a.physical_state,x)
        for z,(right,left) in zip(a.histories,old):
            np.testing.assert_array_equal(z.right,right);np.testing.assert_array_equal(z.left,left)
        for value in (c.residual_content,c.uniform_absolute_cap,r.physical_phasor):
            with self.assertRaises(ValueError):value.flat[0]=9.

    def test_08_phase_covariance_preserves_residual_energy_and_caps(self):
        a=state();t0=1.7;factor=np.exp(1j*.7*t0)
        r=periodic_reference(a.geometry,.7,U,F);shift=periodic_reference(a.geometry,.7,U*factor,F*factor)
        x=periodic_readout_certificate(a,r,np.eye(9),'nodes',initial_time=t0)
        y=periodic_readout_certificate(a,shift,np.eye(9),'nodes')
        np.testing.assert_allclose(x.uniform_absolute_cap,y.uniform_absolute_cap,atol=3e-17)
        self.assertAlmostEqual(x.residual_excess_energy,y.residual_excess_energy,delta=2e-19)

    def test_09_phase_tube_contains_actual_initial_readout(self):
        a=state();r=periodic_reference(a.geometry,.7,U,F)
        c=periodic_readout_certificate(a,r,np.eye(9),'nodes',initial_time=.9)
        tube=periodic_readout_tube(c,[.9,10.,1000.])
        self.assertTrue(np.all(a.physical_state>=tube.lower[0]-2e-17))
        self.assertTrue(np.all(a.physical_state<=tube.upper[0]+2e-17))
        self.assertTrue(np.all(np.abs(tube.center)+c.residual_radius<=c.uniform_absolute_cap+3e-17))

    def test_10_exact_sealed_off_resonant_trajectory_stays_in_uniform_cap(self):
        g=sealed_tents();a=state(g,zero=True);w=.7;w0=1/np.sqrt(24);A=.0001
        r=periodic_reference(g,w,np.zeros(5),[A,0.]);c=periodic_readout_certificate(a,r,np.eye(9),'nodes')
        times=np.linspace(0.,1000.,1001);d=A/(w0*w0-w*w)
        q=np.column_stack((d*(np.cos(w*times)-np.cos(w0*times)),np.zeros(len(times))))
        v=np.column_stack((d*(-w*np.sin(w*times)+w0*np.sin(w0*times)),np.zeros(len(times))))
        p=-q@g.tangent.G.T/g.tangent.C[None,:];actual=np.column_stack((p,v,q))
        tube=periodic_readout_tube(c,times)
        self.assertTrue(np.all(actual>=tube.lower-3e-17));self.assertTrue(np.all(actual<=tube.upper+3e-17))
        self.assertTrue(np.all(np.abs(actual)<=c.uniform_absolute_cap+3e-17))

    def test_11_closed_form_residual_energy_agrees_with_sealed_mode(self):
        g=sealed_tents();a=state(g,zero=True);w=.7;w0=1/np.sqrt(24);A=.0001
        r=periodic_reference(g,w,np.zeros(5),[A,0.]);c=periodic_readout_certificate(a,r,np.eye(9),'nodes')
        d=A/(w0*w0-w*w)
        self.assertAlmostEqual(c.residual_excess_energy,.5*w0*w0*d*d,delta=3e-23)
        self.assertAlmostEqual(c.uniform_absolute_cap[7],2*abs(d),delta=3e-18)

    def test_12_zero_drive_recovers_old_free_content_certificate(self):
        a=state();r=periodic_reference(a.geometry,.7,np.zeros(5),np.zeros(2))
        c=periodic_readout_certificate(a,r,np.eye(9),'nodes');old=content_readout_bounds(a,np.eye(9),'nodes')
        np.testing.assert_allclose(c.residual_content,a.content,atol=4e-18)
        np.testing.assert_allclose(c.residual_radius,old.radius,atol=2e-17)
        # Interval-wise analytic sums and the legacy vectorized dot differ by a few ulps.
        self.assertAlmostEqual(c.residual_excess_energy,a.excess_energy,delta=16*np.spacing(a.excess_energy))

    def test_13_zero_actual_initial_state_does_not_mean_zero_residual(self):
        a=state(zero=True);r=periodic_reference(a.geometry,.7,U,F)
        c=periodic_readout_certificate(a,r,np.eye(9),'nodes')
        np.testing.assert_array_equal(c.current_output,np.zeros(9))
        self.assertGreater(c.residual_excess_energy,0.)

    def test_14_dropping_reference_histories_changes_content_and_energy(self):
        a=state(zero=True);g=a.geometry;r=periodic_reference(g,.7,np.zeros(5),[.001,0.])
        c=periodic_readout_certificate(a,r,np.eye(9),'nodes')
        x=-np.real(r.physical_phasor)
        wrong=content_energy(g,x[:5],x[5:7],x[7:],histories(g))
        self.assertGreater(np.linalg.norm(wrong.content-c.residual_content),1e-6)
        self.assertGreater(abs(wrong.excess_energy-c.residual_excess_energy),1e-9)

    def test_15_residual_content_retains_original_class_and_reference_phase(self):
        a=state();r=periodic_reference(a.geometry,.7,U,F);t0=.9
        c=periodic_readout_certificate(a,r,np.eye(9),'nodes',initial_time=t0)
        expected=a.content-np.real(r.content_phasor*np.exp(1j*.7*t0))
        np.testing.assert_allclose(c.residual_content,expected,atol=4e-18)

    def test_16_bad_or_unnamed_readout_is_rejected(self):
        a=state();r=periodic_reference(a.geometry,.7,U,F)
        with self.assertRaises(ValueError):periodic_readout_certificate(a,r,np.eye(8),'nodes')
        with self.assertRaises(ValueError):periodic_readout_certificate(a,r,np.eye(9),'')

    def test_17_invalid_frequency_or_source_phasor_is_rejected(self):
        g=geometry()
        for w in (0.,-1.,np.nan,.7j,True):
            with self.assertRaises(ValueError):periodic_reference(g,w,U,F)
        with self.assertRaises(ValueError):periodic_reference(g,.7,[1.],F)
        with self.assertRaises(ValueError):periodic_reference(g,.7,U,[np.inf,0.])

    def test_18_positive_content_stiffness_is_required_not_just_unique_phasor(self):
        for g in (geometry(pressure=.15),geometry(pressure=0.)):
            with self.assertRaises(ValueError):periodic_reference(g,.7,U,F)

    def test_19_identical_looking_but_different_geometry_object_is_not_substituted(self):
        a=state();r=periodic_reference(geometry(),.7,U,F)
        with self.assertRaises(ValueError):periodic_readout_certificate(a,r,np.eye(9),'nodes')

    def test_20_past_times_or_nonfinite_phase_are_rejected(self):
        a=state();r=periodic_reference(a.geometry,.7,U,F);c=periodic_readout_certificate(a,r,np.eye(9),'nodes',initial_time=1.)
        with self.assertRaises(ValueError):periodic_readout_tube(c,[0.])
        with self.assertRaises(ValueError):periodic_readout_tube(c,[np.nan])
        with self.assertRaises(ValueError):periodic_readout_certificate(a,r,np.eye(9),'nodes',initial_time=np.inf)

    def test_21_singular_driven_or_compatible_frequency_not_given_a_false_bound(self):
        g=sealed_tents();w=1/np.sqrt(24)
        for f in ([.0001,0.],[0.,0.]):
            with self.assertRaisesRegex(ValueError,'resolved unique particular required'):
                periodic_reference(g,w,np.zeros(5),f)

    def test_22_stable_moment_formulas_join_at_switch_without_clipping(self):
        below=harmonic_interval_moments(.7+.4j,1.,0.,np.nextafter(.5,0.))
        above=harmonic_interval_moments(.7+.4j,1.,0.,.5)
        np.testing.assert_allclose(below,above,atol=3e-16,rtol=2e-13)

    def test_23_supplied_off_resonant_frequency_is_not_retuned(self):
        g=sealed_tents();w=.7;A=.0001;r=periodic_reference(g,w,np.zeros(5),[A,0.])
        self.assertEqual(r.frequency,w)
        self.assertAlmostEqual(r.physical_phasor[7].real,A/(1/24-w*w),delta=3e-18)

    def test_24_uniform_bound_does_not_claim_convergence_to_periodic_reference(self):
        w=.7;w0=1/np.sqrt(24);A=.0001;d=A/(w0*w0-w*w)
        natural_period_times=2*np.pi*np.array([1.,20.,100.])/w0
        actual=d*(np.cos(w*natural_period_times)-np.cos(w0*natural_period_times))
        particular=d*np.cos(w*natural_period_times)
        np.testing.assert_allclose(np.abs(actual-particular),abs(d),rtol=2e-14)


if __name__=='__main__':unittest.main(verbosity=2)
