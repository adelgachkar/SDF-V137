"""Connected delay/prestress controls, not actual SDF topology or stability."""
from copy import deepcopy
from collections import deque
import unittest
import numpy as np
from pressure_volume_coupling import fan_interface_control,pressure_volume_coupling
from finite_volume_exchange import coupling_at
from sealed_pressure_stability import sealed_reference,sealed_response,sealed_linear_modes
from five_cavity_wave_network import FiveCavityWaveNetwork,CavityConnection
from delayed_resonance_diagnostic import diagnose_harmonic_response
from prestressed_delay_network import (prestressed_tangent,exponential_operator,
    prestressed_harmonic_branch,low_rate_tangent,positive_rate_stiffness,
    bracketed_growth_candidate,_rate_fluid)


def reference(paths=True,steps=4,pressure=.15,edges=None,dt=.25):
    base=fan_interface_control()
    model=pressure_volume_coupling(base.mesh,np.stack((base.mesh.vertices,base.coupling.modes[0])))
    p=np.full(5,pressure) if np.isscalar(pressure) else np.asarray(pressure,dtype=float)
    pairs=tuple((i,i+1) for i in range(4)) if edges is None else edges
    connections=tuple(CavityConnection(a,b,1.,steps,
        tuple([p[a]/2]*steps),tuple([p[b]/2]*steps)) for a,b in pairs) if paths else ()
    net=FiveCavityWaveNetwork(np.ones(5),np.eye(2),model.G,connections,dt,p,np.zeros(2),np.zeros(2))
    force=-model.G.T@p
    return model,net,force


def tangent(**kwargs):
    model,net,f=reference(**kwargs)
    return prestressed_tangent(model,net,dead_force=f)


class PrestressedDelayTests(unittest.TestCase):
    def test_01_unbalanced_or_moving_background_is_rejected(self):
        m,n,f=reference()
        with self.assertRaises(ValueError):prestressed_tangent(m,n)
        n.v[0]=.001
        with self.assertRaises(ValueError):prestressed_tangent(m,n,dead_force=f)

    def test_02_nonzero_stationary_wave_energy_is_retained(self):
        m,n,f=reference();r=prestressed_tangent(m,n,dead_force=f)
        self.assertGreater(r.background_wave_energy,0.)
        self.assertAlmostEqual(r.background_wave_energy,.045,places=16)
        self.assertAlmostEqual(r.background_wave_energy,n.wave_energy,places=16)
        np.testing.assert_array_equal(r.delays,np.ones(4))

    def test_03_nonstationary_occupied_sample_is_not_reset(self):
        m,n,f=reference();n.lines[0].right[1]+=.01;before=list(n.lines[0].right)
        with self.assertRaises(ValueError):prestressed_tangent(m,n,dead_force=f)
        self.assertEqual(list(n.lines[0].right),before)
        n.lines[0].right=deque([.075])
        with self.assertRaises(ValueError):prestressed_tangent(m,n,dead_force=f)

    def test_04_pressure_mismatch_cannot_be_hidden_as_stationary_flow(self):
        m,n,f=reference();n.p[1]+=.01;f=-m.G.T@n.p
        with self.assertRaises(ValueError):prestressed_tangent(m,n,dead_force=f)

    def test_05_incremental_storage_metric_has_correct_port_power_identity(self):
        r=tangent();J=r.energy_metric;D=r.D;B=r.B
        np.testing.assert_allclose(J@D+D.T@J,-2*B@B.T,atol=3e-16)
        self.assertLess(np.linalg.eigvalsh(J)[0],0.)
        self.assertEqual(D.shape,(9,9))

    def test_06_mechanical_tangent_matches_independent_force_derivative(self):
        m,n,f=reference();r=prestressed_tangent(m,n,dead_force=f)
        dp=np.array([.1,-.2,.05,0.,.07]);dq=np.array([.3,-.2]);h=1e-5
        force=lambda s:coupling_at(m,s*dq).G.T@(n.p+s*dp)+f
        derivative=(force(h)-force(-h))/(2*h)
        expected=r.G.T@dp-r.geometric_tangent@dq
        np.testing.assert_allclose(derivative,expected,atol=3e-11)
        physical=r.physical_map@r.D@r.transform
        np.testing.assert_allclose(physical[5:7,7:],-r.geometric_tangent,atol=2e-16)

    def test_07_no_ports_recovers_sealed_stage31_tangent(self):
        m,n,f=reference(paths=False);r=prestressed_tangent(m,n,dead_force=f)
        sealed=sealed_response(sealed_reference(m,n.q,n.p,n.C,dead_force=f),n.q)
        np.testing.assert_allclose(low_rate_tangent(r),sealed.total_tangent,atol=2e-16)
        np.testing.assert_allclose(positive_rate_stiffness(r,.4),sealed.total_tangent+.16*np.eye(2),atol=2e-16)

    def test_08_line_compression_storage_changes_low_rate_tangent(self):
        r=tangent();g=np.sum(r.G,axis=0)
        expected=r.geometric_tangent+np.outer(g,g)/9.
        np.testing.assert_allclose(low_rate_tangent(r),expected,atol=2e-16)
        self.assertLess(np.linalg.eigvalsh(expected)[0],-.18)
        self.assertAlmostEqual(expected[0,0],25/72-3*np.sqrt(2)/8,places=14)

    def test_09_positive_rate_stiffness_converges_to_component_limit(self):
        r=tangent();limit=low_rate_tangent(r)
        a=np.linalg.norm(positive_rate_stiffness(r,.02)-limit)
        b=np.linalg.norm(positive_rate_stiffness(r,.01)-limit)
        self.assertLess(b/a,.26)
        self.assertLess(b,.001)

    def test_10_pressure_schur_complement_matches_full_delay_operator(self):
        r=tangent();s=.4;q=np.array([.3,-.2]);p=-s*np.linalg.solve(_rate_fluid(r,s),r.G@q)
        x=np.concatenate((p,s*q,q));y=r.transform@x;F,R=exponential_operator(r,s)
        w=np.linalg.solve(np.eye(len(r.Z))+R,R@r.B.T@y)
        residual=F@np.concatenate((y,w))
        np.testing.assert_allclose(residual[:5],0.,atol=2e-16)
        np.testing.assert_allclose(residual[7:],0.,atol=2e-16)
        np.testing.assert_allclose(residual[5:7],positive_rate_stiffness(r,s)@q,atol=2e-16)

    def test_11_bracketed_growing_candidate_has_small_full_operator_residual(self):
        r=tangent();mode=bracketed_growth_candidate(r,.05,1.)
        self.assertGreater(mode.rate,0.)
        self.assertLess(mode.relative_operator_residual,2e-14)
        np.testing.assert_allclose(mode.physical_state[5:7],mode.rate*mode.physical_state[7:],atol=1e-16)

    def test_12_sealed_stable_does_not_establish_connected_stability(self):
        m,n,f=reference();ref=sealed_reference(m,n.q,n.p,n.C,dead_force=f)
        sealed=sealed_linear_modes(ref,n.q,n.M)
        self.assertEqual(sealed.classification,'strict_local_minimum')
        self.assertGreater(sealed.eigenvalues[0],.04)
        connected=prestressed_tangent(m,n,dead_force=f)
        self.assertGreater(bracketed_growth_candidate(connected,.05,1.).rate,0.)

    def test_13_supplied_delay_changes_growth_without_any_fitted_damping(self):
        a=tangent(steps=4);b=tangent(steps=2)
        x=bracketed_growth_candidate(a,.05,1.);y=bracketed_growth_candidate(b,.05,1.)
        self.assertGreater(abs(x.rate-y.rate),.01)
        self.assertGreater(np.linalg.norm(low_rate_tangent(a)-low_rate_tangent(b)),.05)

    def test_14_harmonic_return_is_exact_physical_one_way_delay(self):
        r=tangent();branch=prestressed_harmonic_branch(r,.7)
        self.assertAlmostEqual(branch.returning[0,1],np.exp(-.7j))
        self.assertNotAlmostEqual(branch.returning[0,1],np.exp(-2.8j))
        np.testing.assert_array_equal(branch.physical_map,r.physical_map)
        same_delay=tangent(steps=8,dt=.125)
        np.testing.assert_array_equal(branch.matrix,prestressed_harmonic_branch(same_delay,.7).matrix)
        self.assertAlmostEqual(r.background_wave_energy,same_delay.background_wave_energy,places=16)

    def test_15_existing_forcing_readout_diagnostic_works_on_local_tangent(self):
        r=tangent();branch=prestressed_harmonic_branch(r,.7);readout=np.zeros((1,9));readout[0,0]=1.
        d=diagnose_harmonic_response(branch,[.02,0.,0.,0.,0.],[.01,-.02],
            observable=readout,observable_name='declared cavity pressure, not stress')
        self.assertEqual(d.status,'unique_harmonic_response')
        self.assertLess(abs(d.harmonic_power_balance_residual),2e-17)
        self.assertEqual(d.particular_observable.shape,(1,))

    def test_16_unitary_frequency_scattering_does_not_exclude_growing_roots(self):
        r=tangent();S=prestressed_harmonic_branch(r,.7).node_scattering()
        np.testing.assert_allclose(S.conj().T@S,np.eye(len(r.Z)),atol=1e-14)
        self.assertGreater(bracketed_growth_candidate(r,.05,1.).rate,0.)

    def test_17_zero_prestress_recovers_original_seven_state_node_block(self):
        m,n,f=reference(pressure=0.);r=prestressed_tangent(m,n,dead_force=f)
        R=r.transform[:7,:7];expected=R@np.linalg.solve(n.H,n.A)@np.linalg.inv(R)
        np.testing.assert_allclose(r.D[:7,:7],expected,atol=2e-16)
        np.testing.assert_array_equal(r.D[:7,7:],np.zeros((7,2)))

    def test_18_cached_G_is_not_mistaken_for_current_geometry(self):
        m,n,f=reference();a=prestressed_tangent(m,n,dead_force=f);n.G*=10
        b=prestressed_tangent(m,n,dead_force=f)
        np.testing.assert_array_equal(a.D,b.D)
        np.testing.assert_array_equal(b.G,coupling_at(m,n.q).G)

    def test_19_success_does_not_mutate_baseline_or_histories(self):
        m,n,f=reference();before=deepcopy(n);prestressed_tangent(m,n,dead_force=f)
        for key in ('p','v','q','G','A'):np.testing.assert_array_equal(getattr(n,key),getattr(before,key))
        for a,b in zip(n.lines,before.lines):self.assertEqual(a.right,b.right);self.assertEqual(a.left,b.left)

    def test_20_bad_rate_bracket_is_not_reported_as_stability(self):
        r=tangent()
        with self.assertRaises(ValueError):bracketed_growth_candidate(r,.8,1.)
        with self.assertRaises(ValueError):bracketed_growth_candidate(r,1.,.1)
        for v in (0.,-.1,True,1j,np.inf):
            with self.assertRaises(ValueError):positive_rate_stiffness(r,v)
            with self.assertRaises(ValueError):prestressed_harmonic_branch(r,v)

    def test_21_bad_input_or_equilibrium_tolerance_is_rejected(self):
        m,n,f=reference()
        for v in (-1.,True,1j,np.inf):
            with self.assertRaises(ValueError):prestressed_tangent(m,n,dead_force=f,equilibrium_tolerance=v)
        n.C[0]=-1.
        with self.assertRaises(ValueError):prestressed_tangent(m,n,dead_force=f)

    def test_22_growing_mode_has_zero_indefinite_incremental_total_not_erased_waves(self):
        r=tangent();mode=bracketed_growth_candidate(r,.05,1.);y=mode.full_state[:9];w=mode.full_state[9:]
        b=r.B.T@y-w;wave=0.
        for j,tau in enumerate(r.delays):
            wave+=float(np.sum(np.abs(b[2*j:2*j+2])**2))*(-np.expm1(-2*mode.rate*tau))/(2*mode.rate)
        node=.5*float(np.vdot(y,r.energy_metric@y).real)
        self.assertGreater(wave,0.);self.assertLess(node,0.)
        self.assertLess(abs(node+wave),3e-14)

    def test_23_disconnected_components_keep_separate_conserved_contents(self):
        r=tangent(pressure=[.1,.1,.2,.2,.3],edges=((0,1),(2,3)))
        expected=r.geometric_tangent.copy()
        for nodes,c in (([0,1],3.),([2,3],3.),([4],1.)):
            g=np.sum(r.G[nodes],axis=0);expected+=np.outer(g,g)/c
        np.testing.assert_allclose(low_rate_tangent(r),expected,atol=2e-16)

    def test_24_tangent_and_modal_readouts_are_readonly(self):
        r=tangent();mode=bracketed_growth_candidate(r,.05,1.)
        for a in (r.D,r.G,r.energy_metric,r.delays,mode.full_state,mode.physical_state):
            with self.assertRaises(ValueError):a.flat[0]=4.


if __name__=='__main__':unittest.main(verbosity=2)
