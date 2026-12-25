"""Exact content/energy identities for declared profiles and local tangents."""
import unittest
import numpy as np
from scipy.linalg import block_diag,null_space
from pressure_volume_coupling import fan_interface_control,pressure_volume_coupling
from five_cavity_wave_network import FiveCavityWaveNetwork,CavityConnection
from prestressed_delay_network import prestressed_tangent,low_rate_tangent,positive_rate_stiffness
from constrained_delay_energy import (content_geometry,wave_history,content_energy,
    content_readout_bounds)


def geometry(pressure=.05,paths=True,edges=None,impedance=1.,second='strain'):
    base=fan_interface_control();x=base.mesh.vertices
    # Declared common dilation + biaxial affine strain; NOT actual SDF modes.
    phi=base.coupling.modes[0] if second=='tent' else x*np.array([1.,-1.,0.])
    model=pressure_volume_coupling(base.mesh,np.stack((x,phi)))
    pairs=tuple((i,i+1) for i in range(4)) if edges is None else tuple(edges)
    z=impedance;sample=pressure/(2*np.sqrt(z))
    connections=tuple(CavityConnection(a,b,z,4,(sample,)*4,(sample,)*4) for a,b in pairs) if paths else ()
    p=np.full(5,pressure)
    net=FiveCavityWaveNetwork(np.ones(5),np.eye(2),model.G,connections,.25,p,np.zeros(2),np.zeros(2))
    return content_geometry(prestressed_tangent(model,net,dead_force=-model.G.T@p))


def histories(g,right=0.,left=0.,bins=4):
    return tuple(wave_history(g.tangent,j,np.full(bins,tau/bins),
        np.full(bins,right),np.full(bins,left)) for j,tau in enumerate(g.tangent.delays))


def mean_histories(g,means,bins=4):
    out=[None]*len(g.tangent.edges)
    for a,c in enumerate(g.components):
        for j in c.edges:
            value=means[a]/(2*np.sqrt(g.tangent.Z[2*j]));tau=g.tangent.delays[j]
            out[j]=wave_history(g.tangent,j,np.full(bins,tau/bins),np.full(bins,value),np.full(bins,value))
    return tuple(out)


class ContentEnergyTests(unittest.TestCase):
    def test_01_components_include_both_wave_storage_and_node_compliance(self):
        g=geometry();self.assertEqual(len(g.components),1)
        self.assertAlmostEqual(g.components[0].compliance,9.)
        np.testing.assert_array_equal(g.stiffness,low_rate_tangent(g.tangent))

    def test_02_positive_restricted_energy_despite_indefinite_free_metric(self):
        g=geometry();self.assertEqual(g.status,'positive_on_content_class')
        expected=[25/72-np.sqrt(2)/8,np.sqrt(2)/24]
        np.testing.assert_allclose(np.diag(g.stiffness),expected,atol=2e-16)
        self.assertLess(np.linalg.eigvalsh(g.tangent.energy_metric)[0],0.)
        for s in (.05,.2,1.):self.assertGreater(np.linalg.eigvalsh(positive_rate_stiffness(g.tangent,s))[0],0.)

    def test_03_negative_restricted_energy_gets_no_readout_bound(self):
        g=geometry(pressure=.15);self.assertEqual(g.status,'negative_direction')
        a=content_energy(g,np.zeros(5),np.zeros(2),[.01,.02],histories(g))
        self.assertIsNone(a.excess_energy)
        with self.assertRaises(ValueError):content_readout_bounds(a,np.eye(9),'declared node states')

    def test_04_zero_eigenvalue_is_not_reported_as_coercivity(self):
        g=geometry(pressure=0.);self.assertEqual(g.status,'marginal_or_unresolved')
        a=content_energy(g,np.zeros(5),np.zeros(2),np.zeros(2),histories(g))
        with self.assertRaises(ValueError):content_readout_bounds(a,np.eye(9),'nodes')
        prior=geometry(pressure=.05,second='tent')
        self.assertEqual(prior.status,'marginal_or_unresolved')

    def test_05_invalid_history_partition_is_not_truncated_or_repaired(self):
        t=geometry().tangent
        for d in ([.1,.2],[0.,1.],[-.1,1.1],[np.nan,1.]):
            with self.assertRaises(ValueError):wave_history(t,0,d,np.zeros(len(d)),np.zeros(len(d)))
        with self.assertRaises(ValueError):wave_history(t,0,[.5,.5],[0.],[0.,0.])
        with self.assertRaises(ValueError):wave_history(t,True,[1.],[0.],[0.])

    def test_06_full_energy_completion_matches_independent_direct_sum(self):
        g=geometry();rng=np.random.default_rng(3306)
        h=tuple(wave_history(g.tangent,j,[.2,.3,.5],rng.normal(0,.01,3),rng.normal(0,.01,3)) for j in range(4))
        p=rng.normal(0,.01,5);v=rng.normal(0,.01,2);q=rng.normal(0,.01,2)
        a=content_energy(g,p,v,q,h)
        direct=.5*p@(g.tangent.C*p)+.5*v@g.tangent.M@v+.5*q@g.tangent.geometric_tangent@q
        direct+=sum(z.durations@(z.right*z.right+z.left*z.left) for z in h)
        self.assertAlmostEqual(a.direct_energy,direct,delta=2e-19)
        self.assertLess(abs(a.completion_residual),2e-18)

    def test_07_uniform_minimizer_has_no_deviation_energy(self):
        g=geometry();mean=.03;q=np.array([.02,-.01]);h=mean_histories(g,[mean])
        a=content_energy(g,np.full(5,mean),np.zeros(2),q,h)
        self.assertLess(a.deviation_energy,1e-32)
        self.assertAlmostEqual(a.content[0],9*mean+g.components[0].volume_gradient@q)
        self.assertAlmostEqual(a.direct_energy,.5*q@g.tangent.geometric_tangent@q+.5*9*mean*mean)

    def test_08_countergoing_zero_content_does_not_erase_wave_energy(self):
        g=geometry();a=content_energy(g,np.zeros(5),np.zeros(2),np.zeros(2),histories(g,.02,-.02))
        np.testing.assert_array_equal(a.content,[0.])
        self.assertAlmostEqual(a.direct_energy,4*2*.02**2)
        self.assertGreater(a.deviation_energy,0.)

    def test_09_zero_content_recovers_positive_completed_mechanical_form(self):
        g=geometry();q=np.array([.02,-.01]);c=g.components[0]
        mean=-(c.volume_gradient@q)/c.compliance
        a=content_energy(g,np.full(5,mean),[.003,-.002],q,mean_histories(g,[mean]))
        np.testing.assert_allclose(a.content,0.,atol=7e-18)
        expected=.5*q@g.stiffness@q+.5*np.sum(np.array([.003,-.002])**2)
        self.assertAlmostEqual(a.excess_energy,expected,delta=2e-19)

    def test_10_nonzero_content_center_is_an_equilibrium_not_a_reset(self):
        g=geometry();h=histories(g,.01,-.003);p=np.array([.01,.02,0.,-.01,.005]);q=[.03,-.01]
        a=content_energy(g,p,[.003,.002],q,h);xe=a.center_state
        np.testing.assert_allclose(g.tangent.G.T@xe[:5]-g.tangent.geometric_tangent@xe[7:],0.,atol=1e-17)
        means=[xe[c.nodes[0]] for c in g.components]
        center=content_energy(g,xe[:5],np.zeros(2),xe[7:],mean_histories(g,means))
        np.testing.assert_allclose(center.content,a.content,atol=2e-17)
        self.assertLess(center.excess_energy,1e-31)
        self.assertAlmostEqual(a.direct_energy-center.direct_energy,a.excess_energy,delta=2e-18)
        np.testing.assert_array_equal(a.physical_state[:5],p)

    def test_11_deviation_fields_have_exact_zero_component_content(self):
        g=geometry();a=content_energy(g,[.02,-.01,.03,0.,.01],[0.,0.],[.01,-.02],histories(g,.003,.007))
        for i,c in enumerate(g.components):
            mean=a.mean_pressures[i];res=np.sum(g.tangent.C[list(c.nodes)]*(a.physical_state[list(c.nodes)]-mean))
            for j in c.edges:
                h=a.histories[j];z=g.tangent.Z[2*j]
                res+=h.durations@(h.right+h.left-mean/np.sqrt(z))/np.sqrt(z)
            self.assertLess(abs(res),3e-17)

    def test_12_coordinate_and_mixed_readout_bounds_cover_actual_deviation(self):
        g=geometry();rng=np.random.default_rng(3312)
        for _ in range(20):
            a=content_energy(g,rng.normal(0,.02,5),rng.normal(0,.02,2),rng.normal(0,.02,2),histories(g,.01,-.003))
            R=rng.normal(size=(4,9));b=content_readout_bounds(a,R,'supplied mixed node readout')
            self.assertTrue(np.all(np.abs(b.current-b.center)<=b.radius+2e-16))

    def test_13_pure_coordinate_bound_can_be_saturated_in_energy_space(self):
        g=geometry();r=np.array([.3,-.7]);q=.001*np.linalg.solve(g.stiffness,r);c=g.components[0]
        mean=-(c.volume_gradient@q)/c.compliance
        a=content_energy(g,np.full(5,mean),np.zeros(2),q,mean_histories(g,[mean]))
        R=np.zeros((1,9));R[0,7:]=r;b=content_readout_bounds(a,R,'supplied displacement coordinate')
        self.assertAlmostEqual(abs(b.current[0]-b.center[0]),b.radius[0],delta=5e-18)

    def test_14_dual_bound_matches_independent_full_nullspace_calculation(self):
        g=geometry();h=histories(g,.01,-.003);a=content_energy(g,[.01]*5,[.002,-.003],[.03,.01],h)
        R=np.array([[1.,-.2,0.,.3,0.,.4,-.5,.6,-.7]])
        b=content_readout_bounds(a,R,'declared combined node output')
        blocks=[np.diag(g.tangent.C),g.tangent.M,g.tangent.geometric_tangent]
        for z in h:blocks.extend((np.diag(2*z.durations),np.diag(2*z.durations)))
        H=block_diag(*blocks);A=np.zeros((1,len(H)));A[0,:5]=g.tangent.C;A[0,7:9]=g.components[0].volume_gradient
        i=9
        for j,z in enumerate(h):
            for _ in range(2):A[0,i:i+len(z.durations)]=z.durations/np.sqrt(g.tangent.Z[2*j]);i+=len(z.durations)
        N=null_space(A);Hr=N.T@H@N
        self.assertGreater(np.linalg.eigvalsh(Hr)[0],0.)
        read=np.zeros((1,len(H)));read[:,:9]=R;dual=(read@N)@np.linalg.solve(Hr,(read@N).T)
        self.assertAlmostEqual(b.radius[0]**2/(2*a.excess_energy),dual[0,0],delta=2e-12)

    def test_15_readout_budget_and_name_are_not_assumed(self):
        g=geometry();a=content_energy(g,[.01]*5,[.02,0.],[.01,0.],histories(g))
        for v in (-1.,a.excess_energy/2,np.inf,True,1j):
            with self.assertRaises(ValueError):content_readout_bounds(a,np.eye(9),'nodes',energy_budget=v)
        with self.assertRaises(ValueError):content_readout_bounds(a,np.eye(9),'')
        with self.assertRaises(ValueError):content_readout_bounds(a,np.eye(7),'nodes')
        b=content_readout_bounds(a,np.eye(9),'nodes',energy_budget=4*a.excess_energy)
        default=content_readout_bounds(a,np.eye(9),'nodes')
        np.testing.assert_allclose(b.radius,2*default.radius,atol=2e-17)

    def test_16_partition_refinement_does_not_change_content_or_energy(self):
        g=geometry();a=content_energy(g,[.01]*5,[.002,0.],[.03,.01],histories(g,.01,-.02,bins=2))
        b=content_energy(g,[.01]*5,[.002,0.],[.03,.01],histories(g,.01,-.02,bins=8))
        np.testing.assert_allclose(a.content,b.content,atol=2e-17)
        self.assertAlmostEqual(a.excess_energy,b.excess_energy,delta=2e-18)

    def test_17_finite_L2_energy_does_not_bound_pointwise_wave_peaks(self):
        g=geometry();energies=[];peaks=[]
        for epsilon in (.01,.0001):
            h=list(histories(g));amp=1/np.sqrt(epsilon)
            h[0]=wave_history(g.tangent,0,[epsilon,1-epsilon],[amp,0.],[-amp,0.])
            a=content_energy(g,np.zeros(5),np.zeros(2),np.zeros(2),h)
            energies.append(a.excess_energy);peaks.append(amp)
            np.testing.assert_array_equal(a.content,[0.])
        self.assertAlmostEqual(energies[0],energies[1],places=14)
        self.assertEqual(peaks[1]/peaks[0],10.)

    def test_18_disconnected_components_and_nonunit_impedance_are_retained(self):
        g=geometry(edges=((0,1),(2,3)),impedance=.5)
        self.assertEqual(sorted(c.compliance for c in g.components),[1.,4.,4.])
        a=content_energy(g,[.01,.02,.03,.04,.05],[0.,0.],[.01,-.01],histories(g,.01,-.02))
        self.assertEqual(len(a.content),3);self.assertLess(abs(a.completion_residual),2e-18)
        b=content_readout_bounds(a,np.eye(9),'nodes')
        self.assertTrue(np.all(np.abs(b.current-b.center)<=b.radius+2e-16))

    def test_19_component_content_rate_matches_only_supplied_volume_source(self):
        g=geometry(edges=((0,1),(2,3)),impedance=.5);t=g.tangent
        x=np.array([.01,.02,-.01,.04,.02,.003,-.002,.01,.02]);y=t.transform@x
        arrivals=np.array([.003,-.002,.004,.001]);outgoing=t.B.T@y-arrivals
        u=np.array([.01,.02,.03,.04,.05]);f=np.array([.002,-.001])
        derivative=t.physical_map@(t.D@y+2*t.B@arrivals+t.source_map@np.concatenate((u,f)))
        for c in g.components:
            rate=t.C[list(c.nodes)]@derivative[list(c.nodes)]+c.volume_gradient@derivative[7:]
            for j in c.edges:rate+=np.sum(outgoing[2*j:2*j+2]-arrivals[2*j:2*j+2])/np.sqrt(t.Z[2*j])
            self.assertAlmostEqual(rate,np.sum(u[list(c.nodes)]),delta=2e-17)

    def test_20_zero_state_and_tiny_states_have_no_energy_floor(self):
        g=geometry();z=content_energy(g,np.zeros(5),np.zeros(2),np.zeros(2),histories(g))
        self.assertEqual(z.excess_energy,0.)
        np.testing.assert_array_equal(content_readout_bounds(z,np.eye(9),'nodes').radius,np.zeros(9))
        a=content_energy(g,np.full(5,1e-12),[2e-12,-1e-12],[3e-12,1e-12],histories(g,1e-12,-2e-12))
        self.assertGreater(a.excess_energy,0.);self.assertLess(abs(a.completion_residual),1e-37)

    def test_21_no_ports_reduces_to_individual_cell_contents(self):
        g=geometry(paths=False);self.assertEqual(len(g.components),5)
        a=content_energy(g,[.01]*5,[.001,-.002],[.02,.01],())
        np.testing.assert_allclose(a.content,g.tangent.C*a.physical_state[:5]+g.tangent.G@a.physical_state[7:],atol=2e-18)
        self.assertLess(a.deviation_energy,1e-32)
        b=content_readout_bounds(a,np.eye(9),'nodes');self.assertTrue(np.all(np.abs(b.current-b.center)<=b.radius+2e-17))

    def test_22_diagnostics_are_readonly_and_require_all_histories(self):
        g=geometry();h=histories(g,.01,-.003);before=h[0].right.copy()
        a=content_energy(g,[.01]*5,[.001,0.],[.02,.01],h)
        with self.assertRaises(ValueError):content_energy(g,[.01]*5,[.001,0.],[.02,.01],h[:-1])
        np.testing.assert_array_equal(h[0].right,before)
        for v in (g.stiffness,a.content,a.center_state,a.histories[0].right):
            with self.assertRaises(ValueError):v.flat[0]=9.


if __name__=='__main__':unittest.main(verbosity=2)
