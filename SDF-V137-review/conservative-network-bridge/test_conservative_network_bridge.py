"""Tests of a conditional scalar prototype, NOT physical SDF validation."""
import math
import unittest
import numpy as np
import conservative_network_bridge as b


class GraphTests(unittest.TestCase):
    edges = [(0, 1, 2.), (1, 2, 3.), (2, 3, 1.), (0, 3, .5)]

    def test_laplacian_constant_zero_mode(self):
        a, _ = b.graph_operator(4, self.edges)
        np.testing.assert_allclose(a @ np.ones(4), 0, atol=1e-15)

    def test_reciprocity(self):
        a, _ = b.graph_operator(4, self.edges)
        np.testing.assert_array_equal(a, a.T)

    def test_energy_matches_edge_definition(self):
        q, s, pins = np.array([.1, -.2, .5, .7]), np.array([1., 0, 2, 0]), np.array([0., 1, 0, 2])
        a, _ = b.graph_operator(4, self.edges, pins)
        direct = .5*sum(k*(q[i]-q[j])**2 for i,j,k in self.edges) + .5*np.sum(pins*q*q)-s@q
        self.assertAlmostEqual(b.energy(q,a,s), direct, places=14)

    def test_negative_or_zero_edge_rejected(self):
        for k in (0., -1., float('nan'), float('inf'), True):
            with self.subTest(k=k), self.assertRaises(ValueError):
                b.graph_operator(2, [(0,1,k)])

    def test_duplicate_edge_rejected(self):
        with self.assertRaises(ValueError):
            b.graph_operator(2, [(0,1,1.),(1,0,1.)])

    def test_disconnected_rejected(self):
        with self.assertRaises(ValueError):
            b.graph_operator(3, [(0,1,1.)])

    def test_bad_node_indices_rejected(self):
        for edge in ((0,0,1.), (0,2,1.), (False,1,1.), (.5,1,1.)):
            with self.subTest(edge=edge), self.assertRaises(ValueError):
                b.graph_operator(2, [edge])

    def test_bad_pinning_rejected(self):
        for pins in ([-1.,0], [0], [0.,float('nan')], [0.,1j]):
            with self.subTest(pins=pins), self.assertRaises(ValueError):
                b.graph_operator(2,[(0,1,1.)],pins)

    def test_closed_positive_source_incompatible(self):
        with self.assertRaisesRegex(ValueError, 'nonzero net source'):
            b.solve_graph(4,self.edges,[1.,0,0,0])

    def test_closed_balanced_source_mean_zero(self):
        q,a,s=b.solve_graph(4,self.edges,[1.,0,-1.,0])
        self.assertAlmostEqual(q.mean(),0.,places=15)
        np.testing.assert_allclose(a@q,s,atol=2e-15)

    def test_anchored_equilibrium(self):
        q,a,s=b.solve_graph(4,self.edges,[0.,1.,0,0],anchors=(0,))
        self.assertEqual(q[0],0.)
        np.testing.assert_allclose((a@q-s)[1:],0,atol=2e-15)
        self.assertTrue(np.all(q[1:]>0))

    def test_local_pinning_allows_nonzero_total_source(self):
        q,a,s=b.solve_graph(4,self.edges,[1.,0,0,0],pinning=[.2]*4)
        np.testing.assert_allclose(a@q,s,atol=2e-15)
        self.assertTrue(np.all(q>0))
        self.assertAlmostEqual(.2*q.sum(),s.sum(),places=13)

    def test_unpinned_balanced_energy_shift_invariant(self):
        q,a,s=b.solve_graph(4,self.edges,[1.,0,-1.,0])
        self.assertAlmostEqual(b.energy(q,a,s),b.energy(q+2.,a,s),places=13)

    def test_pinning_breaks_shift_invariance(self):
        a,_=b.graph_operator(4,self.edges,[.3]*4)
        self.assertGreater(b.energy(np.ones(4),a,np.zeros(4)),0.)

    def test_equilibrium_is_minimum_on_free_nodes(self):
        q,a,s=b.solve_graph(4,self.edges,[0.,1.,0,0],anchors=(0,))
        rng=np.random.default_rng(12)
        for _ in range(20):
            d=rng.normal(size=4);d[0]=0
            self.assertGreater(b.energy(q+d,a,s),b.energy(q,a,s))

    def test_eliminated_energy_identity(self):
        q,a,s=b.solve_graph(4,self.edges,[0.,1.,0,0],anchors=(0,))
        self.assertAlmostEqual(b.energy(q,a,s),-.5*s@q,places=14)

    def test_interaction_subtracts_self_energies(self):
        sa,sb=np.array([0.,1.,0,0]),np.array([0.,0,0,2.])
        qa,a,_=b.solve_graph(4,self.edges,sa,anchors=(0,))
        qb,_,_=b.solve_graph(4,self.edges,sb,anchors=(0,))
        q,_,_=b.solve_graph(4,self.edges,sa+sb,anchors=(0,))
        interaction=b.energy(q,a,sa+sb)-b.energy(qa,a,sa)-b.energy(qb,a,sb)
        self.assertAlmostEqual(interaction,-sa@qb,places=14)
        self.assertLess(interaction,0.)

    def test_bad_sources_or_anchors(self):
        for sources,anchors in (([1.,0,0,0],(0,)),([0.,1,0,0],(0,0)),([0.,1,0,0],(5,)),([0.,1],(0,)),([0.,1j,0,0],(0,))):
            with self.subTest(sources=sources,anchors=anchors), self.assertRaises(ValueError):
                b.solve_graph(4,self.edges,sources,anchors=anchors)


class CubicTests(unittest.TestCase):
    def test_dst_residual(self):
        for pin in (0.,.04):
            q=b.cubic_green(17,pinning=pin)
            rhs=np.zeros_like(q);rhs[8,8,8]=1
            self.assertLess(np.linalg.norm((b.cubic_apply(q,pinning=pin)-rhs).ravel()),5e-14)

    def test_reflection_and_axis_symmetry(self):
        q=b.cubic_green(17)
        np.testing.assert_allclose(q,q[::-1],atol=2e-16)
        np.testing.assert_allclose(q,q.transpose(1,0,2),atol=2e-16)

    def test_manufactured_sine_eigenmode(self):
        n=9
        x=np.sin(np.pi*np.arange(1,n+1)/(n+1))
        q=x[:,None,None]*x[None,:,None]*x[None,None,:]
        eigen=12*np.sin(np.pi/(2*(n+1)))**2+.2
        np.testing.assert_allclose(b.cubic_apply(q,pinning=.2),eigen*q,atol=3e-15)

    def test_boundary_flux_equals_net_source(self):
        q=b.cubic_green(17)
        flux=sum(q.take(0,axis=i).sum()+q.take(-1,axis=i).sum() for i in range(3))
        self.assertAlmostEqual(float(flux),1.,places=13)

    def test_force_is_inward_on_sampled_axis(self):
        for pin in (0.,.04):
            q=b.cubic_green(33,pinning=pin)
            for r in (2,4,8,12):
                self.assertLess(b.axis_force(q,r),0.)

    def test_probe_mass_cancels_in_acceleration(self):
        q=b.cubic_green(17)
        self.assertAlmostEqual(b.axis_force(q,4,probe_mass=7.)/7.,b.axis_force(q,4),places=15)

    def test_fixed_physical_domain_refinement_reduces_force_error(self):
        # Boundary +/-16, observation r=4; actual h refinement, not domain growth.
        ref=b.continuum_force(4)
        coarse=b.axis_force(b.cubic_green(31),4)
        fine=b.axis_force(b.cubic_green(63),8)/.5**2
        self.assertLess(abs(fine/ref-1),abs(coarse/ref-1))

    def test_side_and_memory_guards(self):
        for n in (8,10,99,True,17.5):
            with self.subTest(n=n), self.assertRaises(ValueError):
                b.cubic_green(n)

    def test_radius_guards(self):
        q=b.cubic_green(9)
        for r in (0,4,True,1.5):
            with self.subTest(r=r), self.assertRaises(ValueError):
                b.axis_force(q,r)


class ContinuumTests(unittest.TestCase):
    def test_unscreened_inverse_square(self):
        self.assertAlmostEqual(b.continuum_force(4)/b.continuum_force(2),.25,places=15)

    def test_force_is_negative_derivative_of_potential(self):
        for pin in (0.,.04):
            r,h=3.,1e-5
            potential=lambda x:-math.exp(-math.sqrt(pin)*x)/(4*math.pi*x)
            numerical=-(potential(r+h)-potential(r-h))/(2*h)
            self.assertAlmostEqual(numerical/b.continuum_force(r,pinning=pin),1.,places=9)

    def test_screening_factor(self):
        r,xi=8.,5.
        ratio=b.continuum_force(r,pinning=.04)/b.continuum_force(r)
        self.assertAlmostEqual(ratio,math.exp(-r/xi)*(1+r/xi),places=15)
        self.assertLess(ratio,1.)

    def test_zero_pinning_limit(self):
        self.assertAlmostEqual(b.continuum_force(4,pinning=1e-16)/b.continuum_force(4),1.,places=13)

    def test_coupling_nonuniversality_is_not_hidden(self):
        aa=b.continuum_force(3,probe_coupling=1.,probe_mass=2.)/2.
        ab=b.continuum_force(3,probe_coupling=1.02,probe_mass=5.)/5.
        eta=2*abs(aa-ab)/(abs(aa)+abs(ab))
        self.assertAlmostEqual(eta,2*.02/2.02,places=14)
        self.assertGreater(eta,0.)

    def test_opposite_sign_couplings_reverse_force(self):
        self.assertGreater(b.continuum_force(3,probe_coupling=-1.),0.)

    def test_invalid_parameters(self):
        for kwargs in ({'radius':0},{'radius':1,'stiffness':-1},{'radius':1,'pinning':-1},{'radius':1,'probe_mass':0},{'radius':float('nan')}):
            with self.subTest(kwargs=kwargs),self.assertRaises(ValueError):
                b.continuum_force(**kwargs)

    def test_dispersion_gap(self):
        self.assertEqual(b.dispersion([0,0,0]),0.)
        self.assertAlmostEqual(b.dispersion([0,0,0],pinning=.04),.2,places=15)

    def test_dispersion_long_wavelength_limit(self):
        p=np.array([1.,2.,3.])*1e-6
        expected=np.linalg.norm(p)*math.sqrt(2./3.)
        self.assertAlmostEqual(b.dispersion(p,stiffness=2,inertia=3)/expected,1.,places=11)

    def test_finite_wavelength_cubic_anisotropy(self):
        self.assertGreater(b.dispersion([1/math.sqrt(2),1/math.sqrt(2),0]),b.dispersion([1,0,0]))


if __name__=='__main__':
    unittest.main()
