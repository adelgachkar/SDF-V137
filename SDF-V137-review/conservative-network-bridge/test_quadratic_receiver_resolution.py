"""24 checks for the P2 formulation, structural invariants and fixed-node matrix."""
import unittest
from unittest.mock import patch
import numpy as np
from scipy.linalg import cholesky
import quadratic_receiver_resolution as m


class QuadraticReceiverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model=m.build_quadratic_bridge(8,8,4)
        cls.cached=None

    @classmethod
    def studies(cls):
        if cls.cached is None:cls.cached=[m.study(2),m.study(3)]
        return cls.cached

    def test_01_nodal_lagrange_basis_and_partition_unity(self):
        values,gradient=m.shape_functions(np.array([0.,.5,1.]))
        np.testing.assert_array_equal(values,np.eye(3))
        x=np.linspace(0.,1.,41);values,gradient=m.shape_functions(x)
        np.testing.assert_allclose(values.sum(axis=1),1.,atol=5e-16)
        np.testing.assert_allclose(gradient.sum(axis=1),0.,atol=5e-16)
        for bad in ([np.nan],[-.01],[1.01],[[.5]]):
            with self.assertRaises(ValueError):m.shape_functions(bad)

    def test_02_exact_quadratic_field_and_linear_derivative_reproduction(self):
        line=self.model['lines'][0];x=line['nodes'];u=line['u']
        for power in range(3):
            np.testing.assert_allclose(line['basis']@x**power,u**power,atol=5e-16)
            expected=np.zeros_like(u) if power==0 else power*u**(power-1)
            np.testing.assert_allclose(line['gradient']@x**power,expected,atol=1e-14)
        self.assertEqual((line['elements'],line['node_count'],line['n']),(8,17,16))
        np.testing.assert_array_equal(line['connectivity'][0],[0,1,2])
        np.testing.assert_array_equal(line['connectivity'][-1],[14,15,16])

    def test_03_exact_consistent_mass_not_lumped(self):
        line=self.model['lines'][0];ne=line['elements'];expected=np.zeros((2*ne+1,2*ne+1))
        local=np.array([[4,2,-1],[2,16,2],[-1,2,4]],dtype=float)/(30*ne)
        factor=line['density']*line['J'][0]/line['area']**2
        for ids in line['connectivity']:expected[np.ix_(ids,ids)]+=factor*local
        np.testing.assert_allclose(line['M'][1:,1:],expected,rtol=3e-14,atol=1e-14)
        self.assertLess(expected[0,2],0.)

    def test_04_exact_stiffness_integral_and_boundary_content(self):
        line=self.model['lines'][0];ne=line['elements'];expected=np.zeros((2*ne+1,2*ne+1))
        local=ne*np.array([[7,-8,1],[-8,16,-8],[1,-8,7]],dtype=float)/3
        for ids in line['connectivity']:expected[np.ix_(ids,ids)]+=line['bulk_modulus']/line['J'][0]*local
        np.testing.assert_allclose(line['K'][1:,1:],expected,rtol=3e-14,atol=1e-11)
        boundary=np.zeros(2*ne+1);boundary[0]=-1.;boundary[-1]=1.
        np.testing.assert_allclose(line['weights']@line['gradient'],boundary,atol=2e-15)

    def test_05_raw_symmetry_checked_before_roundoff_symmetrization(self):
        for matrix in ('M','K'):
            self.assertLess(self.model['raw_symmetry'][matrix]['relative'],128*np.finfo(float).eps)
            for line in self.model['lines']:
                self.assertLess(line['raw_symmetry'][matrix]['relative'],128*np.finfo(float).eps)
        with self.assertRaisesRegex(RuntimeError,'asymmetric'):
            m._symmetric(np.array([[1.,.1],[.2,1.]]))

    def test_06_mass_positive_and_stiffness_has_only_known_circulation_kernel(self):
        model=self.model;cholesky(model['M'],lower=True)
        for line in model['lines']:cholesky(line['M'],lower=True)
        loops=model['loop_basis'];self.assertEqual(np.linalg.matrix_rank(loops),7)
        np.testing.assert_allclose(model['K']@loops,0.,atol=2e-10)
        _,lam,modes=m.bridge._spectral(model,False)
        self.assertEqual(np.sum(lam==0),7);self.assertEqual(np.sum(lam>0),32)
        np.testing.assert_allclose(modes.T@model['M']@modes,np.eye(model['size']),atol=2e-12)

    def test_07_volume_geometry_and_reynolds_identity_unchanged(self):
        for degree in (2,3):
            model=m.build_quadratic_bridge(8,8,4,degree=degree,closure_fraction=.03)
            budget=m.volume.volume_budget(degree=degree,closure_fraction=.03,quadrature_order=32)
            for e,line in enumerate(model['lines']):
                self.assertAlmostEqual(line['volume'],budget['receiver_volumes'][e],places=14)
                self.assertAlmostEqual(line['volume_derivative'],budget['receiver_volume_derivatives'][e],places=14)
            self.assertAlmostEqual(model['gap_wall_flux'],-budget['gap_volume_derivative'],places=14)
            self.assertLess(abs(budget['reynolds_residual']),1e-14)

    def test_08_unit_port_volumes_and_discrete_content_exact(self):
        model=self.model;np_=model['n']
        for e,line in enumerate(model['lines']):
            np.testing.assert_allclose(line['weights']@model['inlet_basis'][e],np.ones(np_),atol=2e-15)
            np.testing.assert_allclose(line['weights']@model['strains'][e],model['content_vectors'][e],atol=3e-15)
        expected=np.zeros(model['size']);expected[0]=-model['net_compression_area']
        np.testing.assert_allclose(sum(model['content_vectors']),expected,atol=2e-15)
        np.testing.assert_allclose(model['injection_map'].sum(axis=0),-expected*model['gap_wall_flux']/model['net_compression_area'],atol=2e-15)

    def test_09_pressure_flux_duality_at_arbitrary_state(self):
        model=self.model;rng=np.random.default_rng(9);q=rng.normal(size=model['size'])*1e-6
        v=rng.normal(size=model['size'])*1e-7;p0=(2e-5,-3e-5)
        fields=m.bridge.fields(model,q,v,p0);flows=fields['relative_injection_rates'];np_=model['n']
        for e,line in enumerate(model['lines']):
            values=fields['receivers'][e];injection=model['inlet_basis'][e]@flows[e*np_:(e+1)*np_]
            direct=float(line['weights']@(values['pressure']*injection))
            dual=float(values['port_pressures']@flows[e*np_:(e+1)*np_])
            self.assertAlmostEqual(direct,dual,places=20)

    def test_10_potential_gradient_matches_independent_pressure_energy(self):
        from math import fsum
        # Compare the FULL independently differentiated pressure-energy gradient.
        # The old random scalar direction was nearly orthogonal to the gradient:
        # subtracting two energies amplified roundoff by about 3716 on the fixture.
        # Keep 1e-13; use a well-conditioned direction for the exact quadratic
        # central-energy identity, rather than relaxing its acceptance threshold.
        for model in (self.model,m.build_quadratic_bridge(8,8,4,degree=3)):
            with self.subTest(degree=model['degree']):
                rng=np.random.default_rng(10)
                q=rng.normal(size=model['size'])*1e-6
                trial=rng.normal(size=model['size'])*1e-7
                v=np.zeros(model['size']);p0=(1e-5,-2e-5)
                fields=m.bridge.fields(model,q,v,p0)
                parts=[-(line['weights']*receiver['pressure'])[:,None]*strain
                       for line,strain,receiver in zip(model['lines'],model['strains'],fields['receivers'])]
                gradient=np.array([fsum([model['solid_stiffness']*q[0] if i==0 else 0.]+
                    [float(x) for part in parts for x in part[:,i]]) for i in range(model['size'])])
                matrix_gradient=model['K']@q-m.bridge.load(model,p0)
                scale=float(np.max(abs(matrix_gradient)))
                self.assertGreater(scale,0.)
                self.assertLess(float(np.max(abs(gradient-matrix_gradient))),1e-13*scale)
                self.assertGreater(float(np.linalg.norm(gradient)),0.)
                dq=np.linalg.norm(trial)*gradient/np.linalg.norm(gradient)
                delta=m.bridge.energy(model,q+dq,v,p0)-m.bridge.energy(model,q-dq,v,p0)
                expected=2*fsum(map(float,dq*matrix_gradient))
                self.assertLess(abs(delta-expected),1e-13*max(abs(expected),1e-20))

    def test_11_true_nested_P1_element_space_embeds_in_P2(self):
        fine=self.model;coarse=m.refined.build_refined_receiver(8,8,4)
        t=m.linear_prolongation(fine,coarse)
        for name in ('M','K','M_gap'):
            np.testing.assert_allclose(t.T@fine[name]@t,coarse[name],rtol=2e-12,atol=3e-10)
        for e in range(2):
            np.testing.assert_allclose(fine['strains'][e]@t,coarse['strains'][e],atol=2e-14)
            np.testing.assert_allclose(t.T@fine['content_vectors'][e],coarse['content_vectors'][e],atol=2e-15)
        np.testing.assert_allclose(fine['injection_map']@t,coarse['injection_map'],atol=1e-15)
        np.testing.assert_allclose(fine['gap_loading']@t,coarse['gap_loading'],atol=1e-15)

    def test_12_same_nodes_do_not_imply_nested_P1_64_P2_32_spaces(self):
        fine=self.model;same_nodes=m.refined.build_refined_receiver(8,16,4)
        self.assertEqual(fine['size'],same_nodes['size'])
        np.testing.assert_array_equal(fine['lines'][0]['nodes'],same_nodes['lines'][0]['nodes'])
        with self.assertRaisesRegex(ValueError,'knots must align'):m.linear_prolongation(fine,same_nodes)
        self.assertGreater(np.linalg.norm(fine['M']-same_nodes['M']),1e-3)

    def test_13_static_u2_known_continuum_minimum_is_reproduced(self):
        model=m.build_quadratic_bridge(8,8,4,degree=2);s=m.reference.static_shape(model)
        self.assertLess(abs(s['stiffness_relative_error']),2e-12)
        self.assertLess(s['pressure_nonuniformity_energy_twice'],1e-18)
        rng=np.random.default_rng(13);q=rng.normal(size=model['size'])*1e-6;v=rng.normal(size=model['size'])*1e-7
        split=m.reference.energy_split(model,q,v)
        self.assertLess(abs(split['reconstruction_residual']),1e-12*split['total'])
        self.assertLess(abs(split['content_residual']),1e-18)

    def test_14_static_u3_observed_fourth_order_not_assumed_exact(self):
        errors=[]
        for elements in (4,8,16):
            model=m.build_quadratic_bridge(8,elements,4,degree=3)
            errors.append(m.reference.static_shape(model)['stiffness_relative_error'])
        self.assertTrue(all(x>0 for x in errors))
        for coarse,fine in zip(errors[:-1],errors[1:]):
            self.assertGreater(np.log2(coarse/fine),3.9)
            self.assertLess(np.log2(coarse/fine),4.1)

    def test_15_uniform_physical_pressure_not_removed_by_potential_gauge(self):
        model=self.model;p=1e-4;expected=np.zeros(model['size']);expected[0]=-p*model['net_compression_area']
        np.testing.assert_allclose(m.bridge.load(model,(p,p)),expected,atol=1e-19)
        q=np.zeros(model['size']);f=m.bridge.fields(model,q,q,(p,p))
        for receiver in f['receivers']:np.testing.assert_allclose(receiver['pressure'],p,atol=1e-20)

    def test_16_all_circulating_velocities_and_continuation_history_retained(self):
        model=self.model;rng=np.random.default_rng(16);loops=model['loop_basis']
        q=loops@rng.normal(size=loops.shape[1])*1e-6;v=loops@rng.normal(size=loops.shape[1])*1e-7
        state=m.bridge.initial_state(model,q,v);final=m.bridge.advance_closed(model,state,.37)
        np.testing.assert_allclose(final['q'],q+.37*v,atol=3e-18)
        np.testing.assert_allclose(final['v'],v,atol=3e-18)
        state=m.bridge.initial_state(model,rng.normal(size=model['size'])*1e-7,
                                     rng.normal(size=model['size'])*1e-8,(1e-5,-1e-5))
        direct=m.bridge.advance_closed(model,state,.35)
        split=m.bridge.advance_closed(model,m.bridge.advance_closed(model,state,.12),.23)
        np.testing.assert_allclose(direct['q'],split['q'],atol=1e-17)
        np.testing.assert_allclose(direct['v'],split['v'],atol=1e-16)
        e=m.bridge.energy(model,state['q'],state['v'],state['initial_pressures'])
        ef=m.bridge.energy(model,direct['q'],direct['v'],direct['initial_pressures'])
        self.assertLess(abs(ef/e-1),1e-10)

    def test_17_six_vs_twelve_point_quadrature_on_curved_reference(self):
        args=dict(edge=1.2,degree=3,closure_fraction=.03,receiver_areas=(.012,.017),
                  bulk_moduli=(.8,1.3),fluid_density=.9,face_areal_density=.7,plate_rigidity=.6)
        a=m.build_quadratic_bridge(8,8,4,quadrature_order=6,**args)
        b=m.build_quadratic_bridge(8,8,4,quadrature_order=12,**args)
        for name in ('M','K'):
            self.assertLess(np.max(abs(a[name]-b[name]))/np.max(abs(b[name])),1e-11)
        for x,y in zip(a['lines'],b['lines']):
            self.assertAlmostEqual(x['volume'],y['volume'],places=14)
            self.assertAlmostEqual(x['volume_derivative'],y['volume_derivative'],places=14)

    def test_18_whole_matrix_resource_preflight_and_no_budget_cap_bypass(self):
        with patch.object(m.refined,'build_refined_receiver',side_effect=AssertionError('no assembly')):
            with patch.object(m,'build_quadratic_bridge',side_effect=AssertionError('no assembly')):
                with self.assertRaisesRegex(ValueError,'before assembly'):m.study(memory_budget=500*1024**2)
        p=m.allocation_plan();self.assertLess(p['working_set_policy_bytes'],512*1024**2)
        self.assertGreater(p['working_set_policy_bytes'],m.refined.allocation_plan(32,64,32)['working_set_policy_bytes'])
        self.assertEqual((p['coordinates'],p['receiver_nodes_each'],p['circulation_modes']),(191,65,63))
        for args in ((64,32,32),(32,64,32),(32,32,64),(32,32,48),(32,16,32)):
            with self.assertRaises(ValueError):m.allocation_plan(*args)
        for budget in (True,0,-1,1024*1024**2):
            with self.assertRaises(ValueError):m.allocation_plan(memory_budget=budget)
        with self.assertRaises(ValueError):m.refined.partitioned.build_partitioned_bridge(32,64,32)
        for order in (True,1,4,5,13):
            with self.assertRaises(ValueError):m.build_receiver(quadrature_order=order)

    def test_19_declared_matrix_node_counts_modes_and_unchanged_pulse(self):
        for r in self.studies():
            self.assertEqual(r['configurations'],{k:list(v) for k,v in m.CONFIGURATIONS.items()})
            for key,row in r['rows'].items():
                nodes=33 if key in ('E','F','G') else 65;np_=row['ports']
                self.assertEqual(row['receiver_nodes'],nodes)
                self.assertEqual(row['size'],2*(nodes-1)+2*np_-1)
                self.assertEqual(row['circulation_modes'],2*np_-1)
                self.assertEqual(row['positive_modes'],2*(nodes-1))
            self.assertEqual((r['force_amplitude'],r['force_duration']),(1e-4,1.))
            self.assertEqual((r['space_tolerance'],r['phase_tolerance']),(.01,.01))

    def test_20_actual_energy_pressure_content_and_integral_flux_controls(self):
        for r in self.studies():
            for row in r['rows'].values():
                d=row['diagnostics']
                self.assertLess(d['energy_work_relative'],1e-9)
                self.assertLess(d['work_refinement_relative'],1e-9)
                self.assertLess(d['pressure_match_absolute']/d['pressure_scale'],1e-9)
                self.assertLess(d['content_identity_absolute'],1e-17)
                self.assertLess(row['half_flux_recovery_relative'],1e-11)
                self.assertLess(row['phase_quadrature_change'],1e-8)

    def test_21_dense_observation_keeps_pair_classifications(self):
        for r in self.studies():
            for key in m.PAIRS:
                self.assertEqual(r['comparisons'][key]['spatial_readouts_pass'],r['comparisons_1025'][key]['spatial_readouts_pass'])
                self.assertEqual(r['comparisons'][key]['phase_error'],r['comparisons_1025'][key]['phase_error'])

    def test_22_nested_enrichment_not_confused_with_same_node_agreement(self):
        for r in self.studies():
            for suffix in ('16','32'):
                self.assertTrue(r['comparisons']['basis_at_ports'+suffix]['spatial_readouts_pass'])
                self.assertFalse(r['comparisons']['nested_p_at_ports'+suffix]['spatial_readouts_pass'])
            self.assertTrue(r['comparisons']['P2_h_at_ports16']['spatial_readouts_pass'])
        u2,u3=self.studies()
        self.assertTrue(u2['comparisons']['ports_at_P2_32']['spatial_readouts_pass'])
        self.assertFalse(u3['comparisons']['ports_at_P2_32']['spatial_readouts_pass'])
        self.assertGreater(u3['comparisons']['ports_at_P2_32']['errors']['half_edge_flux']['relative'],.01)

    def test_23_signed_factorial_closure_does_not_certify_pipeline_or_physics(self):
        for r in self.studies():
            for effect in r['effects'].values():self.assertLess(effect['signed_closure_absolute'],1e-16)
            self.assertFalse(r['certified_continuum_error_bound'])
            self.assertFalse(r['full_joint_convergence_demonstrated'])
            self.assertFalse(r['physical_subject_phase_law_proved'])
            self.assertFalse(r['optical_stage64_started'])
        # A completely wrong common scale preserves the algebraic identity.
        t=np.array([0.,1.]);traces={k:dict(time=t,**{name:np.array([0.,1.])*v*1e9 for name in m.pulse.OBSERVABLES})
            for k,v in dict(A=1.,B=2.,C=3.,D=5.).items()}
        for e in m.factorial.signed_effects(traces).values():self.assertEqual(e['signed_closure_absolute'],0.)

    def test_24_p2_half_edge_recovery_matches_arbitrary_velocities_and_sign(self):
        model=self.model;rng=np.random.default_rng(24);v=rng.normal(size=(131,model['size']))*1e-7
        direct=(v@model['injection_map'].T)[:,:model['n']//2].sum(axis=1)
        recovered=m.factorial.recover_half_edge_flux(model,v)
        np.testing.assert_allclose(recovered,direct,atol=1e-20,rtol=1e-11)
        np.testing.assert_allclose(m.factorial.recover_half_edge_flux(model,-v),-recovered,atol=1e-20)


if __name__=='__main__':unittest.main()
