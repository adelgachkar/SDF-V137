"""Independent-grid Galerkin pairing and response-increment diagnostics."""
import unittest
from unittest.mock import patch
import numpy as np
import partitioned_bridge_resolution as m


class PartitionedBridgeResolutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model=m.build_partitioned_bridge(8,8,4)
        cls.times=np.linspace(0.,2.,129);cls.force=m.pulse.Pulse()
        cls.prepared=m.pulse.prepare(cls.model)
        cls.trace=m.pulse.simulate(cls.prepared,cls.times,cls.force)

    def test_equal_grids_recover_legacy_matrices(self):
        for degree,fraction in ((2,0.),(3,.2)):
            new=m.build_partitioned_bridge(4,4,4,degree=degree,closure_fraction=fraction)
            old=m.bridge.build_bridge(n=4,degree=degree,closure_fraction=fraction)
            for key in ('M','K','M_gap','gap_trace','gap_loading','gap_potentials','injection_map','loop_basis'):
                np.testing.assert_allclose(new[key],old[key],rtol=1e-11,atol=1e-12)
            for first,second in zip(new['strains'],old['strains']):np.testing.assert_allclose(first,second,atol=1e-13)

    def test_volume_prolongation_is_normalized_per_port(self):
        prolong=m.port_prolongation(16,4)
        np.testing.assert_array_equal(prolong.sum(axis=0),1.)
        self.assertEqual(np.count_nonzero(prolong[:,0]),4)
        np.testing.assert_array_equal(prolong[:16,4:],0.)

    def test_trace_flux_duality_preserves_power(self):
        rng=np.random.default_rng(3);old=m.bridge.build_bridge(n=8);prolong=m.port_prolongation(8,4)
        pressure=rng.normal(size=len(old['gap_nodes']));flux=rng.normal(size=8)
        coarse_pressure=(old['gap_trace']@prolong).T@pressure
        fine_flux=prolong@flux;fine_pressure=old['gap_trace'].T@pressure
        self.assertAlmostEqual(float(coarse_pressure@flux),float(fine_pressure@fine_flux),places=13)

    def test_injection_quadrature_integrates_unit_cell_volume(self):
        for line,basis in zip(self.model['lines'],self.model['inlet_basis']):
            np.testing.assert_allclose(line['weights']@basis,1.,atol=1e-14)
            self.assertEqual(basis.shape,(48,4))

    def test_material_gap_constraint_and_source_are_not_mean_subtracted(self):
        model=self.model;rng=np.random.default_rng(2);v=rng.normal(size=model['size'])*1e-6
        np.testing.assert_allclose(model['gap_loading'].sum(axis=0),0.,atol=1e-14)
        flow=model['injection_map']@v
        self.assertAlmostEqual(float(flow.sum()),model['gap_wall_flux']*v[0],places=18)
        with self.assertRaisesRegex(ValueError,'NOT subtracted'):
            m.bridge.raw_gap_potential(model,1.,np.zeros(8))

    def test_mixed_mass_positive_stiffness_nonnegative(self):
        self.assertGreater(np.linalg.eigvalsh(self.model['M'])[0],0.)
        self.assertGreater(np.linalg.eigvalsh(self.model['K'])[0],-1e-9)

    def test_exact_circulation_kernel_depends_on_port_partition(self):
        model=self.model;_,lam,modes=m.bridge._spectral(model,False)
        self.assertEqual(sum(lam==0),7);self.assertEqual(sum(lam>0),16)
        self.assertEqual(model['loop_basis'].shape,(23,7))
        np.testing.assert_allclose(model['K']@model['loop_basis'],0.,atol=1e-10)
        np.testing.assert_allclose(modes.T@model['M']@modes,np.eye(23),atol=1e-11)

    def test_circulation_drift_is_retained_during_forcing(self):
        model=self.model;v=model['loop_basis'][:,0]*1e-6
        initial=m.bridge.initial_state(model,velocity=v)
        driven=m.pulse.simulate(m.pulse.prepare(model,initial),self.times,self.force)
        np.testing.assert_allclose(driven['q']-self.trace['q'],self.times[:,None]*v,atol=1e-13)
        np.testing.assert_allclose(driven['v']-self.trace['v'],np.broadcast_to(v,driven['v'].shape),atol=1e-13)
        self.assertGreater(m.bridge.energy(model,initial['q'],v),0.)

    def test_uniform_pressure_patch_keeps_physical_pressure_mean(self):
        model=self.model;state=m.bridge.initial_state(model,initial_pressures=(1e-4,1e-4),clamped=True)
        result=m.bridge.interface_audit(model,state)
        self.assertAlmostEqual(result['force_on_body'],-1e-4*model['net_compression_area'],places=13)
        np.testing.assert_allclose(result['gap_port_pressures'],1e-4,atol=1e-13)

    def test_total_material_content_preserved_under_force(self):
        self.assertLess(self.trace['content_identity_absolute'],1e-15)
        self.assertGreater(self.trace['work'][-1],0.)

    def test_shared_tip_and_bases_use_relative_flux_constraints(self):
        model=self.model;v=self.trace['v'][40]
        local=[z@v for z in model['line_maps']]
        self.assertEqual(local[0][1],0.);self.assertEqual(local[1][1],0.)
        self.assertEqual(local[0][-1]+local[1][-1],0.)

    def test_gap_quadratic_form_matches_direct_gradient_energy(self):
        model=self.model;v=self.trace['v'][40];phi=model['gap_potentials']@v
        direct=model['density']*phi@(model['gap_matrix']@phi)
        self.assertAlmostEqual(direct/(v@model['M_gap']@v),1.,places=11)

    def test_forced_pressure_matching_and_gap_power(self):
        self.assertLess(self.trace['pressure_match_absolute']/self.trace['pressure_scale'],1e-9)
        self.assertLess(self.trace['gap_power_identity_absolute']/np.max(abs(self.trace['port_power'])),1e-9)

    def test_independent_input_work_matches_energy_change(self):
        self.assertLess(self.trace['energy_work_relative'],1e-9)
        self.assertLess(self.trace['work_refinement_relative'],1e-9)

    def test_half_edge_probe_uses_port_not_receiver_cell_count(self):
        model=self.model;flows=self.trace['v']@model['injection_map'].T
        self.assertEqual(model['n'],4);self.assertEqual(model['lines'][0]['n'],8)
        np.testing.assert_allclose(self.trace['half_edge_flux'],flows[:,:2].sum(axis=1),atol=1e-18)
        self.assertGreater(np.max(abs(self.trace['half_edge_flux']-flows[:,:4].sum(axis=1))),1e-9)

    def test_face_energies_are_not_replaced_or_refitted(self):
        old=m.bridge.build_bridge(n=8)
        self.assertEqual(self.model['solid_mass'],old['solid_mass'])
        self.assertEqual(self.model['solid_stiffness'],old['solid_stiffness'])
        self.assertEqual(self.model['net_compression_area'],old['net_compression_area'])

    def test_signed_factorial_identity_closes_for_synthetic_histories(self):
        traces={}
        for key,value in zip('ABCDE',(1.,2.,3.,5.,8.)):
            traces[key]={'time':np.array([0.,1.])}
            traces[key].update({name:np.array([value,-value]) for name in m.pulse.OBSERVABLES})
        result=m.attribution(traces)
        for row in result.values():
            self.assertLess(row['signed_identity_absolute_residual'],1e-15)
            self.assertAlmostEqual(row['total_relative_change'],7/8)
            self.assertEqual(row['dominant_increment'],'ports')

    def test_increment_norms_are_not_claimed_to_add(self):
        traces={}
        for key,value in zip('ABCDE',(1.,5.,-2.,2.,3.)):
            traces[key]={'time':np.array([0.,1.])}
            traces[key].update({name:np.array([value,-value]) for name in m.pulse.OBSERVABLES})
        result=m.attribution(traces)['fluid_force']
        self.assertGreater(sum(result['increment_relative_norms'].values()),result['total_relative_change'])
        self.assertIn('do not',result['note'])

    def test_fixed_factorial_study_reproduces_previous_total_and_ranks_changes(self):
        result=m.resolution_study(2)
        self.assertEqual(result['unique_configurations'],9)
        for level in result['levels']:
            for observable in ('fluid_force','port_power'):
                self.assertEqual(level['attribution'][observable]['dominant_increment'],'receiver')
            self.assertTrue(all(item['energy_work_relative']<1e-8 for item in level['diagnostics'].values()))
        last=result['levels'][-1]
        self.assertAlmostEqual(last['attribution']['port_power']['total_relative_change'],.07857135894573523,places=10)
        self.assertFalse(last['matched_comparison']['spatial_readouts_pass'])
        self.assertFalse(result['physical_parameters_changed']);self.assertFalse(result['old_mesh_caps_changed'])

    def test_preflight_resources_and_counts(self):
        plan=m.allocation_plan(32,32,32)
        self.assertEqual(plan['gap_nodes'],561);self.assertEqual(plan['gap_triangles'],1024)
        self.assertEqual(plan['coordinates'],127);self.assertEqual(plan['circulation_modes'],63)
        self.assertLess(plan['working_set_policy_bytes'],512*1024**2)
        self.assertIn('not an OS-enforced',plan['note'])

    def test_resource_refusal_precedes_assembly(self):
        with patch.object(m.bridge,'build_bridge',side_effect=AssertionError('must not allocate')):
            with self.assertRaisesRegex(ValueError,'before assembly'):
                m.build_partitioned_bridge(8,8,4,memory_budget=1024)

    def test_caps_and_nested_grid_guards(self):
        for grids in ((64,32,32),(8,4,8),(4,8,8),(8.,8,4),(True,8,4),(8,8,0)):
            with self.assertRaises(ValueError):m.build_partitioned_bridge(*grids)
        with self.assertRaises(ValueError):m.bridge.build_bridge(n=64)
        with self.assertRaises(ValueError):m.port_prolongation(7,4)

    def test_curved_asymmetric_geometry_preserves_interface_and_work(self):
        model=m.build_partitioned_bridge(8,16,4,degree=3,closure_fraction=.2,
            receiver_areas=(.01,.02),bulk_moduli=(1.,1.5))
        trace=m.pulse.simulate(m.pulse.prepare(model),self.times,self.force)
        self.assertLess(trace['energy_work_relative'],1e-9)
        self.assertLess(trace['pressure_match_absolute']/trace['pressure_scale'],1e-9)

    def test_same_input_clock_thresholds_and_no_time_alignment(self):
        other=m.build_partitioned_bridge(8,16,4)
        trace=m.pulse.simulate(m.pulse.prepare(other),self.times,self.force)
        np.testing.assert_array_equal(trace['force'],self.trace['force'])
        self.assertEqual(m.pulse.SPACE_TOLERANCE,.01);self.assertEqual(m.pulse.PHASE_TOLERANCE,.01)
        bad=dict(self.trace,time=self.times+.1)
        with self.assertRaises(ValueError):m.attribution(dict(A=bad,B=self.trace,C=self.trace,D=self.trace,E=self.trace))


if __name__=='__main__':unittest.main()
