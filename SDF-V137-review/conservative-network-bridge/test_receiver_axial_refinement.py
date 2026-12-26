"""Explicit 64-cell receiver enrichment with unchanged pinned components."""
import unittest
from unittest.mock import patch
import numpy as np
import receiver_axial_refinement as m


class ReceiverAxialRefinementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model=m.build_refined_receiver(8,8,4)
        cls.seed=m.partitioned.build_partitioned_bridge(8,4,4)
        cls.force=m.pulse.Pulse();cls.times=np.linspace(0.,2.,129)
        cls.prepared=m.pulse.prepare(cls.model)
        cls.trace=m.pulse.simulate(cls.prepared,cls.times,cls.force)
        cls.results=None

    @classmethod
    def studies(cls):
        if cls.results is None:cls.results=[m.study(2),m.study(3)]
        return cls.results

    def test_01_existing_range_reproduces_previous_assembler(self):
        for nr in (4,8):
            old=m.partitioned.build_partitioned_bridge(8,nr,4,degree=3)
            new=m.build_refined_receiver(8,nr,4,degree=3)
            for name in ('M','K','M_gap','gap_loading','gap_potentials','injection_map','loop_basis'):
                np.testing.assert_allclose(new[name],old[name],rtol=1e-11,atol=1e-12)

    def test_02_pinned_guards_are_not_relaxed(self):
        with self.assertRaises(ValueError):m.partitioned.build_partitioned_bridge(32,64,32)
        with self.assertRaises(ValueError):m.bridge.build_bridge(n=64)
        with self.assertRaises(ValueError):m.build_refined_receiver(64,64,32)
        with self.assertRaises(ValueError):m.build_refined_receiver(32,64,64)

    def test_03_explicit_64_cap_rejects_128_and_invalid_grids(self):
        model=m.build_refined_receiver(8,64,4)
        self.assertEqual([line['n'] for line in model['lines']],[64,64])
        self.assertEqual(model['size'],135)
        for grids in ((32,128,32),(8,2,4),(8,64.,4),(True,64,4),(8,64,0),(8,4,8)):
            with self.assertRaises(ValueError):m.build_refined_receiver(*grids)

    def test_04_resources_are_predeclared_and_bounded(self):
        plan=m.allocation_plan(32,64,32)
        self.assertEqual(plan['coordinates'],191);self.assertEqual(plan['gap_nodes'],561)
        self.assertEqual(plan['gap_triangles'],1024);self.assertEqual(plan['receiver_quadrature_points_each'],384)
        self.assertEqual(plan['circulation_modes'],63);self.assertEqual(plan['positive_modes'],128)
        self.assertLess(plan['working_set_policy_bytes'],512*1024**2)
        self.assertIn('not an OS-enforced',plan['note'])

    def test_05_budget_refusal_precedes_any_seed_assembly(self):
        with patch.object(m.partitioned,'build_partitioned_bridge',side_effect=AssertionError('must not allocate')):
            with self.assertRaisesRegex(ValueError,'before assembly'):
                m.build_refined_receiver(32,64,32,memory_budget=128*1024**2)
        for budget in (True,0,-1,512.):
            with self.assertRaises(ValueError):m.allocation_plan(8,8,4,budget)

    def test_06_mass_is_nested_galerkin_enrichment(self):
        h=self.model['seed_prolongation']
        np.testing.assert_allclose(h.T@self.model['M']@h,self.seed['M'],rtol=1e-11,atol=1e-12)
        self.assertGreater(np.linalg.eigvalsh(self.model['M'])[0],0.)
        fine=m.build_refined_receiver(8,64,4);h=fine['seed_prolongation']
        np.testing.assert_allclose(h.T@fine['M']@h,self.seed['M'],rtol=1e-11,atol=1e-12)
        np.testing.assert_allclose(h.T@fine['K']@h,self.seed['K'],rtol=1e-10,atol=1e-11)

    def test_07_stiffness_and_content_are_nested_not_refitted(self):
        h=self.model['seed_prolongation']
        np.testing.assert_allclose(h.T@self.model['K']@h,self.seed['K'],rtol=1e-11,atol=1e-12)
        for c,d in zip(self.model['content_vectors'],self.seed['content_vectors']):
            np.testing.assert_allclose(h.T@c,d,rtol=1e-11,atol=1e-12)

    def test_08_gap_operators_are_fixed_and_only_lifted(self):
        model=self.model;h=model['seed_prolongation']
        np.testing.assert_array_equal(model['gap_trace'],self.seed['gap_trace'])
        np.testing.assert_array_equal(model['gap_source'],self.seed['gap_source'])
        np.testing.assert_allclose(model['gap_loading']@h,self.seed['gap_loading'],atol=1e-14)
        np.testing.assert_allclose(model['gap_potentials']@h,self.seed['gap_potentials'],atol=1e-13)
        np.testing.assert_allclose(h.T@model['M_gap']@h,self.seed['M_gap'],atol=1e-13)
        np.testing.assert_allclose(model['gap_loading'].sum(axis=0),0.,atol=1e-14)

    def test_09_port_power_duality_and_unit_volume_are_unchanged(self):
        model=m.build_refined_receiver(8,64,4);rng=np.random.default_rng(9)
        v=rng.normal(size=model['size'])*1e-6;phi=rng.normal(size=len(model['gap_nodes']))
        flow=model['injection_map']@v;pressure=model['gap_trace'].T@phi
        self.assertAlmostEqual(float(pressure@flow),float(phi@(model['gap_trace']@flow)),places=18)
        for line,source in zip(model['lines'],model['inlet_basis']):
            np.testing.assert_allclose(line['weights']@source,1.,atol=1e-14)
        q=rng.normal(size=model['size'])*1e-7;phi=model['gap_potentials']@v
        kinetic=.5*model['density']*phi@(model['gap_matrix']@phi)+.5*model['solid_mass']*v[0]**2
        potential=.5*model['solid_stiffness']*q[0]**2
        for e,(line,z,source) in enumerate(zip(model['lines'],model['line_maps'],model['inlet_basis'])):
            local_v=z@v;absolute_squared=(line['Bx']@local_v)**2+(line['By']@local_v)**2
            kinetic+=.5*line['density']*np.sum(line['weights']*line['J']*absolute_squared)
            strain=line['strain_map']@(z@q)-source@(model['injection_map']@q)[e*4:(e+1)*4]
            potential+=.5*line['bulk_modulus']*np.sum(line['weights']/line['J']*strain**2)
        self.assertAlmostEqual(kinetic/(.5*v@model['M']@v),1.,places=11)
        self.assertAlmostEqual(potential/(.5*q@model['K']@q),1.,places=11)

    def test_10_all_64_cell_circulations_and_acoustic_modes_retained(self):
        model=m.build_refined_receiver(8,64,4);_,lam,modes=m.bridge._spectral(model,False)
        self.assertEqual(sum(lam==0),7);self.assertEqual(sum(lam>0),128)
        np.testing.assert_allclose(model['K']@model['loop_basis'],0.,atol=1e-9)
        np.testing.assert_allclose(modes.T@model['M']@modes,np.eye(135),atol=1e-10)

    def test_11_positive_energy_circulation_drifts_without_reset(self):
        v=self.model['loop_basis'][:,0]*1e-6
        initial=m.bridge.initial_state(self.model,velocity=v)
        trace=m.pulse.simulate(m.pulse.prepare(self.model,initial),self.times,self.force)
        np.testing.assert_allclose(trace['q']-self.trace['q'],self.times[:,None]*v,atol=1e-13)
        np.testing.assert_allclose(trace['v']-self.trace['v'],np.broadcast_to(v,trace['v'].shape),atol=1e-13)
        self.assertGreater(m.bridge.energy(self.model,initial['q'],v),0.)

    def test_12_independent_external_work_not_defined_from_energy(self):
        self.assertLess(self.trace['energy_work_relative'],1e-9)
        self.assertLess(self.trace['work_refinement_relative'],1e-9)
        self.assertGreater(self.trace['work'][-1],0.)

    def test_13_uniform_pressure_mean_and_incompatible_flux_guard(self):
        model=self.model;state=m.bridge.initial_state(model,initial_pressures=(1e-4,1e-4),clamped=True)
        audit=m.bridge.interface_audit(model,state)
        np.testing.assert_allclose(audit['gap_port_pressures'],1e-4,atol=1e-13)
        self.assertAlmostEqual(audit['force_on_body'],-1e-4*model['net_compression_area'],places=13)
        with self.assertRaisesRegex(ValueError,'NOT subtracted'):
            m.bridge.raw_gap_potential(model,1.,np.zeros(8))

    def test_14_curved_asymmetric_reference_keeps_matching_and_work(self):
        model=m.build_refined_receiver(8,16,4,degree=3,closure_fraction=.2,
            receiver_areas=(.01,.02),bulk_moduli=(1.,1.5))
        trace=m.pulse.simulate(m.pulse.prepare(model),self.times,self.force)
        self.assertLess(trace['energy_work_relative'],1e-9)
        self.assertLess(trace['pressure_match_absolute']/trace['pressure_scale'],1e-9)
        self.assertLess(trace['gap_power_identity_absolute']/np.max(abs(trace['port_power'])),1e-9)

    def test_15_material_content_is_conserved(self):
        self.assertLess(self.trace['content_identity_absolute'],1e-15)
        self.assertLess(self.trace['mechanical_force_identity_absolute'],1e-13)

    def test_16_shared_tip_and_sealed_bases_remain_relative_constraints(self):
        local=[z@self.trace['v'][40] for z in self.model['line_maps']]
        self.assertEqual(local[0][1],0.);self.assertEqual(local[1][1],0.)
        self.assertEqual(local[0][-1]+local[1][-1],0.)

    def test_17_half_edge_readout_uses_ports_not_axial_cells(self):
        flow=self.trace['v']@self.model['injection_map'].T
        self.assertEqual(self.model['n'],4);self.assertEqual(self.model['receiver_n'],8)
        np.testing.assert_allclose(self.trace['half_edge_flux'],flow[:,:2].sum(axis=1),atol=1e-18)

    def test_18_readout_only_path_matches_full_pressure_and_force_path(self):
        rng=np.random.default_rng(18);initial=m.bridge.initial_state(self.model,
            q=rng.normal(size=self.model['size'])*1e-8,velocity=rng.normal(size=self.model['size'])*1e-8,
            initial_pressures=(1e-5,-2e-5))
        prepared=m.pulse.prepare(self.model,initial)
        full=m.pulse.simulate(prepared,self.times,self.force)
        probe=m.probe_readouts(prepared,self.times,self.force)
        for name in m.pulse.OBSERVABLES:np.testing.assert_allclose(probe[name],full[name],rtol=1e-10,atol=1e-15)

    def test_19_observation_blocks_use_absolute_time_not_restart(self):
        dense=m.probe_readouts(self.prepared,np.linspace(0.,2.,1025),self.force)
        for name in m.pulse.OBSERVABLES:
            np.testing.assert_allclose(dense[name][::8],self.trace[name],rtol=1e-10,atol=1e-16)
        with self.assertRaises(ValueError):m.probe_readouts(self.prepared,[1.,0.],self.force)

    def test_20_pulse_faces_and_tolerances_are_not_tuned(self):
        self.assertEqual(self.model['solid_mass'],self.seed['solid_mass'])
        self.assertEqual(self.model['solid_stiffness'],self.seed['solid_stiffness'])
        self.assertEqual(self.force.amplitude,1e-4);self.assertEqual(self.force.duration,1.)
        self.assertEqual(m.pulse.SPACE_TOLERANCE,.01);self.assertEqual(m.pulse.PHASE_TOLERANCE,.01)

    def test_21_both_witnesses_report_remaining_conditional_failures(self):
        for study in self.studies():
            self.assertFalse(study['full_joint_convergence_demonstrated'])
            self.assertFalse(study['optical_stage64_started'])
            for series in study['series']:
                self.assertFalse(series['receiver_only_last_pair_pass'])
                last=series['comparisons'][-1]['sampled_513']
                self.assertLess(last['errors']['fluid_force']['relative'],.01)
                limiting='port_power' if study['degree']==2 else 'half_edge_flux'
                self.assertGreater(last['errors'][limiting]['relative'],.01)
                self.assertLess(last['phase_error'],.01)

    def test_22_denser_observation_preserves_classification_and_phase_probe(self):
        for study in self.studies():
            for series in study['series']:
                for row in series['rows']:
                    self.assertLess(row['diagnostics']['energy_work_relative'],1e-8)
                    self.assertLess(row['phase_quadrature_128_256'],1e-8)
                    self.assertLess(row['phase_quadrature_256_512'],1e-8)
                for pair in series['comparisons']:
                    self.assertEqual(pair['sampled_513']['spatial_readouts_pass'],pair['sampled_1025']['spatial_readouts_pass'])

    def test_23_observed_increment_orders_are_not_extrapolated_error_bounds(self):
        traces=[]
        for value in (0.,1.,1.25):
            traces.append(dict(time=np.array([0.,1.]),**{name:np.array([0.,value]) for name in m.pulse.OBSERVABLES}))
        for row in m.increment_rates(traces).values():self.assertEqual(row['observed_order'],2.)
        with self.assertRaises(ValueError):m.increment_rates(traces[:2])
        traces[0]['time']=np.array([0.,2.])
        with self.assertRaises(ValueError):m.increment_rates(traces)

    def test_24_finer_receiver_does_not_remove_port_resolution_sensitivity(self):
        for study in self.studies():
            change=study['port_change_at_receiver_64']
            if study['degree']==3:self.assertGreater(change['errors']['half_edge_flux']['relative'],.01)
            self.assertLess(change['phase_error'],.01)
            for series in study['series']:
                last=series['rows'][-1]
                self.assertEqual(last['receiver_n'],64)
                self.assertEqual(last['circulation_modes'],2*series['port_n']-1)
                self.assertEqual(last['positive_modes'],128)


if __name__=='__main__':unittest.main()
