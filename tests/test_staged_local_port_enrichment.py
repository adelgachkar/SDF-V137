"""Memory/lifetime/nesting tests. No original file is modified by these tests."""
import gc
import unittest
from unittest.mock import patch
import numpy as np
import staged_local_port_enrichment as s


def synthetic_pair():
    common = dict(gap_n=32, edge=1., degree=3, closure_fraction=0., density=1.,
                  solid_mass=1., solid_stiffness=1., receiver_n=64, receiver_order=2,
                  lines=[dict(area=.01, bulk_modulus=1., side=1),
                         dict(area=.01, bulk_modulus=1., side=-1)])
    c = dict(common, size=159, n=16)
    c['injection_map'] = np.zeros((32,159))
    c['injection_map'][:-1,128:] = np.eye(31)
    c['injection_map'][-1,0] = .3
    c['injection_map'][-1,128:] = -1.
    f = dict(common, size=191, n=32)
    f['injection_map'] = np.zeros((64,191))
    f['injection_map'][:-1,128:] = np.eye(63)
    f['injection_map'][-1,0] = .3
    f['injection_map'][-1,128:] = -1.
    return c,f


class PlanTests(unittest.TestCase):
    def test_01_full_old_reservation_unchanged(self):
        p=s.allocation_plan()
        self.assertEqual(p['retained_previous_policy_bytes'],s.preceding.allocation_plan()['working_set_policy_bytes'])
        self.assertEqual(p['retained_previous_policy_bytes'],536468000)
    def test_02_exact_replacement_capacity(self):
        p=s.allocation_plan()
        self.assertEqual(p['old_four_map_slots_bytes'],971808)
        self.assertEqual(p['replacement_arena_bytes'],977920)
        self.assertEqual(p['arena_extension_bytes'],6112)
    def test_03_cache_and_metadata_additionally_charged(self):
        p=s.allocation_plan()
        self.assertEqual(p['retained_histories_bytes'],295296)
        self.assertEqual(p['metadata_reservation_bytes'],65536)
        self.assertEqual(p['additional_bytes'],366944)
        self.assertEqual(p['working_set_policy_bytes'],536834944)
        self.assertEqual(p['headroom_bytes'],35968)
    def test_04_lower_budget_stops_before_any_empty_or_assembly(self):
        with patch.object(s.np,'empty',side_effect=AssertionError('allocation forbidden')) as allocate, patch.object(
                s.baseline.p2,'build_quadratic_bridge',side_effect=AssertionError('assembly forbidden')) as build:
            with self.assertRaises(ValueError):s.study(3,536834943)
        allocate.assert_not_called();build.assert_not_called()
    def test_05_exact_budget_allowed(self):
        self.assertEqual(s.allocation_plan(536834944)['headroom_bytes'],0)
    def test_06_bad_budgets(self):
        for b in (True,False,0,-1,512.,s.MAX_BUDGET+1,None):
            with self.subTest(b=b),self.assertRaises(ValueError):s.allocation_plan(b)
    def test_07_invalid_fixture_precedes_assembly(self):
        with patch.object(s.baseline.p2,'build_quadratic_bridge') as build:
            for n in (True,1,4,3.,None):
                with self.assertRaises(ValueError):s.study(n)
        build.assert_not_called()
    def test_08_forbidden_old_corner_remains_forbidden(self):
        with self.assertRaises(ValueError):s.baseline.p2.allocation_plan(32,16,32)
    def test_41_large_retained_metadata_stops_before_allocation(self):
        with patch.object(s.np,'empty',side_effect=AssertionError('allocation forbidden')) as allocate,patch.object(
                s.baseline.p2,'build_quadratic_bridge') as build:
            with self.assertRaises(ValueError):s.study(3,retained_metadata='x'*70000)
        allocate.assert_not_called();build.assert_not_called()
    def test_42_numeric_arrays_cannot_hide_in_metadata(self):
        hidden=np.zeros(10)
        with patch.object(s.baseline.p2,'build_quadratic_bridge') as build:
            with self.assertRaises(ValueError):s.study(3,retained_metadata={'hidden':hidden})
        build.assert_not_called()


class ArenaTests(unittest.TestCase):
    def setUp(self):
        self.a=s.ProjectionArena();self.c,self.f=synthetic_pair()
    def test_09_actual_numeric_arena_matches_plan(self):
        self.assertEqual(self.a.storage.nbytes,s.allocation_plan()['replacement_arena_bytes'])
        for x in (self.a.lift,self.a.product,self.a.mass,self.a.stiffness):
            self.assertTrue(np.shares_memory(x,self.a.storage));self.assertFalse(x.flags.owndata)
    def test_10_slots_never_overlap(self):
        slots=(self.a.lift,self.a.product,self.a.mass,self.a.stiffness)
        for i,x in enumerate(slots):
            for y in slots[i+1:]:self.assertFalse(np.shares_memory(x,y))
    def test_11_lift_includes_exact_old_coordinates(self):
        self.a.fill_lift(self.c,self.f,s.SELECTED['near'])
        np.testing.assert_array_equal(self.a.lift[:128,:128],np.eye(128))
        for k in range(63):np.testing.assert_array_equal(self.a.lift[128+k,:159],.5*self.c['injection_map'][k//2])
    def test_12_details_have_zero_total_volume(self):
        self.a.fill_lift(self.c,self.f,s.SELECTED['near'])
        flux=self.f['injection_map']@self.a.lift[:,159:]
        np.testing.assert_array_equal(flux[:32].sum(axis=0),[0.,0.])
        np.testing.assert_array_equal(flux[32:].sum(axis=0),[0.,0.])
    def test_13_half_readout_not_moved_or_smoothed(self):
        for selection in s.SELECTED.values():
            a=s.ProjectionArena();a.fill_lift(self.c,self.f,selection)
            h=self.f['injection_map'][:16].sum(axis=0)@a.lift
            np.testing.assert_array_equal(h[:159],self.c['injection_map'][:8].sum(axis=0))
            np.testing.assert_array_equal(h[159:],[0.,0.])
    def test_14_invalid_selection(self):
        for selected in ((7,7),(6,8),(7.,8),(31,32),(True,False)):
            with self.subTest(selected=selected),self.assertRaises(ValueError):
                self.a.fill_lift(self.c,self.f,selected)
    def test_15_reject_changed_physics(self):
        self.f['density']=2.
        with self.assertRaises(ValueError):self.a.fill_lift(self.c,self.f,s.SELECTED['near'])
    def test_16_reject_changed_space(self):
        self.f['size']=190
        with self.assertRaises(ValueError):self.a.fill_lift(self.c,self.f,s.SELECTED['near'])
    def test_17_no_arena_repopulation(self):
        self.a.fill_lift(self.c,self.f,s.SELECTED['near'])
        with self.assertRaises(RuntimeError):self.a.fill_lift(self.c,self.f,s.SELECTED['remote'])
    def test_18_no_projection_before_lift(self):
        with self.assertRaises(RuntimeError):self.a.project(np.eye(191),np.eye(191))
    def test_19_inplace_congruence_matches_independent_product(self):
        rng=np.random.default_rng(123)
        m=rng.normal(size=(191,191));m=m.T@m+np.eye(191)
        k=rng.normal(size=(191,191));k=k.T@k
        self.a.fill_lift(self.c,self.f,s.SELECTED['near']);b=self.a.lift.copy()
        expected_m=b.T@m@b;expected_k=b.T@k@b
        self.a.project(m,k)
        np.testing.assert_allclose(self.a.mass,expected_m,rtol=1e-12,atol=1e-12)
        np.testing.assert_allclose(self.a.stiffness,expected_k,rtol=1e-12,atol=1e-12)
        np.testing.assert_array_equal(self.a.lift,b)
    def test_20_bad_matrix_shape(self):
        self.a.fill_lift(self.c,self.f,s.SELECTED['near'])
        with self.assertRaises(ValueError):self.a.project(np.eye(190),np.eye(191))


class CacheAndLifetimeTests(unittest.TestCase):
    def setUp(self):self.cache=s.CompactHistories()
    def data(self):
        return tuple({k:(t.copy() if k=='time' else np.sin(t)) for k in s.FIELDS}
                     for t in (self.cache.times,self.cache.dense_times))
    def test_21_exact_cache_bytes(self):self.assertEqual(self.cache.storage.nbytes,295296)
    def test_22_original_time_grids(self):
        np.testing.assert_array_equal(self.cache.times,np.linspace(0,2,513))
        np.testing.assert_array_equal(self.cache.dense_times,np.linspace(0,2,1025))
    def test_23_roundtrip_all_times_all_observables(self):
        small,big=self.data();self.cache.store('D',small,big)
        for dense,expected in ((False,small),(True,big)):
            actual=self.cache.read('D',dense)
            for k in s.FIELDS:
                np.testing.assert_array_equal(actual[k],expected[k])
                self.assertFalse(actual[k].flags.writeable)
                self.assertTrue(np.shares_memory(actual[k],self.cache.storage))
    def test_24_no_unfinished_case_read(self):
        with self.assertRaises(ValueError):self.cache.read('near')
    def test_25_no_silent_case_overwrite(self):
        data=self.data();self.cache.store('D',*data)
        with self.assertRaises(ValueError):self.cache.store('D',*data)
    def test_26_no_time_interpolation(self):
        small,big=self.data();small['time'][1]+=.001
        with self.assertRaises(ValueError):self.cache.store('D',small,big)
    def test_27_nonfinite_readout_rejected(self):
        small,big=self.data();small['eta'][0]=np.nan
        with self.assertRaises(ValueError):self.cache.store('D',small,big)
    def test_28_strong_reference_stops_next_phase(self):
        a=np.empty((3,3));refs=s.array_references({'M':a})
        with self.assertRaises(RuntimeError):s.assert_released(refs)
        del a;s.assert_released(refs)
    def test_29_escaped_slice_stops_reuse(self):
        a=np.empty((3,3));view=a[:2];refs=s.array_references(a);del a
        with self.assertRaises(RuntimeError):s.assert_released(refs)
        del view;s.assert_released(refs)
    def test_30_weak_guard_does_not_itself_hold_arrays(self):
        value={'nested':[np.zeros(3)]};refs=s.array_references(value)
        del value;gc.collect();self.assertTrue(all(r() is None for r in refs))
    def test_31_active_port_work_duality(self):
        rng=np.random.default_rng(4)
        for selected in s.SELECTED.values():
            p,r,groups=s._active_ports(selected)
            np.testing.assert_array_equal(r@p,np.eye(34))
            pressure=rng.normal(size=64);flow=rng.normal(size=34)
            self.assertAlmostEqual(float(pressure@(p@flow)),float((p.T@pressure)@flow),places=12)
            self.assertEqual(len(groups),34)
    def test_32_all_new_buffers_and_metadata_fit(self):
        arena=s.ProjectionArena();plan=s.allocation_plan()
        peak=(plan['retained_previous_policy_bytes']-plan['old_four_map_slots_bytes']+
              arena.storage.nbytes+self.cache.storage.nbytes+s.METADATA_BYTES)
        self.assertEqual(peak,plan['working_set_policy_bytes']);self.assertLessEqual(peak,s.MAX_BUDGET)


class PhysicalTests(unittest.TestCase):
    def test_33_physical_nested_congruence_and_initial_history(self):
        s.allocation_plan()
        c=s.baseline.p2.build_quadratic_bridge(32,32,16,degree=3)
        f=s.baseline.p2.build_quadratic_bridge(32,32,32,degree=3)
        arena=s.ProjectionArena();arena.fill_lift(c,f,s.SELECTED['near'])
        independent=s.baseline.trial_prolongation(f,c)
        np.testing.assert_array_equal(arena.lift[:,:159],independent)
        del independent
        loops=s._new_loops(c,s.SELECTED['near'])
        arena.project(f['M'],f['K'])
        for a,b in ((arena.mass[:159,:159],c['M']),(arena.stiffness[:159,:159],c['K'])):
            self.assertLess(np.max(abs(a-b))/np.max(abs(b)),1e-12)
        del a,b  # Loop variables otherwise retain the old coarse K array.
        refs=s.owned_references(c,c);del c;s.assert_released(refs)
        model,audit=s._projected_model(f,arena,loops,s.SELECTED['near'])
        self.assertEqual(audit['original_circulations_retained'],31)
        rng=np.random.default_rng(36)
        initial=s.bridge.initial_state(model,rng.normal(size=161)*1e-8,
            loops@rng.normal(size=33)*1e-7,initial_pressures=(1e-6,-2e-6))
        prepared=s.pulse.prepare(model,initial)
        t=np.linspace(0,2,33);z,zd,_=s.pulse.modal_state(prepared,t,s.pulse.Pulse())
        q=z@prepared['modes'].T;v=zd@prepared['modes'].T
        np.testing.assert_allclose(q[0],initial['q'],rtol=1e-9,atol=1e-16)
        np.testing.assert_allclose(v[0],initial['v'],rtol=1e-9,atol=1e-16)
        momentum=v@model['M']@loops
        np.testing.assert_allclose(momentum,np.broadcast_to(momentum[0],momentum.shape),rtol=1e-9,atol=1e-16)
    def test_34_only_exact_persistent_geometry_is_exempt(self):
        model=s.baseline.p2.build_quadratic_bridge(32,32,16,degree=2)
        cached=model['gap_nodes'];owned=model['M']
        refs=s.owned_references(model,model)
        self.assertFalse(any(r() is cached for r in refs))
        self.assertTrue(any(r() is owned for r in refs))
        del model
        with self.assertRaises(RuntimeError):s.assert_released(refs)
        del owned;s.assert_released(refs)
        self.assertEqual(cached.shape,(561,2))


class SequentialExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.object(s.trace,'prepare_pair',side_effect=AssertionError('old contexts forbidden')),patch.object(
                s.preceding,'prepare_details',side_effect=AssertionError('old detail arrays forbidden')):
            cls.results=s.studies()['studies']
    def test_35_all_controls_unchanged_and_pass(self):
        self.assertTrue(all(r['all_controls_pass'] for r in self.results))
    def test_36_candidate_all_modes_kept(self):
        for r in self.results:
            for case,zero in (('D',31),('E',63),('near',33),('remote',33)):
                self.assertEqual(r['rows'][case]['circulation_modes'],zero)
                self.assertEqual(r['rows'][case]['positive_modes'],128)
    def test_37_original_D_E_not_relabelled(self):
        r=self.results[1]
        self.assertFalse(r['original_D_E_pass'])
        self.assertAlmostEqual(r['comparisons']['513']['D']['errors']['half_edge_flux']['relative'],.0137884295481,places=10)
        self.assertFalse(r['original_pair_relabelled_as_pass'])
    def test_38_u3_near_beats_matched_remote_both_grids(self):
        r=self.results[1]
        for grid in ('513','1025'):
            c=r['comparisons'][grid]
            self.assertLess(c['near']['errors']['half_edge_flux']['relative'],.01)
            self.assertGreater(c['remote']['errors']['half_edge_flux']['relative'],.01)
            self.assertTrue(c['near']['spatial_readouts_pass'])
    def test_39_u2_does_not_claim_universal_local_dominance(self):
        r=self.results[0]
        for grid in ('513','1025'):
            c=r['comparisons'][grid]
            self.assertLess(c['remote']['errors']['half_edge_flux']['relative'],c['near']['errors']['half_edge_flux']['relative'])
    def test_40_metadata_including_preceding_degree_stays_in_reservation(self):
        for r in self.results:
            self.assertLessEqual(r['metadata_peak_check_bytes'],s.METADATA_BYTES)
            self.assertTrue(r['all_prior_nonpersistent_arrays_released'])
            self.assertTrue(r['cached_geometry_retained_and_still_reserved'])
            self.assertLessEqual(r['allocation']['working_set_policy_bytes'],s.MAX_BUDGET)


if __name__=='__main__':unittest.main()
