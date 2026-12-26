"""Nested-space, rolling-history and unchanged-policy regression checks."""
import json
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import nested_local_port_enrichment as n


def synthetic_pair():
    common=dict(gap_n=32,edge=1.,degree=3,closure_fraction=0.,density=1.,solid_mass=1.,solid_stiffness=1.,
        receiver_n=64,receiver_order=2,lines=[dict(area=.01,bulk_modulus=1.,side=1),dict(area=.01,bulk_modulus=1.,side=-1)])
    c=dict(common,size=159,n=16);f=dict(common,size=191,n=32)
    for model,ports in ((c,16),(f,32)):
        a=np.zeros((2*ports,model['size']));a[:-1,128:]=np.eye(2*ports-1)
        a[-1,0]=.3;a[-1,128:]=-1.;model['injection_map']=a
    return c,f


def data(t,value=1.):return {k:(t.copy() if k=='time' else np.full(len(t),value)) for k in n.staged.FIELDS}


class PlanTests(unittest.TestCase):
    def test_01_latest_reservation_never_reduced(self):
        old=n.staged.allocation_plan()['working_set_policy_bytes']
        for p in n.preflight().values():self.assertEqual(p['retained_staged_policy_bytes'],old)
    def test_02_exact_three_budgets(self):
        for k,total,margin in ((2,536834944,35968),(4,536841056,29856),(8,536853280,17632)):
            p=n.allocation_plan(k);self.assertEqual(p['working_set_policy_bytes'],total)
            self.assertEqual(p['headroom_bytes'],margin)
    def test_03_all_level_gate_precedes_numeric_allocation_and_assembly(self):
        with patch.object(n.np,'empty',side_effect=AssertionError('allocation forbidden')) as a,patch.object(
                n.baseline.p2,'build_quadratic_bridge') as b:
            with self.assertRaises(ValueError):next(n.records(3,536853279))
        a.assert_not_called();b.assert_not_called()
    def test_04_bad_level_or_budget(self):
        for k in (True,0,3,16,8.):
            with self.assertRaises(ValueError):n.allocation_plan(k)
        for b in (True,0,-1,512.,n.staged.MAX_BUDGET+1):
            with self.assertRaises(ValueError):n.preflight(b)
    def test_05_predeclared_selections_are_nested_and_matched(self):
        for branch in ('near','remote'):
            old=set()
            for k in n.LEVELS:
                selected=set(n.SELECTIONS[k][branch]);self.assertEqual(len(selected),k)
                self.assertTrue(old.issubset(selected));self.assertEqual(sum(j<8 for j in selected),k//2);old=selected
    def test_06_square_slots_still_fit(self):
        for p in n.preflight().values():self.assertLessEqual(p['candidate_size']**2,p['old_square_slot_doubles'])
    def test_07_exact_max_budget_and_fixed_history_count(self):
        self.assertEqual(n.preflight(536853280)[8]['headroom_bytes'],0)
        for p in n.preflight().values():self.assertEqual(p['history_slots'],4);self.assertEqual(p['history_bytes'],295296)
    def test_08_old_forbidden_corner_not_bypassed(self):
        with self.assertRaises(ValueError):n.baseline.p2.allocation_plan(32,16,32)


class ArenaTests(unittest.TestCase):
    def test_09_actual_arena_bytes(self):
        for k in n.LEVELS:
            a=n.Arena(k,'near');self.assertEqual(a.storage.nbytes,n.allocation_plan(k)['replacement_arena_bytes'])
    def test_10_views_disjoint_and_owned_by_arena(self):
        a=n.Arena(8,'near');slots=(a.lift,a.product,a.mass,a.stiffness)
        for i,x in enumerate(slots):
            self.assertTrue(np.shares_memory(x,a.storage));self.assertFalse(x.flags.owndata)
            for y in slots[i+1:]:self.assertFalse(np.shares_memory(x,y))
    def test_11_lift_old_subspace_is_unchanged(self):
        c,f=synthetic_pair();a=n.Arena(8,'remote');a.fill(c,f)
        np.testing.assert_array_equal(a.lift[:128,:128],np.eye(128))
        for j in range(63):np.testing.assert_array_equal(a.lift[128+j,:159],.5*c['injection_map'][j//2])
    def test_12_all_additional_columns_independent(self):
        c,f=synthetic_pair()
        for k in n.LEVELS:
            a=n.Arena(k,'near');a.fill(c,f)
            self.assertEqual(np.linalg.matrix_rank(a.lift),159+k)
    def test_13_actual_nested_embedding_audit_all_branches(self):
        c,f=synthetic_pair()
        for branch in ('near','remote'):
            previous=()
            for k in n.LEVELS:
                a=n.Arena(k,branch);a.fill(c,f)
                self.assertEqual(a.nesting_audit(previous)['nested_embedding_absolute'],0.)
                previous=n.SELECTIONS[k][branch]
    def test_14_reject_non_nested_old_selection(self):
        c,f=synthetic_pair();a=n.Arena(2,'near');a.fill(c,f)
        with self.assertRaises(ValueError):a.nesting_audit((0,15))
    def test_15_project_matches_direct_products_without_changing_lift(self):
        c,f=synthetic_pair();rng=np.random.default_rng(4)
        m=rng.normal(size=(191,191));m=m.T@m+np.eye(191)
        f.update(M=m,K=2*m)
        a=n.Arena(8,'near');a.fill(c,f);b=a.lift.copy();expected=b.T@m@b
        a.nesting_audit(n.SELECTIONS[4]['near']);a.project(f)
        np.testing.assert_allclose(a.mass,expected,rtol=1e-12,atol=1e-12)
        np.testing.assert_allclose(a.stiffness,2*expected,rtol=1e-12,atol=1e-12)
        np.testing.assert_array_equal(a.lift,b)
    def test_16_changed_physics_rejected(self):
        c,f=synthetic_pair();f['density']=2.
        with self.assertRaises(ValueError):n.Arena(4,'near').fill(c,f)


class RingTests(unittest.TestCase):
    def setUp(self):self.h=n.Histories()
    def pair(self,value=1.):return data(self.h.times,value),data(self.h.dense_times,value)
    def test_17_only_four_histories_allocated(self):self.assertEqual(self.h.storage.nbytes,295296)
    def test_18_original_time_grids(self):
        np.testing.assert_array_equal(self.h.times,np.linspace(0,2,513))
        np.testing.assert_array_equal(self.h.dense_times,np.linspace(0,2,1025))
    def test_19_no_work_overwrite_before_comparison(self):
        self.h.put_work(*self.pair())
        with self.assertRaises(RuntimeError):self.h.put_work(*self.pair(2.))
    def test_20_no_unfinished_history_read(self):
        with self.assertRaises(RuntimeError):self.h.read('E')
    def test_21_branch_commit_does_not_overwrite_other_history(self):
        self.h.put_work(*self.pair());self.h.consume('seed_D')
        self.h.put_work(*self.pair(2.))
        np.testing.assert_array_equal(self.h.read('near')['eta'],np.ones(513))
        self.h.consume('near')
        np.testing.assert_array_equal(self.h.read('remote')['eta'],np.ones(513))
        np.testing.assert_array_equal(self.h.read('near')['eta'],np.full(513,2.))
        self.assertFalse(self.h.read('near')['eta'].flags.writeable)
    def test_22_nonfinite_or_moved_time_rejected(self):
        a,b=self.pair();a['eta'][0]=np.nan
        with self.assertRaises(ValueError):self.h.put_work(a,b)
        a,b=self.pair();a['time'][1]+=.001
        with self.assertRaises(ValueError):self.h.put_work(a,b)


class IncrementTests(unittest.TestCase):
    def test_23_denominator_is_always_fixed_E(self):
        t=np.linspace(0,2,5);a=data(t,2.);b=data(t,3.);e=data(t,10.)
        r=n.fixed_scale_increment(a,b,e,{'phase':0.},{'phase':0.})
        self.assertAlmostEqual(r['errors']['half_edge_flux']['relative'],.1)
        self.assertEqual(r['errors']['half_edge_flux']['fixed_E_scale'],10.)
    def test_24_no_time_alignment(self):
        t=np.arange(4.);a=data(t);b=data(t+.01);e=data(t)
        with self.assertRaises(ValueError):n.fixed_scale_increment(a,b,e,{'phase':0.},{'phase':0.})
    def test_25_zero_scale_handled_without_division(self):
        t=np.arange(4.);a=data(t,0.);b=data(t,0.);e=data(t,0.)
        self.assertEqual(n.fixed_scale_increment(a,b,e,{'phase':0.},{'phase':0.})['errors']['eta']['relative'],0.)
        b['eta'][0]=1.
        self.assertIsNone(n.fixed_scale_increment(a,b,e,{'phase':0.},{'phase':0.})['errors']['eta']['relative'])
    def test_26_nonfinite_input_rejected(self):
        t=np.arange(4.);a=data(t);b=data(t);e=data(t);b['eta'][0]=np.inf
        with self.assertRaises(ValueError):n.fixed_scale_increment(a,b,e,{'phase':0.},{'phase':0.})


class PhysicalTests(unittest.TestCase):
    def test_27_largest_level_retains_nonzero_initial_circulation_history(self):
        n.preflight();c=n.baseline.p2.build_quadratic_bridge(32,32,16,degree=3)
        f=n.baseline.p2.build_quadratic_bridge(32,32,32,degree=3)
        a=n.Arena(8,'near');a.fill(c,f);a.nesting_audit(n.SELECTIONS[4]['near'])
        loops=n._loops(c,a.selected);refs=n.staged.owned_references(c,c);del c;n.staged.assert_released(refs)
        a.project(f);model,audit=n._model(f,a,loops)
        rng=np.random.default_rng(3);q=rng.normal(size=167)*1e-8;v=loops@rng.normal(size=39)*1e-7
        initial=n.bridge.initial_state(model,q,v,initial_pressures=(1e-6,-2e-6))
        prep=n.pulse.prepare(model,initial);z,zd,_=n.pulse.modal_state(prep,np.linspace(0,2,17),n.pulse.Pulse())
        np.testing.assert_allclose((z@prep['modes'].T)[0],q,rtol=1e-9,atol=1e-16)
        momentum=(zd@prep['modes'].T)@model['M']@loops
        np.testing.assert_allclose(momentum,np.broadcast_to(momentum[0],momentum.shape),rtol=1e-9,atol=1e-16)
        self.assertEqual(np.sum(prep['lam']==0),39);self.assertEqual(np.sum(prep['lam']>0),128)


class SequentialTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Do not collect records while numerical jobs are live. Read only after
        # all streamed jobs have finished and their arenas have been released.
        with tempfile.TemporaryFile(mode='w+t') as out:
            with patch.object(n.staged.trace,'prepare_pair',side_effect=AssertionError('old contexts forbidden')),patch.object(
                n.staged.preceding,'prepare_details',side_effect=AssertionError('old details forbidden')),patch.object(
                n.staged,'ProjectionArena',side_effect=AssertionError('old arena must not coexist')),patch.object(
                n.staged,'CompactHistories',side_effect=AssertionError('old cache must not coexist')):
                for degree in (2,3):
                    for record in n.records(degree):
                        json.dump(record,out,allow_nan=False);out.write('\n');del record
            out.seek(0);cls.records=[json.loads(line) for line in out]
    def test_28_two_direction_results_reproduce_preceding_experiment(self):
        for r in self.records:
            if r['kind']=='baseline':
                expected=.0137884295481 if r['degree']==3 else .00745779206069
                self.assertAlmostEqual(r['comparisons']['513']['errors']['half_edge_flux']['relative'],expected,places=10)
            elif r['level']==2:
                expected={(2,'near'):.00534319097685,(2,'remote'):.00522509808166,
                          (3,'near'):.00798218323939,(3,'remote'):.0120633462821}[r['degree'],r['branch']]
                self.assertAlmostEqual(r['comparison_to_E']['513']['errors']['half_edge_flux']['relative'],expected,places=10)
    def test_29_all_levels_keep_controls_modes_and_fixed_reference(self):
        candidates=[r for r in self.records if r['kind']=='candidate'];self.assertEqual(len(candidates),12)
        for r in candidates:
            self.assertTrue(r['row']['controls_pass']);self.assertEqual(r['row']['circulation_modes'],31+r['level'])
            self.assertEqual(r['row']['positive_modes'],128);self.assertEqual(r['row']['nesting']['nested_embedding_absolute'],0.)
            self.assertFalse(r['original_D_E_relabelled']);self.assertFalse(r['continuum_error_certified'])
    def test_30_fixed_E_scales_and_streaming_metadata_budget(self):
        for degree in (2,3):
            baseline=next(r for r in self.records if r['kind']=='baseline' and r['degree']==degree)
            for r in self.records:
                if r['kind']!='candidate' or r['degree']!=degree:continue
                self.assertLessEqual(r['metadata_measured_bytes'],n.staged.METADATA_BYTES)
                for grid in ('513','1025'):
                    for field in n.pulse.OBSERVABLES:
                        self.assertEqual(r['increment_from_previous'][grid]['errors'][field]['fixed_E_scale'],
                            baseline['comparisons'][grid]['errors'][field]['scale'])
    def test_31_persistent_pass_is_not_monotone_or_false_plateau_certificate(self):
        chosen={(r['level'],r['branch']):r for r in self.records if r['kind']=='candidate' and r['degree']==3}
        for grid in ('513','1025'):
            near={k:chosen[k,'near']['comparison_to_E'][grid] for k in n.LEVELS}
            self.assertTrue(all(x['spatial_readouts_pass'] for x in near.values()))
            self.assertLess(near[4]['errors']['half_edge_flux']['relative'],near[8]['errors']['half_edge_flux']['relative'])
            self.assertLess(near[8]['errors']['half_edge_flux']['relative'],near[2]['errors']['half_edge_flux']['relative'])
            for k in (4,8):
                r=chosen[k,'remote']
                self.assertGreater(r['comparison_to_E'][grid]['errors']['half_edge_flux']['relative'],.01)
                self.assertLess(r['increment_from_previous'][grid]['errors']['half_edge_flux']['relative'],.01)


if __name__=='__main__':unittest.main()
