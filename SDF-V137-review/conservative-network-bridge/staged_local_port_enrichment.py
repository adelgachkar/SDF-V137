"""Sequential conservative, nonuniform P0-port enrichment; original files unchanged.

Four old nf*nc diagnostic buffers are REASSIGNED, not counted twice: the old
causal pair/detail contexts are never constructed in this execution path.
B and its product buffer need 2*nf*2 extra doubles; projected M/K fit the other
two old buffers. All old reservations remain. Four compact case histories and
64 KiB of new metadata are additionally charged. This is a planning policy,
NOT a bound on OS RSS, Python/BLAS allocator caches or Windows peak memory.
"""
import gc
import json
import sys
import weakref
import numpy as np
import causal_port_detail_trace as preceding

trace = preceding.trace
baseline = trace.baseline
pulse = trace.pulse
bridge = trace.bridge
MAX_BUDGET = baseline.p2.MAX_BUDGET
CASES = ('D', 'E', 'near', 'remote')
SELECTED = {'near': (7, 8), 'remote': (0, 15)}  # zero-based cells, receiver PLUS
FIELDS = ('time', *pulse.OBSERVABLES)
METADATA_BYTES = 64*1024


def allocation_plan(memory_budget=MAX_BUDGET):
    if type(memory_budget) is not int or not 0 < memory_budget <= MAX_BUDGET:
        raise ValueError('Integer budget in 1..512 MiB required; no raised cap')
    old = preceding.allocation_plan(memory_budget)
    nc = old['previous_plan']['existing_case_plans']['D']['coordinates']
    nf = old['previous_plan']['existing_case_plans']['E']['coordinates']
    n = nc+2
    old_slots = 4*nf*nc*8
    # Two extended rectangular slots; square slots keep their OLD capacity.
    arena = 8*(2*nf*n+2*nf*nc)
    histories = len(CASES)*(513+1025)*len(FIELDS)*8
    extra = arena-old_slots+histories+METADATA_BYTES
    required = old['working_set_policy_bytes']+extra
    if n*n > nf*nc:
        raise ValueError('Candidate square matrix does not fit old static slot')
    if required > memory_budget:
        raise ValueError('Staged enrichment exceeds budget BEFORE arrays or assembly')
    return dict(memory_budget_bytes=memory_budget,
        retained_previous_policy_bytes=old['working_set_policy_bytes'],
        old_four_map_slots_bytes=old_slots, replacement_arena_bytes=arena,
        arena_extension_bytes=arena-old_slots, retained_histories_bytes=histories,
        metadata_reservation_bytes=METADATA_BYTES, additional_bytes=extra,
        working_set_policy_bytes=required, headroom_bytes=memory_budget-required,
        coarse_size=nc, fine_size=nf, candidate_size=n,
        phases=['D reference', 'E reference', 'near candidate', 'remote candidate', 'comparison'],
        old_causal_contexts_coexist=False, candidate_uses_two_model_envelope=True,
        operating_system_memory_guaranteed=False)


def _metadata_size(value, seen=None):
    seen = set() if seen is None else seen
    if id(value) in seen:
        return 0
    seen.add(id(value))
    if isinstance(value, np.ndarray):
        raise ValueError('Metadata may not hide numeric arrays outside the declared arenas')
    size = sys.getsizeof(value)
    if isinstance(value, dict):
        size += sum(_metadata_size(k, seen)+_metadata_size(v, seen) for k, v in value.items())
    elif isinstance(value, (tuple, list, set)):
        size += sum(_metadata_size(v, seen) for v in value)
    return size


def array_references(value, found=None):
    """Weak references only: no ndarray can be kept alive by the lifetime guard."""
    found = {} if found is None else found
    if isinstance(value, np.ndarray):
        found[id(value)] = weakref.ref(value)
    elif isinstance(value, dict):
        for v in value.values():
            array_references(v, found)
    elif isinstance(value, (tuple, list)):
        for v in value:
            array_references(v, found)
    return list(found.values())


def owned_references(value, model):
    # The old lru_cache intentionally retains immutable mesh geometry. It is
    # STILL charged to the full old reservation, NEVER counted as reclaimed.
    cached = bridge.base._mesh(float(model['edge']), model['gap_n'], 4)[0]
    if model['gap_nodes'] is not cached:
        raise RuntimeError('Unexpected persistent geometry ownership')
    return [r for r in array_references(value) if r() is not cached]


def assert_released(references):
    gc.collect()
    if any(r() is not None for r in references):
        raise RuntimeError('An earlier model/workspace ndarray is still referenced; next phase forbidden')


class ProjectionArena:
    """All four disjoint views persist together; scratch is reused sequentially.

    No old T/lifted_modes/mass_modes/stiffness_modes arrays coexist with this
    arena. No full coarse/fine mode pair is prepared by a candidate job.
    """
    def __init__(self, memory_budget=MAX_BUDGET):
        self.plan = allocation_plan(memory_budget)  # BEFORE np.empty
        nf = self.plan['fine_size']; nc = self.plan['coarse_size']; n = nc+2
        self.storage = np.empty(self.plan['replacement_arena_bytes']//8)
        a = nf*n; b = nf*nc
        self.lift = self.storage[:a].reshape(nf, n)
        self.product = self.storage[a:2*a].reshape(nf, n)
        self.mass = self.storage[2*a:2*a+n*n].reshape(n, n)
        self.stiffness = self.storage[2*a+b:2*a+b+n*n].reshape(n, n)
        self.state = 'empty'

    def fill_lift(self, coarse, fine, selected):
        if self.state != 'empty':
            raise RuntimeError('A populated projection arena cannot be reused for another candidate')
        selected = tuple(selected)
        if selected not in SELECTED.values():
            raise ValueError('Only the predeclared matched near/remote selections are allowed')
        if any(type(j) is not int for j in selected):
            raise ValueError('Integer cell labels required')
        if (coarse['size'], fine['size'], coarse['receiver_n'], fine['receiver_n'],
                coarse['n'], fine['n']) != (159, 191, 64, 64, 16, 32):
            raise ValueError('Fixed nested P2 D/E dimensions required')
        if coarse.get('receiver_order') != 2 or fine.get('receiver_order') != 2:
            raise ValueError('Both receivers must be P2')
        keys = ('gap_n', 'edge', 'degree', 'closure_fraction', 'density', 'solid_mass', 'solid_stiffness')
        if any(coarse[k] != fine[k] for k in keys) or any(
                c[k] != f[k] for c, f in zip(coarse['lines'], fine['lines'])
                for k in ('area', 'bulk_modulus', 'side')):
            raise ValueError('Identical physical coefficients and geometry required')
        self.lift.fill(0.)
        np.fill_diagonal(self.lift[:128, :128], 1.)
        for k in range(63):
            np.multiply(coarse['injection_map'][k//2], .5, out=self.lift[128+k, :159])
        for col, cell in enumerate(selected, 159):
            self.lift[128+2*cell, col] = 1.
            self.lift[128+2*cell+1, col] = -1.
        self.state = 'lift'

    def project(self, mass, stiffness):
        if self.state != 'lift':
            raise RuntimeError('Fill the lift exactly once before matrix projection')
        if mass.shape != (191, 191) or stiffness.shape != (191, 191):
            raise ValueError('Fine matrices must have the declared shape')
        for source, target in ((mass, self.mass), (stiffness, self.stiffness)):
            np.matmul(source, self.lift, out=self.product)
            np.matmul(self.lift.T, self.product, out=target)
            # No uncharged square symmetry copy: reuse dead product scratch.
            square = self.product[:161]
            np.add(target, target.T, out=square)
            np.multiply(square, .5, out=target)
        self.state = 'projected'


class CompactHistories:
    def __init__(self, memory_budget=MAX_BUDGET):
        self.plan = allocation_plan(memory_budget)  # BEFORE numeric allocation
        self.storage = np.empty((4, 1538, len(FIELDS)))
        self.valid = set()
        for i in range(513):
            self.storage[:, i, 0] = i/256
        for i in range(1025):
            self.storage[:, 513+i, 0] = i/512

    @property
    def times(self):
        return self.storage[0, :513, 0]

    @property
    def dense_times(self):
        return self.storage[0, 513:, 0]

    def store(self, case, normal, dense):
        if case not in CASES or case in self.valid:
            raise ValueError('Unknown or already populated case')
        slot = CASES.index(case)
        for source, dest in ((normal, self.storage[slot, :513]), (dense, self.storage[slot, 513:])):
            if not np.array_equal(source['time'], dest[:, 0]):
                raise ValueError('Exact original observation times required; no resampling')
            for j, field in enumerate(FIELDS):
                a = np.asarray(source[field])
                if a.shape != (len(dest),) or not np.isfinite(a).all():
                    raise ValueError('Finite complete readout required: '+field)
                np.copyto(dest[:, j], a)
        self.valid.add(case)

    def read(self, case, dense=False):
        if case not in self.valid:
            raise ValueError('Requested case has not finished')
        block = (self.storage[CASES.index(case), 513:] if dense else
                 self.storage[CASES.index(case), :513])
        result = {}
        for j, field in enumerate(FIELDS):
            result[field] = block[:, j].view()
            result[field].flags.writeable = False
        return result


def _active_ports(selected):
    """Exact total-volume P0 prolongation P and pair-total restriction R.

    Unsplit cells are genuine coarse P0 trial functions, not post-hoc pressure
    smoothing. P.T is their work-dual pressure map, as in the old D/E audit.
    """
    groups = []
    for j in range(32):
        groups.extend([(2*j,), (2*j+1,)] if j in selected else [(2*j, 2*j+1)])
    p = np.zeros((64, len(groups))); r = np.zeros((len(groups), 64))
    for k, group in enumerate(groups):
        for j in group:
            p[j, k] = 1/len(group); r[k, j] = 1.
    # Fixed choices refine one plus-side cell on EACH side of the fixed cut.
    cut = next(i for i, group in enumerate(groups) if group[0] == 16)
    if cut != 9 or len(groups) != 34 or any(g[0] < 32 <= g[-1] for g in groups):
        raise RuntimeError('Active ports do not preserve the fixed half-edge boundary')
    return p, r, groups


def _new_loops(coarse, selected):
    out = np.zeros((161, 33))
    np.copyto(out[:159, :31], coarse['loop_basis'])
    for k, j in enumerate(selected):
        center = 4*j+2
        out[center-1:center+2, 31+k] = (.5, 1., .5)
        out[159+k, 31+k] = 1.
    return out


def _projected_model(fine, arena, loops, selected):
    if arena.state != 'projected':
        raise RuntimeError('Candidate matrices not ready')
    b = arena.lift
    p, r, groups = _active_ports(selected)
    model = dict(fine)  # Shared geometry/factor, not a second copy of the gap.
    model.update(size=161, n=18, port_counts=(18, 16), port_groups=groups,
        M=arena.mass, K=arena.stiffness, M_gap=b.T@fine['M_gap']@b,
        loop_basis=loops, injection_map=r@fine['injection_map']@b,
        gap_trace=fine['gap_trace']@p,
        inlet_basis=[fine['inlet_basis'][0]@p[:32, :18],
                     fine['inlet_basis'][1]@p[32:, 18:]],
        strains=[x@b for x in fine['strains']],
        line_maps=[x@b for x in fine['line_maps']],
        content_vectors=[b.T@x for x in fine['content_vectors']],
        gap_loading=fine['gap_loading']@b, gap_potentials=fine['gap_potentials']@b,
        nonuniform_ports=True,
        allocation=dict(arena.plan, coordinates=161, nonuniform_port_counts=[18, 16]),
        scope='n=plus-port count ONLY; use declared unequal port_counts, not uniform-grid assemblers.')
    # These inherited maps have fine-space coordinate domains and are NOT
    # part of the supported candidate interface; do not advertise stale maps.
    model.pop('seed_prolongation', None)
    model.pop('gap_coordinate_embedding', None)
    model['raw_symmetry'] = dict(M=dict(absolute=0., relative=0.),
                                 K=dict(absolute=0., relative=0.))
    identity = float(np.max(abs(p@model['injection_map']-fine['injection_map']@b)))
    half = float(np.max(abs(model['injection_map'][:9].sum(axis=0)-
                            fine['injection_map'][:16].sum(axis=0)@b)))
    strain = max(float(np.max(abs(s@loops))) for s in model['strains'])
    pressure_dual = float(np.max(abs(baseline.pressure_operator(model)-
                                     p.T@baseline.pressure_operator(fine)@b)))
    if max(identity, half) > 1e-13 or strain > 1e-11 or pressure_dual > 1e-12:
        raise RuntimeError('Nonuniform port nesting/functional/kernel/pressure-dual audit failed')
    audit = dict(injection_lift_absolute=identity, half_edge_pullback_absolute=half,
        circulation_strain_absolute=strain, pressure_dual_absolute=pressure_dual,
        circulation_modes_expected=33, original_circulations_retained=31,
        port_counts=[18, 16], fixed_cut_active_plus_ports=9,
        all_port_boundaries_align_P2_elements=True)
    return model, audit


def _reference_job(case, degree, times, dense_times, memory_budget):
    ne, ports = baseline.CONFIGURATIONS[case]
    model = baseline.p2.build_quadratic_bridge(32, ne, ports, degree=degree, memory_budget=memory_budget)
    prepared = pulse.prepare(model)
    refs = owned_references(prepared, model)
    compact, dense, row = trace._compact_case(prepared, times, dense_times, pulse.Pulse())
    return compact, dense, row, refs


def _candidate_job(case, degree, times, dense_times, memory_budget):
    # Full plan checked again BEFORE either old builder.
    allocation_plan(memory_budget)
    coarse = baseline.p2.build_quadratic_bridge(32, 32, 16, degree=degree, memory_budget=memory_budget)
    fine = baseline.p2.build_quadratic_bridge(32, 32, 32, degree=degree, memory_budget=memory_budget)
    arena = ProjectionArena(memory_budget)
    arena.fill_lift(coarse, fine, SELECTED[case])
    loops = _new_loops(coarse, SELECTED[case])
    old_refs = owned_references(coarse, coarse)
    del coarse
    assert_released(old_refs)  # No third physical model during candidate construction.
    arena.project(fine['M'], fine['K'])
    model, audit = _projected_model(fine, arena, loops, SELECTED[case])
    prepared = pulse.prepare(model)
    if np.sum(prepared['lam'] == 0) != 33 or np.sum(prepared['lam'] > 0) != 128:
        raise RuntimeError('Candidate lost a declared circulation/positive direction')
    refs = owned_references([fine, model, prepared, vars(arena)], fine)
    compact, dense, row = trace._compact_case(prepared, times, dense_times, pulse.Pulse())
    row.update(embedding_audit=audit, old_coarse_private_arrays_released_before_projection=True)
    return compact, dense, row, refs


def study(degree=3, memory_budget=MAX_BUDGET, retained_metadata=()):
    if type(degree) is not int or degree not in (2, 3):
        raise ValueError('Predeclared u^2/u^3 fixtures only')
    plan = allocation_plan(memory_budget)  # BEFORE histories, arenas, models.
    if _metadata_size([plan, retained_metadata]) > METADATA_BYTES:
        raise ValueError('Retained metadata exceeds fixed reservation BEFORE any allocation or assembly')
    cache = CompactHistories(memory_budget); rows = {}; released = []
    metadata_peak = 0
    for case in CASES:
        assert_released(released)
        job = _reference_job if case in ('D', 'E') else _candidate_job
        compact, dense, row, released = job(case, degree, cache.times, cache.dense_times, memory_budget)
        cache.store(case, compact, dense)
        rows[case] = row
        del compact, dense, row
        assert_released(released)
        metadata_peak = max(metadata_peak, _metadata_size([plan, rows, released, cache.valid, retained_metadata]))
        if metadata_peak > METADATA_BYTES:
            raise RuntimeError('New controller metadata exceeded its fixed 64 KiB reservation')
    comparisons = {}
    for dense in (False, True):
        comparisons['1025' if dense else '513'] = {
            key: pulse.compare(cache.read(key, dense), cache.read('E', dense),
                               rows[key]['phase'], rows['E']['phase'])
            for key in ('D', 'near', 'remote')}
    controls = {}
    for case, row in rows.items():
        d = row['diagnostics']
        power_scale = float(np.max(abs(cache.read(case)['port_power'])))
        d['gap_power_identity_relative'] = (d['gap_power_identity_absolute']/power_scale
            if power_scale else (0. if d['gap_power_identity_absolute'] == 0. else float('inf')))
        # Reuse the stricter checks already present in the old P2/refinement
        # tests, as well as the unchanged public 1%/.01-rad acceptance rule.
        controls[case] = bool(d['energy_work_relative'] <= 1e-9 and
            d['work_refinement_relative'] <= 1e-9 and
            row['phase_quadrature_change'] is not None and row['phase_quadrature_change'] <= 1e-8 and
            d['half_flux_recovery_relative'] <= 1e-11 and
            d['pressure_match_absolute'] <= 1e-9*d['pressure_scale'] and
            d['global_volume_rate_residual'] <= 1e-17 and d['content_identity_absolute'] <= 1e-17 and
            d['gap_power_identity_relative'] <= 1e-9 and d['mechanical_force_identity_absolute'] <= 1e-13)
    result = dict(degree=degree, allocation=plan, rows=rows, comparisons=comparisons,
        controls_pass=controls, all_controls_pass=all(controls.values()),
        phase_order=CASES, all_prior_nonpersistent_arrays_released=True,
        cached_geometry_retained_and_still_reserved=True,
        selections_zero_based={k:list(v) for k,v in SELECTED.items()},
        original_D_E_pass=comparisons['513']['D']['spatial_readouts_pass'],
        continuum_error_certified=False, physical_curtain_law_validated=False,
        original_pair_relabelled_as_pass=False, damping_filter_reset_or_extra_source=False,
        space_tolerance=pulse.SPACE_TOLERANCE, phase_tolerance=pulse.PHASE_TOLERANCE,
        force_amplitude=1e-4, force_duration=1., observation_count=513, dense_observation_count=1025)
    metadata_peak = max(metadata_peak, _metadata_size([result, released, cache.valid, retained_metadata]))
    if metadata_peak > METADATA_BYTES:
        raise RuntimeError('Final comparison metadata exceeds its fixed reservation')
    result['metadata_peak_check_bytes'] = metadata_peak
    return result


def studies(memory_budget=MAX_BUDGET):
    allocation_plan(memory_budget)
    results = []
    for degree in (2, 3):
        result = study(degree, memory_budget, retained_metadata=results)
        results.append(result)
    return dict(studies=results)


if __name__ == '__main__':
    print(json.dumps(studies(), indent=2, allow_nan=False))
