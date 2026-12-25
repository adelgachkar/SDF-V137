"""Fixed 2/4/8-direction nested near/remote study on the UNCHANGED E grid.

Preserves the entire preceding staged reservation. Four history slots are a
ring: E, previous-near, previous-remote, work. Compare BEFORE overwriting a
previous history. This discards no history inside any independent IVP.
Results stream one native-metadata record at a time; callers must not collect
records during the solve if they wish to retain this controller's policy.
"""
import json
import sys
import numpy as np
import staged_local_port_enrichment as staged

baseline = staged.baseline
pulse = staged.pulse
bridge = staged.bridge
LEVELS = (2, 4, 8)
SELECTIONS = {
    2: {'near': (7, 8), 'remote': (0, 15)},
    4: {'near': (6, 7, 8, 9), 'remote': (0, 1, 14, 15)},
    8: {'near': tuple(range(4, 12)), 'remote': tuple(range(4))+tuple(range(12, 16))}}
SLOTS = {'E': 0, 'near': 1, 'remote': 2, 'work': 3}


def allocation_plan(level=8, memory_budget=staged.MAX_BUDGET):
    if type(level) is not int or level not in LEVELS:
        raise ValueError('Only predeclared 2/4/8-direction levels allowed')
    old = staged.allocation_plan(memory_budget)
    nf = old['fine_size']; nc = old['coarse_size']; n = nc+level
    extension = 2*nf*(level-2)*8
    total = old['working_set_policy_bytes']+extension
    if n*n > nf*nc:
        raise ValueError('Candidate square buffers exceed preceding slots')
    if total > memory_budget:
        raise ValueError('Nested plan exceeds budget BEFORE allocation or assembly')
    for branch in ('near', 'remote'):
        selected = SELECTIONS[level][branch]
        if len(selected) != level or sum(j < 8 for j in selected) != level//2:
            raise RuntimeError('Unbalanced or unmatched declared port selection')
        for smaller in LEVELS:
            if smaller < level and not set(SELECTIONS[smaller][branch]).issubset(selected):
                raise RuntimeError('Declared trial spaces are not nested')
    return dict(level=level, memory_budget_bytes=memory_budget,
        retained_staged_policy_bytes=old['working_set_policy_bytes'],
        additional_rectangular_bytes=extension, working_set_policy_bytes=total,
        headroom_bytes=memory_budget-total, candidate_size=n, fine_size=nf, coarse_size=nc,
        replacement_arena_bytes=old['replacement_arena_bytes']+extension,
        history_bytes=old['retained_histories_bytes'], metadata_bytes=staged.METADATA_BYTES,
        old_square_slot_doubles=nf*nc, fixed_reference='E', history_slots=4,
        operating_system_peak_memory_guaranteed=False)


def preflight(memory_budget=staged.MAX_BUDGET):
    return {k: allocation_plan(k, memory_budget) for k in LEVELS}


class Arena:
    def __init__(self, level, branch, memory_budget=staged.MAX_BUDGET):
        self.plan = allocation_plan(level, memory_budget)
        if branch not in ('near', 'remote'):
            raise ValueError('Declared near/remote branch required')
        self.level=level; self.branch=branch; self.selected=SELECTIONS[level][branch]
        n=self.plan['candidate_size'];nf=self.plan['fine_size'];nc=self.plan['coarse_size']
        self.storage=np.empty(self.plan['replacement_arena_bytes']//8)
        rect=nf*n; old=nf*nc
        self.lift=self.storage[:rect].reshape(nf,n)
        self.product=self.storage[rect:2*rect].reshape(nf,n)
        self.mass=self.storage[2*rect:2*rect+n*n].reshape(n,n)
        self.stiffness=self.storage[2*rect+old:2*rect+old+n*n].reshape(n,n)
        self.state='empty'

    def fill(self, coarse, fine):
        if self.state != 'empty':raise RuntimeError('Arena is single-candidate only')
        if (coarse['size'],fine['size'],coarse['receiver_n'],fine['receiver_n'],
                coarse['n'],fine['n'],coarse.get('receiver_order'),fine.get('receiver_order')) != (159,191,64,64,16,32,2,2):
            raise ValueError('Unchanged physical D/E P2 spaces required')
        if any(coarse[k] != fine[k] for k in ('gap_n','edge','degree','closure_fraction','density','solid_mass','solid_stiffness')) or any(
            c[k] != f[k] for c,f in zip(coarse['lines'],fine['lines']) for k in ('area','bulk_modulus','side')):
            raise ValueError('Identical geometry and physical coefficients required')
        self.lift.fill(0.);np.fill_diagonal(self.lift[:128,:128],1.)
        for j in range(63):np.multiply(coarse['injection_map'][j//2],.5,out=self.lift[128+j,:159])
        for col,j in enumerate(self.selected,159):
            self.lift[128+2*j,col]=1.;self.lift[128+2*j+1,col]=-1.
        self.state='lift'

    def nesting_audit(self, older=()):
        if self.state != 'lift':raise RuntimeError('Nesting audit precedes projection')
        if not set(older).issubset(self.selected):raise ValueError('Previous space is not contained')
        nprev=159+len(older)
        # Square M is still unpopulated: use its first columns as an embedding.
        q=self.mass[:,:nprev];q.fill(0.);np.fill_diagonal(q[:159,:159],1.)
        for i,j in enumerate(older):q[159+self.selected.index(j),159+i]=1.
        out=self.product[:,:nprev]
        np.matmul(self.lift,q,out=out)
        np.subtract(out[:,:159],self.lift[:,:159],out=out[:,:159])
        for i,j in enumerate(older):
            out[128+2*j,159+i]-=1.;out[128+2*j+1,159+i]+=1.
        error=float(np.max(abs(out)))
        if error > 1e-13:raise RuntimeError('Nested embedding failed')
        return dict(previous_size=nprev,new_size=self.plan['candidate_size'],
                    nested_embedding_absolute=error)

    def project(self, fine):
        if self.state != 'lift':raise RuntimeError('Fill/audit before projection')
        n=self.plan['candidate_size']
        for source,target in ((fine['M'],self.mass),(fine['K'],self.stiffness)):
            np.matmul(source,self.lift,out=self.product)
            np.matmul(self.lift.T,self.product,out=target)
            scratch=self.product[:n]
            np.add(target,target.T,out=scratch);np.multiply(scratch,.5,out=target)
        self.state='projected'


class Histories:
    def __init__(self, memory_budget=staged.MAX_BUDGET):
        preflight(memory_budget)  # ALL levels before allocating even the cache.
        self.storage=np.empty((4,1538,len(staged.FIELDS)));self.valid=set()
        for i in range(513):self.storage[:,i,0]=i/256
        for i in range(1025):self.storage[:,513+i,0]=i/512

    @property
    def times(self):return self.storage[0,:513,0]
    @property
    def dense_times(self):return self.storage[0,513:,0]

    def put_work(self, compact, dense):
        if 'work' in self.valid:raise RuntimeError('Previous work must be consumed before overwrite')
        for source,dest in ((compact,self.storage[3,:513]),(dense,self.storage[3,513:])):
            if not np.array_equal(source['time'],dest[:,0]):raise ValueError('No changed observation times')
            for j,k in enumerate(staged.FIELDS):
                a=np.asarray(source[k])
                if a.shape != (len(dest),) or not np.isfinite(a).all():raise ValueError('Complete finite readouts required')
                np.copyto(dest[:,j],a)
        self.valid.add('work')

    def consume(self, target):
        if 'work' not in self.valid or target not in ('E','near','remote','seed_D'):
            raise RuntimeError('A completed work history and a declared target are required')
        targets=('near','remote') if target=='seed_D' else (target,)
        for name in targets:
            np.copyto(self.storage[SLOTS[name]],self.storage[3]);self.valid.add(name)
        self.valid.remove('work')

    def read(self, slot, dense=False):
        if slot not in self.valid:raise RuntimeError('History is not populated')
        x=self.storage[SLOTS[slot],513:] if dense else self.storage[SLOTS[slot],:513]
        result={}
        for j,k in enumerate(staged.FIELDS):
            result[k]=x[:,j].view();result[k].flags.writeable=False
        return result


def _ports(selected):
    groups=[]
    for j in range(32):groups.extend([(2*j,),(2*j+1,)] if j in selected else [(2*j,2*j+1)])
    plus=16+len(selected);cut=plus//2
    if groups[cut][0]!=16 or groups[plus][0]!=32:raise RuntimeError('Port groups moved fixed boundaries')
    p=np.zeros((64,len(groups)));r=np.zeros((len(groups),64))
    for i,g in enumerate(groups):
        for j in g:p[j,i]=1/len(g);r[i,j]=1.
    return p,r,groups


def _loops(coarse, selected):
    k=len(selected);out=np.zeros((159+k,31+k));np.copyto(out[:159,:31],coarse['loop_basis'])
    for i,j in enumerate(selected):
        center=4*j+2;out[center-1:center+2,31+i]=(.5,1.,.5);out[159+i,31+i]=1.
    return out


def _model(fine, arena, loops):
    if arena.state!='projected':raise RuntimeError('Unprojected candidate')
    b=arena.lift;n=arena.plan['candidate_size'];plus=16+arena.level
    p,r,groups=_ports(arena.selected)
    model=dict(fine)
    model.update(size=n,n=plus,port_counts=(plus,16),port_groups=groups,
        M=arena.mass,K=arena.stiffness,M_gap=b.T@fine['M_gap']@b,loop_basis=loops,
        injection_map=r@fine['injection_map']@b,gap_trace=fine['gap_trace']@p,
        inlet_basis=[fine['inlet_basis'][0]@p[:32,:plus],fine['inlet_basis'][1]@p[32:,plus:]],
        strains=[x@b for x in fine['strains']],line_maps=[x@b for x in fine['line_maps']],
        content_vectors=[b.T@x for x in fine['content_vectors']],
        gap_loading=fine['gap_loading']@b,gap_potentials=fine['gap_potentials']@b,
        nonuniform_ports=True,allocation=arena.plan,
        scope='Nonuniform subset of E; n is PLUS count only, not a uniform-grid builder input.')
    model.pop('seed_prolongation',None);model.pop('gap_coordinate_embedding',None)
    model['raw_symmetry']=dict(M=dict(absolute=0.,relative=0.),K=dict(absolute=0.,relative=0.))
    inj=float(np.max(abs(p@model['injection_map']-fine['injection_map']@b)))
    half=float(np.max(abs(model['injection_map'][:plus//2].sum(axis=0)-fine['injection_map'][:16].sum(axis=0)@b)))
    strain=max(float(np.max(abs(x@loops))) for x in model['strains'])
    dual=float(np.max(abs(baseline.pressure_operator(model)-p.T@baseline.pressure_operator(fine)@b)))
    if max(inj,half)>1e-13 or strain>1e-11 or dual>1e-12:
        raise RuntimeError('Physical nested-port audit failed')
    return model,dict(injection_absolute=inj,half_edge_absolute=half,circulation_strain_absolute=strain,
        pressure_dual_absolute=dual,original_circulations_retained=31,port_counts=[plus,16],
        all_boundaries_align_existing_P2=True)


def _candidate_job(degree,level,branch,times,dense_times,budget):
    allocation_plan(level,budget)
    coarse=baseline.p2.build_quadratic_bridge(32,32,16,degree=degree,memory_budget=budget)
    fine=baseline.p2.build_quadratic_bridge(32,32,32,degree=degree,memory_budget=budget)
    arena=Arena(level,branch,budget);arena.fill(coarse,fine)
    previous=LEVELS[LEVELS.index(level)-1] if level!=2 else None
    audit=arena.nesting_audit(SELECTIONS[previous][branch] if previous else ())
    loops=_loops(coarse,arena.selected)
    refs=staged.owned_references(coarse,coarse);del coarse;staged.assert_released(refs)
    arena.project(fine);model,physical=_model(fine,arena,loops)
    prepared=pulse.prepare(model)
    if np.sum(prepared['lam']==0)!=31+level or np.sum(prepared['lam']>0)!=128:
        raise RuntimeError('Lost circulation/positive mode')
    refs=staged.owned_references([fine,model,prepared,vars(arena)],fine)
    compact,dense,row=staged.trace._compact_case(prepared,times,dense_times,pulse.Pulse())
    row.update(nesting=audit,embedding_audit=physical)
    return compact,dense,row,refs


def _controls(row, trace):
    d=row['diagnostics'];scale=float(np.max(abs(trace['port_power'])))
    relative=d['gap_power_identity_absolute']/scale if scale else (0. if d['gap_power_identity_absolute']==0 else float('inf'))
    d['gap_power_identity_relative']=relative
    return bool(d['energy_work_relative']<=1e-9 and d['work_refinement_relative']<=1e-9 and
        d['pressure_match_absolute']<=1e-9*d['pressure_scale'] and d['content_identity_absolute']<=1e-17 and
        d['global_volume_rate_residual']<=1e-17 and d['half_flux_recovery_relative']<=1e-11 and
        relative<=1e-9 and d['mechanical_force_identity_absolute']<=1e-13 and
        row['phase_quadrature_change'] is not None and row['phase_quadrature_change']<=1e-8)


def fixed_scale_increment(previous,current,reference,previous_phase,current_phase):
    errors={}
    for name in pulse.OBSERVABLES:
        if not (previous[name].shape==current[name].shape==reference[name].shape):raise ValueError('Same history shapes required')
        if not all(np.isfinite(x[name]).all() for x in (previous,current,reference)):
            raise ValueError('Finite histories required')
        if not (np.array_equal(previous['time'],current['time']) and np.array_equal(current['time'],reference['time'])):
            raise ValueError('Same original times required')
        absolute=float(np.max(abs(current[name]-previous[name])));scale=float(np.max(abs(reference[name])))
        relative=absolute/scale if scale else (0. if absolute==0 else None)
        errors[name]=dict(absolute=absolute,relative=relative,fixed_E_scale=scale)
    a=previous_phase['phase'];b=current_phase['phase']
    phase=pulse.wrapped_phase_difference(a,b) if a is not None and b is not None else None
    ok=all(v['relative'] is not None and v['relative']<=pulse.SPACE_TOLERANCE for v in errors.values())
    return dict(errors=errors,phase_change=phase,fixed_reference_scale='E',
        all_readout_changes_within_original_threshold=bool(ok and phase is not None and phase<=pulse.PHASE_TOLERANCE))


def records(degree=3,memory_budget=staged.MAX_BUDGET):
    if type(degree) is not int or degree not in (2,3):raise ValueError('Original u2/u3 fixtures only')
    plans=preflight(memory_budget)  # All levels BEFORE numeric allocation/builders.
    cache=Histories(memory_budget);released=[];phase={};reference_phase=None
    for case in ('D','E'):
        staged.assert_released(released)
        compact,dense,row,released=staged._reference_job(case,degree,cache.times,cache.dense_times,memory_budget)
        cache.put_work(compact,dense);del compact,dense;staged.assert_released(released)
        row['controls_pass']=_controls(row,cache.read('work'))
        if case=='D':
            phase={'near':row['phase'],'remote':row['phase']};drow=row;cache.consume('seed_D')
        else:
            reference_phase=row['phase'];cache.consume('E')
            baseline_record=dict(degree=degree,kind='baseline',D=drow,E=row,plans=plans,
                comparisons={str(n):pulse.compare(cache.read('near',n==1025),cache.read('E',n==1025),
                    drow['phase'],reference_phase) for n in (513,1025)})
            _check_metadata([baseline_record,released,phase,cache.valid])
            yield baseline_record
            del baseline_record,drow
        del row
    for level in LEVELS:
        for branch in ('near','remote'):
            staged.assert_released(released)
            compact,dense,row,released=_candidate_job(degree,level,branch,cache.times,cache.dense_times,memory_budget)
            cache.put_work(compact,dense);del compact,dense;staged.assert_released(released)
            row['controls_pass']=_controls(row,cache.read('work'))
            comparisons={};increments={}
            for count in (513,1025):
                dense=count==1025
                comparisons[str(count)]=pulse.compare(cache.read('work',dense),cache.read('E',dense),row['phase'],reference_phase)
                increments[str(count)]=fixed_scale_increment(cache.read(branch,dense),cache.read('work',dense),
                    cache.read('E',dense),phase[branch],row['phase'])
            record=dict(degree=degree,kind='candidate',level=level,branch=branch,
                selected_cells_one_based=[j+1 for j in SELECTIONS[level][branch]],row=row,
                comparison_to_E=comparisons,increment_from_previous=increments,
                original_D_E_relabelled=False,continuum_error_certified=False,
                no_history_truncation_reset_damping_or_filter=True)
            record['metadata_measured_bytes']=_check_metadata([record,plans,released,phase,reference_phase,cache.valid])
            phase[branch]=row['phase'];cache.consume(branch)
            yield record  # Only scalar/native metadata escapes; no numeric histories.
            del record,row,comparisons,increments
    staged.assert_released(released)


def _check_metadata(value):
    size=staged._metadata_size(value)
    if size>staged.METADATA_BYTES:raise RuntimeError('Streaming metadata exceeded its unchanged 64 KiB reservation')
    return size


if __name__=='__main__':
    preflight()
    for degree in (2,3):
        for record in records(degree):
            json.dump(record,sys.stdout,allow_nan=False);sys.stdout.write('\n')
            del record
