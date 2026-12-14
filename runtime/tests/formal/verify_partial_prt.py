"""Independent bounded partial-PRT transition models, not a Rust/GPU proof.

Normal runs validate the manually reviewed frozen source association in
partial-prt-source-bindings.json. --abstract-only checks formulas without reading
or hashing production sources. Solver results never establish that association
and never prove the Rust implementation.

Finite layout: four four-byte pages, eight two-byte texels, an arbitrary texel
permutation, three physical backings/owners/groups, and a three-request FIFO.
The complete-element CLIP arithmetic uses the full 64-bit address domain.
The additional native byte-page lemmas also use 64-bit addresses, for blocks
256/4096/65536 and page bits 12..16 under explicitly supplied valid-layout
alignment/common-placement/nonoverflow premises. They do not extract constructors.
Native paging, failure codes, tiling equations, Rc/Weak implementation, memory
ordering, scheduling fairness and real GPU progress are outside these formulas.
"""
from pathlib import Path
import argparse
import hashlib
import json
import platform
import re
import sys
import time

import z3 as z


PAGES = 4
PAGE = 4
BYTES = PAGES * PAGE
TEXEL = 2
TEXELS = BYTES // TEXEL
BACKINGS = OWNERS = GROUPS = 3
GRANULE = 16


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_identity(path):
    """Source-only CRLF-to-LF association; sha() for every artifact stays raw."""
    raw=path.read_bytes()
    return dict(canonical_sha256=hashlib.sha256(raw.replace(b'\r\n',b'\n')).hexdigest(),
                raw_sha256=hashlib.sha256(raw).hexdigest())


def bit(mask, at):
    return z.Extract(at, at, mask) == 1


def bv_mask(flags):
    return z.Sum([z.If(flag, 1 << i, 0) for i, flag in enumerate(flags)])


def count(flags):
    return z.Sum([z.If(flag, 1, 0) for flag in flags])


def subset(a, b):
    return a & ~b == 0


def select(values, index):
    """Finite selection; every caller constrains index to the represented domain."""
    result = values[-1]
    for i in reversed(range(len(values) - 1)):
        result = z.If(index == i, values[i], result)
    return result


def evaluated(model, value):
    if isinstance(value, dict):
        return {key: evaluated(model, item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [evaluated(model, item) for item in value]
    value = model.eval(value, model_completion=True)
    if z.is_bv_value(value) or z.is_int_value(value):
        return value.as_long()
    if z.is_true(value) or z.is_false(value):
        return z.is_true(value)
    return str(value)


class Review:
    def __init__(self, args):
        self.root = Path(__file__).resolve().parents[3]
        self.model_path = Path(__file__).resolve()
        self.binding_path = self.model_path.with_name('partial-prt-source-bindings.json')
        self.model_hash, self.binding_hash = sha(self.model_path), sha(self.binding_path)
        self.binding = json.loads(self.binding_path.read_text(encoding='utf-8'))
        self.abstract_only = args.abstract_only
        self.validate_association()
        self.timeout = args.timeout_ms
        self.output = Path(args.out).resolve()
        if self.output.exists() and any(self.output.iterdir()):
            raise RuntimeError('Use a fresh, empty artifact directory')
        self.output.mkdir(parents=True, exist_ok=True)
        (self.output / 'model-used.py').write_bytes(self.model_path.read_bytes())
        (self.output / 'binding-used.json').write_bytes(self.binding_path.read_bytes())
        self.rows = []

    def validate_association(self):
        if self.abstract_only:
            self.source_identities={}
            return
        if self.binding.get('status') != 'reviewed' or self.binding.get('manual_review_pending') is not False:
            raise RuntimeError('Source association is unreviewed. Use --abstract-only for formula checks; do not blindly bind active code.')
        files = self.binding.get('source_files')
        if not isinstance(files, dict) or not files:
            raise RuntimeError('Reviewed frozen source hashes are missing')
        if self.binding.get('source_hash_mode') != 'crlf-to-lf-v1':
            raise RuntimeError('Unknown source hash mode; review the source association')
        observed={}
        for relative, digest in files.items():
            if not isinstance(digest, str) or not re.fullmatch('[0-9a-f]{64}', digest):
                raise RuntimeError(f'Missing reviewed source hash: {relative}')
            identity=source_identity(self.root / relative)
            if identity['canonical_sha256'] != digest:
                raise RuntimeError(f'Source changed: {relative}; re-review rather than rebinding automatically')
            observed[relative]=identity
        for relative, fragments in self.binding.get('source_fragments', {}).items():
            if relative not in files or not fragments:
                raise RuntimeError(f'Invalid reviewed fragment association: {relative}')
            source=(self.root / relative).read_text(encoding='utf-8')
            if any(fragment not in source for fragment in fragments):
                raise RuntimeError(f'Reviewed source shape changed: {relative}')
        self.source_identities=observed

    def solver(self):
        solver = z.Solver()
        solver.set(timeout=self.timeout)
        return solver

    def replay(self, path):
        fresh = self.solver()
        fresh.from_file(str(path))
        return fresh.check()

    def check(self, name, assumptions, violation, expected='unsat', witnesses=None):
        started = time.perf_counter()
        premise = self.solver()
        premise.add(*assumptions)
        premise_path = self.output / f'{name}.premises.smt2'
        premise_path.write_text(premise.to_smt2(), encoding='utf-8')
        p_result, p_replay = premise.check(), self.replay(premise_path)
        query = self.solver()
        query.add(*assumptions, violation)
        path = self.output / f'{name}.smt2'
        path.write_text(query.to_smt2(), encoding='utf-8')
        result, replay = query.check(), self.replay(path)
        row = dict(name=name, expected=expected, result=str(result), fresh_replay=str(replay),
                   premises=str(p_result), fresh_premises=str(p_replay),
                   seconds=round(time.perf_counter()-started, 6),
                   query_sha256=sha(path), premise_sha256=sha(premise_path))
        if result == z.sat:
            row['counterexample_or_witness'] = evaluated(query.model(), witnesses or {})
            (self.output / f'{name}.model.json').write_text(
                json.dumps(row['counterexample_or_witness'], indent=2)+'\n', encoding='utf-8')
        self.rows.append(row)
        (self.output / 'incomplete.json').write_text(json.dumps(self.rows, indent=2)+'\n', encoding='utf-8')
        print(f'{name}: {result}/{replay}; premises={p_result}/{p_replay}; expected={expected}', flush=True)
        if p_result != z.sat or p_replay != z.sat:
            raise RuntimeError(f'{name}: premises are not reproducibly SAT')
        if str(result) != expected or replay != result:
            raise RuntimeError(f'{name}: unexpected or unreproducible query result')

    def finish(self):
        self.validate_association()
        if sha(self.model_path) != self.model_hash or sha(self.binding_path) != self.binding_hash:
            raise RuntimeError('Model or binding changed during this run')
        result = dict(complete=True, solver=z.get_full_version(), python=sys.version,
                      platform=platform.platform(), model_sha256=self.model_hash,
                      binding_sha256=self.binding_hash, source_association_established=not self.abstract_only,
                      implementation_proved=False, native_or_gpu_liveness_proved=False,
                      mode='abstract-only' if self.abstract_only else 'manually-associated-frozen-source',
                      scope=__doc__, binding=self.binding, observed_sources=self.source_identities, checks=self.rows,
                      proved=sum(row['result']=='unsat' for row in self.rows),
                      expected_sat=sum(row['result']=='sat' for row in self.rows))
        (self.output / 'result.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
        print(json.dumps({key: result[key] for key in ('mode','proved','expected_sat','source_association_established')}))


def layout(review):
    dest = [z.Int(f'layout_dest_{i}') for i in range(TEXELS)]
    cut = z.BitVec('layout_cut_pages', PAGES)
    exact = z.BitVec('layout_exact_invalid_bytes', BYTES)
    readers = z.BitVec('layout_old_guest_read_bytes', BYTES)
    cut_texels = [bit(cut, i*TEXEL//PAGE) for i in range(TEXELS)]
    cut_bytes = z.Int2BV(bv_mask([bit(cut, i//PAGE) for i in range(BYTES)]), BYTES)
    # This is only forward closure. The safety result needs finite bijectivity to infer
    # that an element outside Cut cannot enter Cut from the other direction.
    closed = z.And([z.Implies(cut_texels[i], select(cut_texels, dest[i])) for i in range(TEXELS)])
    bounds = [z.And(d >= 0, d < TEXELS) for d in dest] + [z.Distinct(dest)]
    base = bounds + [cut != 0, cut != (1 << PAGES)-1, exact & readers == 0]
    accepted = z.And(subset(cut_bytes, exact), closed)
    unsafe_readers = z.Or([z.And(bit(readers, i*TEXEL+b), select(cut_texels, dest[i]))
                           for i in range(TEXELS) for b in range(TEXEL)])
    witness = dict(dest=dest, cut_pages=cut, exact_invalid_bytes=exact, old_readers=readers)
    review.check('closed_permutation_and_exact_cut_preserve_other_guest_bytes', base,
                 z.And(accepted, unsafe_readers))
    within_page=[dest[i]==({0:1,1:0}.get(i,i)) for i in range(TEXELS)]
    review.check('closed_nonempty_cut_with_retained_readers_is_reachable',
                 base+within_page+[accepted,cut==1,exact==15,readers==16],z.BoolVal(True),'sat',witness)
    # A minimal concrete transposition crosses one cut-page boundary. Constraining
    # this SAT witness avoids spending solver time finding an arbitrary permutation.
    crossing=[dest[i]==({0:2,2:0}.get(i,i)) for i in range(TEXELS)]
    review.check('mutant_naive_aligned_mapping_without_retile_closure',
                 base+crossing+[cut==1,exact==cut_bytes,readers==16],unsafe_readers,'sat',witness)
    identity = [d == i for i,d in enumerate(dest)]
    review.check('mutant_rounds_partial_byte_permission_out_to_page',
                 base+identity+[cut == 1, exact == 2], unsafe_readers, 'sat', witness)

    live, dirty = z.BitVecs('delta_live_pages delta_dirty_pages', PAGES)
    selected = live & dirty
    live_texels = [bit(live, i*TEXEL//PAGE) for i in range(TEXELS)]
    selected_dest = [select([bit(selected, j*TEXEL//PAGE) for j in range(TEXELS)], d) for d in dest]
    live_closed = [live_texels[i] == select(live_texels, dest[i]) for i in range(TEXELS)]
    before = [z.BitVec(f'delta_before_{i}', 8) for i in range(BYTES)]
    raw = [z.BitVec(f'delta_raw_source_{i}', 8) for i in range(BYTES)]
    after_raw = [z.If(bit(selected, i//PAGE), raw[i], before[i]) for i in range(BYTES)]
    after = list(after_raw)
    for source in range(TEXELS):
        for target in range(TEXELS):
            for byte in range(TEXEL):
                at = target*TEXEL+byte
                after[at] = z.If(z.And(selected_dest[source], dest[source] == target),
                                 raw[source*TEXEL+byte], after[at])
    changed_outside = z.Or([z.And(z.Not(bit(selected,i//PAGE)), after[i] != before[i]) for i in range(BYTES)])
    illegal_load = z.Or([z.And(selected_dest[i], z.Not(live_texels[i])) for i in range(TEXELS)])
    review.check('delta_writes_only_dirty_intersect_live_and_loads_only_live', bounds+live_closed,
                 z.Or(changed_outside, illegal_load))
    # Correct output inside a selected texel is its unique source, after the raw padding copy.
    wrong_texel = z.Or([z.And(selected_dest[s], dest[s] == d,
                        after[d*TEXEL+b] != raw[s*TEXEL+b])
                        for s in range(TEXELS) for d in range(TEXELS) for b in range(TEXEL)])
    review.check('delta_retiles_selected_texels_after_raw_padding_copy', bounds+live_closed, wrong_texel)
    full_raw_changed = z.Or([z.And(z.Not(bit(selected,i//PAGE)), raw[i] != before[i]) for i in range(BYTES)])
    review.check('mutant_raw_full_range_copy_on_partial_refresh',
                 bounds+live_closed+[live != 0, live != 15, selected != 0,subset(dirty,live)],full_raw_changed,'sat',
                 dict(dest=dest, live=live, dirty=dirty, before=before, raw_source=raw))
    review.check('mutant_source_load_before_clip_can_read_a_hole',
                 bounds+live_closed+[live != 0, live != 15, selected != 0],
                 z.Or([z.Not(value) for value in live_texels]), 'sat', dict(live=live, dirty=dirty, dest=dest))


def fragments(review):
    start, stop, cut_start, cut_stop, offset, capacity = z.Ints('frag_start frag_stop frag_cut_start frag_cut_stop frag_offset frag_capacity')
    owners = z.BitVec('frag_owners', OWNERS)
    base = [start >= 0, start < stop, stop <= PAGES, cut_start >= start,
            cut_start < cut_stop, cut_stop <= stop, offset >= 0, offset % PAGE == 0,
            z.Or(capacity == GRANULE, capacity == 2*GRANULE),
            offset+(stop-start)*PAGE <= capacity, owners != 0]
    suffix_offset = offset+(cut_stop-start)*PAGE
    errors, suffix_mutant = [], []
    for page in range(PAGES):
        old_present = z.And(start <= page,page < stop)
        prefix = z.And(start <= page,page < cut_start)
        suffix = z.And(cut_stop <= page,page < stop)
        present = z.Or(prefix,suffix)
        physical = z.If(prefix,offset+(page-start)*PAGE,suffix_offset+(page-cut_stop)*PAGE)
        old_physical = offset+(page-start)*PAGE
        errors += [present != z.And(old_present,z.Not(z.And(cut_start <= page,page < cut_stop))),
                   z.And(present,z.Or(physical != old_physical,physical < 0,physical+PAGE > capacity))]
        wrong_offset = offset+(page-cut_stop)*PAGE
        suffix_mutant.append(z.And(suffix,wrong_offset != old_physical))
    mapped_before=(stop-start)*PAGE
    mapped_after=(cut_start-start+stop-cut_stop)*PAGE
    errors.append(mapped_before-mapped_after != (cut_stop-cut_start)*PAGE)
    review.check('fragments_conserve_retained_physical_offsets_and_mapped_bytes',base,z.Or(errors))
    review.check('mutant_suffix_offset_restarted_at_zero',base+[cut_stop < stop],z.Or(suffix_mutant),'sat',
                 dict(start=start,stop=stop,cut_start=cut_start,cut_stop=cut_stop,offset=offset,suffix_offset=suffix_offset))

    old_owners=[z.BitVec(f'rollback_old_owners_{i}',OWNERS) for i in range(3)]
    touched=z.Bools('rollback_touched_0 rollback_touched_1 rollback_touched_2')
    created=z.Bools('rollback_created_0 rollback_created_1 rollback_created_2')
    new_owner=z.BitVecVal(1,OWNERS)
    after_add=[z.If(t,owners_|new_owner,owners_) for t,owners_ in zip(touched,old_owners)]
    after_rollback=[z.If(z.And(t,z.Not(bit(before,0))),added & ~new_owner,added)
                    for t,before,added in zip(touched,old_owners,after_add)]
    # Newly created runs did not exist before this call. Rollback restores aliases
    # only for this made-list; existing mixed-owner runs retain their mapping.
    before_exists=[z.Not(c) for c in created]
    rollback_exists=[z.If(c,z.BoolVal(False),z.BoolVal(True)) for c in created]
    rollback_base=[z.Implies(c,z.And(t,o==0)) for c,t,o in zip(created,touched,old_owners)]
    mismatch=z.Or([z.And(z.Not(c),a!=b) for c,a,b in zip(created,after_rollback,old_owners)] +
                  [z.And(c,a!=0) for c,a in zip(created,after_rollback)]+
                  [a!=b for a,b in zip(before_exists,rollback_exists)])
    review.check('failed_parts_restore_prior_owners_and_only_new_gaps',rollback_base,mismatch)

    # Source imports for every part of the *same* pending conversion belong in keep,
    # independently of whether that part was already allocated or is allocated later.
    imported=z.BitVec('parts_imported_sources',PAGES)
    all_parts,current=z.BitVecs('parts_all_parts parts_current_part',PAGES)
    victim=z.Int('parts_eviction_victim')
    protected=imported & all_parts
    base=[subset(current,all_parts),current!=0,all_parts!=current,victim>=0,victim<PAGES]
    source_victim=select([bit(imported & all_parts,i) for i in range(PAGES)],victim)
    allowed=z.Not(select([bit(protected,i) for i in range(PAGES)],victim))
    review.check('all_current_parts_sources_are_protected_from_budget_eviction',base,z.And(allowed,source_victim))
    wrong_allowed=z.Not(select([bit(imported & current,i) for i in range(PAGES)],victim))
    review.check('mutant_budget_protects_only_one_current_part',base,z.And(wrong_allowed,source_victim),'sat',
                 dict(imported=imported,all_parts=all_parts,current_part=current,eviction_victim=victim))


def physical_lifetime(review):
    ids=[z.Int(f'physical_page_{i}_backing') for i in range(PAGES)]
    cut=z.BitVec('physical_cut_pages',PAGES)
    allocated=z.Bools('physical_allocated_1 physical_allocated_2 physical_allocated_3')
    capacities=[z.Int(f'physical_capacity_{i}') for i in range(BACKINGS)]
    refs=[z.Int(f'physical_gpu_refs_{i}') for i in range(BACKINGS)]
    extra=[z.Int(f'physical_other_refs_{i}') for i in range(BACKINGS)]
    gpu_done=z.Bools('physical_gpu_done_1 physical_gpu_done_2 physical_gpu_done_3')
    paging_known=z.Bools('physical_paging_known_1 physical_paging_known_2 physical_paging_known_3')
    targets=[z.Int(f'physical_paging_target_{i}') for i in range(BACKINGS)]
    observed=[z.Int(f'physical_paging_observed_{i}') for i in range(BACKINGS)]
    actual=[z.Int(f'physical_paging_actual_{i}') for i in range(BACKINGS)]
    base=[z.And(i>=0,i<=BACKINGS) for i in ids]
    after_ids=[z.If(bit(cut,p),0,id_) for p,id_ in enumerate(ids)]
    kept,free,mapped,holds=[],[],[],[]
    for b in range(BACKINGS):
        base += [z.Or(capacities[b]==GRANULE,capacities[b]==2*GRANULE),refs[b]>=0,refs[b]<=2,
                 extra[b]>=0,extra[b]<=2,targets[b]>=0,targets[b]<=3,
                 observed[b]>=0,observed[b]<=3,actual[b]>=0,actual[b]<=3,
                 z.Implies(paging_known[b],observed[b]==actual[b]),
                 z.Implies(z.Not(gpu_done[b]),refs[b]>0)]
        base += [z.Implies(id_==b+1,allocated[b]) for id_ in ids]
        has_mapping=z.Or([id_==b+1 for id_ in after_ids])
        paging_done=z.Or(targets[b]==0,z.And(paging_known[b],observed[b]>=targets[b]))
        gpu_clear=z.And(gpu_done[b],refs[b]==0,extra[b]==0)
        can_free=z.And(allocated[b],z.Not(has_mapping),paging_done,gpu_clear)
        free.append(can_free)
        kept.append(z.And(allocated[b],z.Not(can_free)))
        mapped.append(has_mapping)
        holds.append(z.Or(refs[b]>0,extra[b]>0,z.Not(gpu_done[b]),z.And(targets[b]!=0,actual[b]<targets[b])))
    charge_before=z.Sum([z.If(a,c,0) for a,c in zip(allocated,capacities)])
    charge_after=z.Sum([z.If(k,c,0) for k,c in zip(kept,capacities)])
    mapped_after=PAGE*count([id_!=0 for id_ in after_ids])
    violation=z.Or([z.And(f,z.Or(m,h)) for f,m,h in zip(free,mapped,holds)])
    review.check('registry_keeps_old_gpu_refs_and_pending_paging_after_last_mapping',base,violation)
    # Physical charge is a sum over unique canonical allocations, not fragments/pages.
    still_held=z.And([z.Implies(a,z.Or(m,h)) for a,m,h in zip(allocated,mapped,holds)])
    review.check('physical_charge_unchanged_while_any_fragment_or_retired_use_holds_backing',base+[still_held],charge_after!=charge_before)
    removed_mapped=PAGE*count([z.And(bit(cut,p),ids[p]!=0) for p in range(PAGES)])
    wrong_charge=charge_before-removed_mapped
    review.check('mutant_budget_subtracts_cut_instead_of_unique_physical_storage',
                 base+[still_held,cut==2,allocated[0],z.Not(allocated[1]),z.Not(allocated[2])]+
                 [ids[p]==id_ for p,id_ in enumerate([1,1,1,0])],wrong_charge!=charge_after,'sat',
                 dict(before_ids=ids,after_ids=after_ids,allocated=allocated,capacities=capacities,cut=cut,
                      physical_before=charge_before,physical_after=charge_after,wrong_charge=wrong_charge,mapped_after=mapped_after))
    b=0
    no_mapping=z.Not(mapped[b])
    no_gpu=z.And(gpu_done[b],refs[b]==0,extra[b]==0)
    paging_done=z.Or(targets[b]==0,z.And(paging_known[b],observed[b]>=targets[b]))
    review.check('mutant_reap_omits_paging_retention',
                 base+[allocated[b],no_mapping,no_gpu,targets[b]>0,paging_known[b]],
                 actual[b]<targets[b],'sat',dict(target=targets[b],actual_paging=actual[b],gpu_refs=refs[b]))
    review.check('mutant_reap_omits_gpu_reference_retention',
                 base+[allocated[b],no_mapping,paging_done,extra[b]==0],refs[b]>0,'sat',
                 dict(gpu_refs=refs[b],gpu_done=gpu_done[b],paging_target=targets[b],paging_observed=observed[b]))


def driver_guards(review):
    live=[z.BoolVal(True),z.Bool('driver_weak_0_live'),z.Bool('driver_weak_1_live')]
    present=z.Bools('driver_direct_present driver_weak_0_present driver_weak_1_present')
    known=z.Bools('driver_direct_known driver_weak_0_known driver_weak_1_known')
    sent=[z.Int(f'driver_sent_{i}') for i in range(3)]
    seen=[z.Int(f'driver_seen_{i}') for i in range(3)]
    actual=[z.Int(f'driver_actual_{i}') for i in range(3)]
    base=[]
    clear,pending=[],[]
    for l,p,k,s,d,a in zip(live,present,known,sent,seen,actual):
        base += [s>=0,s<=3,d>=0,d<=3,a>=0,a<=3,z.Implies(k,d==a)]
        clear.append(z.Or(z.Not(z.And(l,p)),z.And(k,d>=s)))
        pending.append(z.And(l,p,a<s))
    safe=z.And(clear)
    review.check('driver_direct_and_upgraded_weak_targetset_guards_cover_pending_uses',base,z.And(safe,z.Or(pending)))
    witness=dict(live=live,present=present,known=known,sent=sent,observed=seen,actual=actual)
    review.check('driver_guard_accepts_live_known_completed_uses',
                 base+live+present+known+[s>0 for s in sent],safe,'sat',witness)
    review.check('mutant_driver_guard_omits_weak_targetsets',base+[clear[0]],z.Or(pending[1:]),'sat',witness)
    review.check('mutant_driver_guard_omits_direct_use',base+clear[1:],pending[0],'sat',witness)


def transactions(review):
    valid=z.Bools('transaction_group_0_ready transaction_group_1_ready transaction_group_2_ready')
    accepted=z.And(valid)
    busy=z.Not(accepted)
    live=[z.BitVec(f'transaction_live_{i}',PAGES) for i in range(GROUPS)]
    dirty=[z.BitVec(f'transaction_dirty_{i}',PAGES) for i in range(GROUPS)]
    private=[z.BitVec(f'transaction_private_mappings_{i}',PAGES) for i in range(GROUPS)]
    cuts=[z.BitVec(f'transaction_cut_{i}',PAGES) for i in range(GROUPS)]
    marks=z.BitVec('transaction_known_marks',GROUPS)
    gen=z.Int('transaction_acknowledged_generation')
    after_live=[z.If(accepted,l&~c,l) for l,c in zip(live,cuts)]
    after_dirty=[z.If(accepted,d&~c,d) for d,c in zip(dirty,cuts)]
    after_private=[z.If(accepted,p&~c,p) for p,c in zip(private,cuts)]
    after_marks=z.If(accepted,z.BitVecVal(0,GROUPS),marks)
    after_gen=z.If(accepted,gen+1,gen)
    changed=z.Or([a!=b for a,b in zip(after_live+after_dirty+after_private,live+dirty+private)]+
                 [after_marks!=marks,after_gen!=gen])
    base=[gen>=0,gen<8,z.Or([c!=0 for c in cuts])]+[subset(d,l) for d,l in zip(dirty,live)]
    review.check('all_groups_preflight_busy_preserves_live_dirty_marks_and_ack_generation',base,z.And(busy,changed))
    review.check('all_groups_success_commit_branch_is_reachable',base+[accepted,marks!=0,z.Or([l!=0 for l in live])],
                 z.And(after_gen==gen+1,after_marks==0),'sat',dict(group_ready=valid,live=live,dirty=dirty,cut=cuts))
    review.check('mutant_consumes_mapping_generation_on_busy',
                 base+[valid[0],z.Not(valid[1]),live[0]!=0,marks!=0,subset(cuts[0],live[0]),cuts[0]!=0],gen+1!=gen,'sat',
                 dict(group_ready=valid,live=live,dirty=dirty,cut=cuts,generation_before=gen,generation_after=gen+1))
    prefix_live=z.If(valid[0],live[0]&~cuts[0],live[0])
    review.check('mutant_applies_first_group_before_later_group_preflight',
                 base+[valid[0],z.Not(valid[1])],prefix_live!=live[0],'sat',
                 dict(group_ready=valid,first_live=live[0],first_cut=cuts[0]))
    applying=z.Bools('transaction_apply_0_ready transaction_apply_1_ready transaction_apply_2_ready')
    review.check('accepted_preflight_stays_ready_only_under_no_new_driver_use_premise',
                 [z.Implies(a,b) for a,b in zip(valid,applying)],z.And(accepted,z.Not(z.And(applying))))

    imports_done,mirror_done,quarantined=z.Bools('ack_imports_done ack_mirror_done ack_quarantined')
    pending=z.Bool('ack_request_pending')
    ack=z.And(pending,imports_done,mirror_done,z.Not(quarantined))
    pending_after=z.And(pending,z.Not(ack))
    review.check('pending_release_ack_requires_import_and_mirror_commit',[],
                 z.Or(z.And(ack,z.Or(z.Not(imports_done),z.Not(mirror_done),quarantined)),
                      z.And(pending,z.Not(z.And(imports_done,mirror_done,z.Not(quarantined))),z.Not(pending_after))))
    review.check('mutant_acknowledges_import_commit_while_mirror_is_busy',
                 [pending,imports_done,z.Not(mirror_done),z.Not(quarantined)],
                 z.And(pending,imports_done,z.Not(ack)),'sat',dict(imports_done=imports_done,mirror_done=mirror_done,pending=pending))
    native_failure=z.Bool('hard_map_failed')
    physical_before=z.Bool('hard_map_physical_registry_before')
    normal_retained=z.Bool('hard_map_normal_retained')
    poison_after=z.Or(quarantined,native_failure)
    physical_after=z.If(native_failure,physical_before,normal_retained)
    failure_ack=z.And(imports_done,mirror_done,z.Not(poison_after))
    review.check('hard_mapping_failure_quarantines_without_ack_or_early_physical_release',[],
                 z.And(native_failure,z.Or(z.Not(poison_after),failure_ack,z.And(physical_before,z.Not(physical_after)))))


def idle_group_fallback(review):
    """Whole-group fallback is permitted only after all selected queues are idle.

    It can cover more than the exact cut because no selected owner has an old GPU
    access left. It does not weaken the page fast path's exact invalidation/closure
    requirements or establish progress when a selected guest queue cannot retire.
    """
    pages=[z.BitVec(f'fallback_owner_{i}_pages',PAGES) for i in range(OWNERS)]
    cut=z.BitVec('fallback_exact_cut_bytes',BYTES)
    cut_pages=[z.Or([bit(cut,p*PAGE+b) for b in range(PAGE)]) for p in range(PAGES)]
    shared=[[pages[i] & pages[j] != 0 for j in range(OWNERS)] for i in range(OWNERS)]
    seeds=[z.Or([z.And(bit(pages[i],p),cut_pages[p]) for p in range(PAGES)]) for i in range(OWNERS)]
    selected=list(seeds)
    # At most OWNERS rounds suffice for closure in this finite graph. The actual
    # Rust BTreeSet/worklist traversal is manually related, not extracted here.
    for _ in range(OWNERS):
        selected=[z.Or(selected[i],z.Or([z.And(selected[j],shared[i][j]) for j in range(OWNERS)]))
                  for i in range(OWNERS)]
    idle=z.Bools('fallback_owner_0_all_queues_idle fallback_owner_1_all_queues_idle fallback_owner_2_all_queues_idle')
    guard=z.And([z.Implies(s,done) for s,done in zip(selected,idle)])
    crossing=z.Or([z.And(selected[i],z.Not(selected[j]),shared[i][j])
                   for i in range(OWNERS) for j in range(OWNERS)])
    review.check('fallback_transitive_group_closure_covers_every_page_coowner',[],crossing)
    restore=z.Int2BV(bv_mask([z.Or([z.And(selected[i],bit(pages[i],p)) for i in range(OWNERS)])
                            for p in range(PAGES)]),PAGES)
    selected_mask=z.Int2BV(bv_mask(selected),OWNERS)
    private=z.BitVec('fallback_private_before',PAGES)
    registry,marks=z.BitVecs('fallback_registry_before fallback_marks_before',OWNERS)
    after_private=z.If(guard,private & ~restore,private)
    after_registry=z.If(guard,registry & ~selected_mask,registry)
    after_marks=z.If(guard,marks & ~selected_mask,marks)
    bad_busy=z.And(z.Not(guard),z.Or(after_private!=private,after_registry!=registry,after_marks!=marks))
    pending_owner=z.Or([z.And(s,z.Not(done)) for s,done in zip(selected,idle)])
    review.check('fallback_all_selected_idle_or_busy_without_mapping_registry_mark_changes',[],
                 z.Or(bad_busy,z.And(guard,pending_owner),z.And(guard,crossing)))
    witness=dict(owner_pages=pages,cut_bytes=cut,seed=seeds,selected=selected,idle=idle)
    review.check('fallback_subpage_release_accepts_idle_coowners_with_unrelated_busy_owner',
                 [pages[0]==1,pages[1]==1,pages[2]==8,cut==2,idle[0],idle[1],z.Not(idle[2])],
                 z.And(guard,selected[0],selected[1],z.Not(selected[2])),'sat',witness)
    seed_guard=z.And([z.Implies(s,done) for s,done in zip(seeds,idle)])
    missed_busy_neighbor=z.Or([z.And(seeds[i],z.Not(seeds[j]),shared[i][j],z.Not(idle[j]))
                              for i in range(OWNERS) for j in range(OWNERS)])
    review.check('mutant_fallback_restores_seed_owner_without_transitive_coowners',
                 [pages[0]==3,pages[1]==6,pages[2]==4,cut==1,idle[0],z.Not(idle[1])],
                 z.And(seed_guard,missed_busy_neighbor),'sat',witness)
    review.check('mutant_fallback_checks_only_first_selected_owner_idle',
                 [pages[0]==1,pages[1]==1,pages[2]==0,cut==1,idle[0],z.Not(idle[1])],
                 z.And(idle[0],pending_owner),'sat',witness)


def clip(review):
    address,begin,end=z.BitVecs('clip_destination clip_begin clip_end',64)
    log=z.Int('clip_log2_bytes')
    active,flag=z.Bools('clip_active clip_enabled')
    size=z.BitVecVal(16,64)
    for exponent in reversed(range(4)):
        size=z.If(log==exponent,z.BitVecVal(1<<exponent,64),size)
    valid=z.And(log>=0,log<=4)
    low=z.ZeroExt(1,z.Extract(31,0,address))+z.ZeroExt(1,z.Extract(31,0,size))
    high=z.ZeroExt(1,z.Extract(63,32,address))+z.ZeroExt(1,z.Extract(63,32,size))+z.ZeroExt(32,z.Extract(32,32,low))
    after=z.Concat(z.Extract(31,0,high),z.Extract(31,0,low))
    gate=z.And(active,valid,z.ULE(begin,address),z.ULE(after,end),z.ULE(address,after))
    extended=z.ZeroExt(1,address)+z.ZeroExt(1,size)
    oracle=z.And(active,valid,z.ULE(z.ZeroExt(1,begin),z.ZeroExt(1,address)),
                 z.Extract(64,64,extended)==0,z.ULE(extended,z.ZeroExt(1,end)))
    base=[log>=0,log<=6]
    review.check('clip_pair_add_and_nonwrap_comparisons_match_complete_element_oracle',base,gate!=oracle)
    dispatched=z.If(flag,gate,active)
    review.check('clip_off_preserves_exec_and_invalid_clipped_sizes_have_no_access',base,
                 z.Or(z.And(z.Not(flag),dispatched!=active),z.And(flag,z.Not(valid),dispatched)))
    # Event ordering is explicitly modeled: evaluate gate, then conditionally load/store.
    # It requires separate source/ISA inspection to associate this sequence to real code.
    copy=z.Bool('clip_copy_not_fill')
    load=z.And(dispatched,copy)
    store=dispatched
    review.check('clip_event_gate_precedes_copied_source_load_and_fill_or_copy_store',base,
                 z.And(flag,z.Not(gate),z.Or(load,store)))
    review.check('mutant_source_load_executed_before_clip_gate',base+[flag,active,copy,valid,z.Not(gate)],
                 z.And(active,copy),'sat',dict(address=address,begin=begin,end=end,log2=log,size=size))


def native_page_classification(review):
    """Connect equal in-block high bits to normalized native-byte page membership.

    The guest and host use the same common placement before their in-block XOR
    swizzle. Host VAs here have had the fixed mirror-window offset removed.
    Merely comparing in-block high bits is insufficient if the common placement
    is not aligned: different low bits could then carry into a page boundary.
    """
    maximum=z.BitVecVal((1<<64)-1,64)
    # Source predicate equation()[p..] equality plus equal XOR high bits gives
    # offset-high equality for a *common* x/y/slice coordinate vector. The 16
    # output bits cover the valid <=64KiB blocks; table validity/in-block bounds
    # and common tail-origin/coordinate inputs still need source association.
    coordinate=z.BitVec('native_equation_common_coordinate',32)
    source_masks=[z.BitVec(f'native_equation_src_mask_{i}',32) for i in range(16)]
    target_masks=[z.BitVec(f'native_equation_dst_mask_{i}',32) for i in range(16)]
    source_xor,target_xor=z.BitVecs('native_equation_src_xor native_equation_dst_xor',16)
    def offset(masks,xor):
        outputs=[]
        for mask in masks:
            parity=z.BoolVal(False)
            for input_bit in range(32):
                parity=z.Xor(parity,z.Extract(input_bit,input_bit,mask & coordinate)==1)
            outputs.append(z.If(parity,z.BitVecVal(1,1),z.BitVecVal(0,1)))
        return z.Concat(*reversed(outputs)) ^ xor
    source_offset,target_offset=offset(source_masks,source_xor),offset(target_masks,target_xor)
    for pagebits in range(12,17):
        conditions=[source_masks[i]==target_masks[i] for i in range(pagebits,16)]
        conditions.append(z.LShR(source_xor,pagebits)==z.LShR(target_xor,pagebits))
        review.check(f'native_high_equation_masks_and_xor_imply_offset_pagebits_{pagebits}',conditions,
                     z.LShR(source_offset,pagebits)!=z.LShR(target_offset,pagebits))
    for block in (256,4096,65536):
        for pagebits in range(12,17):
            label=f'b{block}_p{pagebits}'
            base,src,dst=z.BitVecs(f'native_{label}_base native_{label}_src_off native_{label}_dst_off',64)
            alignment=min(block,1<<pagebits)
            assumptions=[z.ULT(src,block),z.ULT(dst,block),
                         z.LShR(src,pagebits)==z.LShR(dst,pagebits),
                         base & (alignment-1)==0,
                         z.ULE(base,maximum-src),z.ULE(base,maximum-dst)]
            review.check(f'native_page_classification_block_{block}_pagebits_{pagebits}',assumptions,
                         z.LShR(base+src,pagebits)!=z.LShR(base+dst,pagebits))

            # This modular-64 alignment algebra is separate from no-overflow and
            # valid-extent obligations. It does not prove the constructors supply
            # these hypotheses: they remain an explicit manual association.
            origin,mip,index,slice_,stride=z.BitVecs(
                f'native_{label}_origin native_{label}_mip_offset native_{label}_block_index '
                f'native_{label}_slice native_{label}_stride',64)
            common=origin+mip+index*block+slice_*stride
            placement=[origin & (alignment-1)==0,mip & (block-1)==0,stride & (block-1)==0]
            review.check(f'native_common_base_alignment_block_{block}_pagebits_{pagebits}',placement,
                         common & (alignment-1)!=0)

    # Minimal carry witness, with both offsets in the same 256-byte block and
    # identical offset page-high bits, but a common base one byte before a page.
    base,src,dst=z.BitVecs('unaligned_native_base unaligned_native_src unaligned_native_dst',64)
    review.check('mutant_equal_inblock_high_bits_omit_common_base_alignment',
                 [base==4095,src==0,dst==1,z.ULT(src,256),z.ULT(dst,256),
                  z.LShR(src,12)==z.LShR(dst,12),z.ULE(base,maximum-src),z.ULE(base,maximum-dst)],
                 z.LShR(base+src,12)!=z.LShR(base+dst,12),'sat',
                 dict(common_base=base,src_offset=src,dst_offset=dst,
                      src_address=base+src,dst_address=base+dst))

    # Linear same-placement layouts share pitch, mip offsets, slice stride and
    # BPE, so their normalized addresses are identical, independently of origin
    # page alignment. This is not the tiled block_bytes=0 case.
    origin,x,y,slice_,smip,dmip,sstride,dstride,spitch,dpitch,sbpe,dbpe=z.BitVecs(
        'linear_origin linear_x linear_y linear_slice linear_src_mip linear_dst_mip '
        'linear_src_stride linear_dst_stride linear_src_pitch linear_dst_pitch linear_src_bpe linear_dst_bpe',64)
    source=origin+smip+slice_*sstride+(y*spitch+x)*sbpe
    target=origin+dmip+slice_*dstride+(y*dpitch+x)*dbpe
    review.check('native_linear_same_placement_has_identical_normalized_addresses',
                 [smip==dmip,sstride==dstride,spitch==dpitch,sbpe==dbpe,z.UGT(sbpe,0),z.ULE(sbpe,16)],
                 source!=target)

    for pagebits in range(12,17):
        # live_closed permits only original extent edges to be unaligned; all
        # interior holes must have aligned boundaries. Both addressed bytes must
        # lie in the original extent for those edge exceptions to be sound.
        e0,e1,l0,l1,src,dst=z.BitVecs(
            f'live64_p{pagebits}_extent_begin live64_p{pagebits}_extent_end '
            f'live64_p{pagebits}_live_begin live64_p{pagebits}_live_end '
            f'live64_p{pagebits}_src live64_p{pagebits}_dst',64)
        samepage=z.LShR(src,pagebits)==z.LShR(dst,pagebits)
        inside=lambda value,low,high:z.And(z.ULE(low,value),z.ULT(value,high))
        mask=(1<<pagebits)-1
        assumptions=[z.ULT(e0,e1),z.ULE(e0,l0),z.ULT(l0,l1),z.ULE(l1,e1),
                     inside(src,e0,e1),inside(dst,e0,e1),samepage,
                     z.Or(l0==e0,l0 & mask==0),z.Or(l1==e1,l1 & mask==0)]
        review.check(f'native_live_extent_edge_membership_pagebits_{pagebits}',assumptions,
                     inside(src,l0,l1)!=inside(dst,l0,l1))


def owners_and_rebind(review):
    old,new=z.Ints('owner_old owner_new')
    owners=z.BitVec('owner_members',OWNERS)
    old_bit=select([z.BitVecVal(1<<i,OWNERS) for i in range(OWNERS)],old)
    new_bit=select([z.BitVecVal(1<<i,OWNERS) for i in range(OWNERS)],new)
    new_present=owners & new_bit != 0
    transferred=z.If(old==new,owners,z.If(new_present,owners & ~old_bit,
                       z.If(owners & old_bit != 0,(owners & ~old_bit)|new_bit,owners)))
    base=[old>=0,old<OWNERS,new>=0,new<OWNERS]
    review.check('equal_owner_transfer_is_identity_and_other_owners_survive',base,
                 z.Or(z.And(old==new,transferred!=owners),
                      (transferred & ~(old_bit|new_bit))!=(owners & ~(old_bit|new_bit))))
    mutant=z.If(new_present,owners & ~old_bit,z.If(owners & old_bit != 0,(owners & ~old_bit)|new_bit,owners))
    review.check('mutant_drop_owner_on_equal_identity',base+[old==new,owners==old_bit],mutant!=owners,'sat',
                 dict(old=old,new=new,owners_before=owners,owners_after_mutant=mutant))
    before=z.BitVecVal(1,OWNERS)
    with_temporary=before | z.BitVecVal(2,OWNERS)
    after_temporary=with_temporary & ~z.BitVecVal(2,OWNERS)
    review.check('temporary_second_owner_release_keeps_original_owner',[],z.Or(after_temporary!=before,after_temporary==0))

    live,dirty,cut=z.BitVecs('rebind_live rebind_dirty rebind_cut',PAGES)
    old_pa=[z.Int(f'rebind_old_pa_{i}') for i in range(PAGES)]
    fresh_pa=[z.Int(f'rebind_new_pa_{i}') for i in range(PAGES)]
    private_values=[z.BitVec(f'rebind_old_mirror_{i}',8) for i in range(PAGES)]
    new_values=[z.BitVec(f'rebind_new_source_{i}',8) for i in range(PAGES)]
    live_cut=live & ~cut
    rebound_live=live_cut | cut
    rebound_dirty=(dirty & ~cut)|cut
    after_pa=[z.If(bit(cut,i),fresh_pa[i],old_pa[i]) for i in range(PAGES)]
    after_value=[z.If(bit(rebound_dirty & rebound_live,i),new_values[i],private_values[i]) for i in range(PAGES)]
    base=[cut!=0,subset(cut,live)]
    base += [z.And(old_pa[i]>0,fresh_pa[i]>0,fresh_pa[i]!=old_pa[i]) for i in range(PAGES)]
    # Restrict the rebind delta to the newly dirty cut; pre-existing dirty retained pages
    # legitimately need their own refresh and are not asserted unchanged in this query.
    base += [dirty==0]
    bad=z.Or([z.If(bit(cut,i),z.Or(after_pa[i]!=fresh_pa[i],after_value[i]!=new_values[i]),
                   z.Or(after_pa[i]!=old_pa[i],after_value[i]!=private_values[i])) for i in range(PAGES)])
    review.check('new_pa_rebind_dirties_cut_and_preserves_clean_retained_pages',base,bad)


def fifo_and_retired(review):
    queue=[z.Int(f'fifo_request_{i}') for i in range(3)]
    length=z.Int('fifo_length')
    busy=z.Bool('fifo_head_busy')
    poll_before=z.Int('fifo_poll_before')
    poll_after=poll_before+1
    after_length=z.If(busy,length,length-1)
    after=[z.If(busy,queue[i],queue[min(i+1,2)]) for i in range(3)]
    base=[length>=1,length<=3,poll_before>=0]+[z.And(i>=0,i<=9) for i in queue]
    mismatch=z.Or(after_length!=length,*[z.And(i<length,after[i]!=queue[i]) for i in range(3)],poll_after<=poll_before)
    review.check('fifo_busy_keeps_head_and_remaining_requests_while_polling',base,z.And(busy,mismatch))
    review.check('mutant_fifo_drops_head_on_busy',base+[busy],length-1!=length,'sat',dict(queue=queue,length=length))
    hardware_before,hardware_after=z.Ints('fifo_hardware_before fifo_hardware_after')
    review.check('poll_does_not_entail_hardware_or_game_progress',base+[busy,hardware_before>=0,hardware_after>=hardware_before],
                 hardware_after==hardware_before,'sat',dict(hardware_before=hardware_before,hardware_after=hardware_after,poll_after=poll_after))
    converted,retired,removed=z.BitVecs('cleanup_converted cleanup_retired cleanup_removed',GROUPS)
    next_converted=converted & ~removed
    next_retired=retired & ~removed
    base=[subset(retired,converted)]
    count_in_use=count([bit(next_converted,i) for i in range(GROUPS)])-count([bit(next_retired,i) for i in range(GROUPS)])
    review.check('removed_copy_cleanup_preserves_retired_subset_and_nonnegative_in_use',base,
                 z.Or(z.Not(subset(next_retired,next_converted)),count_in_use<0))
    review.check('mutant_remove_copy_leaves_stale_retired_key',base+[retired & removed != 0],
                 z.Not(subset(retired,next_converted)),'sat',dict(converted=converted,retired=retired,removed=removed))


def epoch_retirements(review):
    """Finite CPU admission dependency, not a hardware scheduling/liveness proof.

    Epochs are equality tokens 0..3, not ordered counters in this model. A changed
    token permits retry of a completed release; the import callback separately
    decides whether the actual CPU mapping is ready. No snapshot update or prior
    prepare call is assumed. Three retirement records may overlap four pages.
    """
    epoch=z.Int('epoch_mapping_now')
    present=z.Bools('epoch_entry_0_present epoch_entry_1_present epoch_entry_2_present')
    completed=z.Bools('epoch_entry_0_release_complete epoch_entry_1_release_complete epoch_entry_2_release_complete')
    released_at=[z.Int(f'epoch_entry_{i}_released_at') for i in range(3)]
    ranges=[z.BitVec(f'epoch_entry_{i}_pages',PAGES) for i in range(3)]
    base=[epoch>=0,epoch<=3]+[z.And(at>=0,at<=3) for at in released_at]
    # Vec::retain policy: unfinished(None) and completed at this same epoch stay;
    # a completed(Some) record with a different epoch expires.
    retained=[z.If(p,z.Or(z.Not(done),at==epoch),z.BoolVal(False))
              for p,done,at in zip(present,completed,released_at)]
    bad_policy=z.Or([z.Or(z.And(p,z.Not(done),z.Not(keep)),
                            z.And(p,done,at==epoch,z.Not(keep)),
                            z.And(keep,done,at!=epoch))
                     for p,done,at,keep in zip(present,completed,released_at,retained)])
    review.check('epoch_retention_keeps_unfinished_and_same_epoch_only',base,bad_policy)
    read_called=z.Or(present)
    memory_available=z.Bool('epoch_memory_callback_available')
    # The Rust Result error is the missing-memory-callback path. mapping_generation
    # itself returns u64. lost denotes current/unvisited requests at this failing
    # retry; already successful earlier requests are outside this error submodel.
    failed=z.And(read_called,z.Not(memory_available))
    lost,resident,callback_ready=z.BitVecs('epoch_lost_pages epoch_resident_pages epoch_import_callback_ready',PAGES)
    after_records=[z.If(failed,p,keep) for p,keep in zip(present,retained)]
    after_error_lost=z.If(failed,lost,z.BitVecVal(0,PAGES))
    review.check('epoch_read_error_preserves_retirement_and_lost_requests',base,
                 z.And(failed,z.Or(*[a!=b for a,b in zip(after_records,present)],after_error_lost!=lost)))
    review.check('epoch_empty_retirement_skips_memory_callback',base+[z.Not(z.Or(present)),z.Not(memory_available)],
                 z.Or(read_called,failed,z.Or(after_records)))

    def blocked(records):
        return z.Int2BV(bv_mask([z.Or([z.And(records[i],bit(ranges[i],p)) for i in range(3)])
                                for p in range(PAGES)]),PAGES)
    target=z.BitVecVal(2,PAGES)
    def retry(records,pending):
        bound=pending & resident & ~blocked(records) & callback_ready
        return bound,pending & resident & ~bound
    bound,next_lost=retry(retained,lost)
    same=base+[present[0],completed[0],released_at[0]==epoch,ranges[0]==target,lost==target,
               resident==target,callback_ready==target]
    review.check('epoch_same_generation_remains_excluded_and_lost',same,z.Or(bound!=0,next_lost!=target))
    fresh_base=base+[present[0],completed[0],released_at[0]!=epoch,ranges[0]==target,lost==target,
                     resident==target,memory_available]
    fresh_base += [z.Implies(retained[i],ranges[i] & target==0) for i in (1,2)]
    fresh=fresh_base+[callback_ready==target]
    # Successful direct retry can open the synchronize gate without requiring the
    # prepare that this gate is preventing. The callback-ready premise matters.
    prepare_ran_before=z.BoolVal(False)
    admission_open=next_lost==0
    review.check('epoch_fresh_release_rebinds_before_prepare_without_snapshot_change',fresh,
                 z.Or(bound!=target,next_lost!=0,z.Not(admission_open),prepare_ran_before))
    overlap=base+[present[0],completed[0],released_at[0]!=epoch,ranges[0]==target,
                  present[1],z.Not(completed[1]),ranges[1]==target,
                  lost==target,resident==target,callback_ready==target]
    review.check('epoch_expired_record_cannot_bypass_another_unfinished_release',overlap,
                 z.Or(bound!=0,next_lost!=target))
    # Old behavior refreshed only in prepare. If synchronize waits on lost pages,
    # prepare is never reached; this finite unrolling is a CPU-state fixed point.
    mutant_lost=lost
    deferred=[]
    for _ in range(3):
        _,mutant_lost=retry(present,mutant_lost)
        deferred.append(mutant_lost!=0)
    witness=dict(epoch=epoch,present=present,release_complete=completed,released_at=released_at,
                 ranges=ranges,lost=lost,bound_after_refresh=bound,lost_after_refresh=next_lost,
                 admission_after_refresh=admission_open,lost_without_refresh=mutant_lost,
                 mutant_deferred_each_round=deferred,mutant_prepare_reachable=mutant_lost==0)
    review.check('mutant_omit_sparse_epoch_refresh_preserves_admission_self_cycle',fresh+[epoch==2,released_at[0]==1],
                 z.And(*deferred,mutant_lost==target,z.Not(mutant_lost==0)), 'sat',witness)
    wrong=[z.And(p,done,at==epoch) for p,done,at in zip(present,completed,released_at)]
    wrong_bound,_=retry(wrong,lost)
    review.check('mutant_epoch_refresh_drops_unfinished_release',
                 base+[present[0],z.Not(completed[0]),z.Not(present[1]),z.Not(present[2]),
                       ranges[0]==target,lost==target,resident==target,callback_ready==target],
                 wrong_bound==target,'sat',witness)
    refusal=fresh_base+[callback_ready==0]
    review.check('epoch_callback_refusal_can_still_defer_after_refresh',refusal,
                 z.And(bound==0,next_lost==target),'sat',witness)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',required=True)
    parser.add_argument('--timeout-ms',type=int,default=10000)
    parser.add_argument('--abstract-only',action='store_true',help='Check formulas only; establish no production-source association')
    args=parser.parse_args()
    if args.timeout_ms<=0:
        parser.error('--timeout-ms must be positive')
    review=Review(args)
    for suite in (layout,fragments,physical_lifetime,driver_guards,transactions,idle_group_fallback,clip,native_page_classification,owners_and_rebind,fifo_and_retired,epoch_retirements):
        suite(review)
    review.finish()


if __name__=='__main__':
    try:
        main()
    except RuntimeError as error:
        print(str(error),file=sys.stderr)
        raise SystemExit(1)
