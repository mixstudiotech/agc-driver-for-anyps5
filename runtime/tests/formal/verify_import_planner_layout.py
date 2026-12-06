"""Manually source-related, bounded ImportPages representation models.

This is not a Rust, allocator, HashMap implementation, FFI, performance, or GPU
proof. Observer lemmas assume the pointwise layout relation. A separate lemma
compares constructor policy assignment. Both source hashes must be reviewed and
bound before any solver query runs. See import-planner-source-bindings.json.
"""
from pathlib import Path
import argparse
import hashlib
import json
import re
import sys
import time

import z3 as z


MAX_PAGES = 8
PA_VALUES = 4
POLICY_VALUES = 4
BACKING_VALUES = 3
PAGE_BYTES = 16 * 1024
MAX_OFFSET = (1 << 64) - 1 - MAX_PAGES * PAGE_BYTES


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_identity(path):
    """Only source association ignores CR in CRLF; all other hashes stay raw."""
    raw = path.read_bytes()
    return dict(canonical_sha256=hashlib.sha256(raw.replace(b'\r\n', b'\n')).hexdigest(),
                raw_sha256=hashlib.sha256(raw).hexdigest())


def evaluated(model, value):
    if isinstance(value, dict):
        return {key: evaluated(model, item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [evaluated(model, item) for item in value]
    value = model.eval(value, model_completion=True)
    if z.is_int_value(value) or z.is_bv_value(value):
        return value.as_long()
    if z.is_true(value) or z.is_false(value):
        return z.is_true(value)
    return str(value)


class Review:
    def __init__(self, output, timeout):
        self.root = Path(__file__).resolve().parents[3]
        self.model_path = Path(__file__).resolve()
        self.binding_path = self.model_path.with_name('import-planner-source-bindings.json')
        self.model_hash = digest(self.model_path)
        self.binding_hash = digest(self.binding_path)
        self.binding = json.loads(self.binding_path.read_text(encoding='utf-8'))
        if self.binding.get('status') != 'reviewed' or not self.binding.get('manual_review'):
            raise RuntimeError('Source association is not reviewed; freeze and bind both implementations first')
        if self.binding.get('manual_association', {}).get('source_review_pending') is not False:
            raise RuntimeError('Manual source-to-model correspondence review is still pending')
        self.validate_sources()
        self.output = Path(output).resolve()
        if self.output.exists() and any(self.output.iterdir()):
            raise RuntimeError('Output directory is not empty; use a fresh proof artifact directory')
        self.output.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout
        self.results = []

    def validate_sources(self):
        if self.binding.get('source_hash_mode') != 'crlf-to-lf-v1':
            raise RuntimeError('Unknown source hash mode; review the source association')
        observed = {}
        for role in ('baseline', 'candidate'):
            source = self.binding['sources'][role]
            want = source.get('sha256')
            if not isinstance(want, str) or not re.fullmatch('[0-9a-f]{64}', want):
                raise RuntimeError(f'{role}: missing reviewed SHA-256 binding')
            path = (self.root / source['path']).resolve()
            identity = source_identity(path)
            if identity['canonical_sha256'] != want:
                raise RuntimeError(f'{role}: source bytes changed; re-review, do not blindly rebind')
            observed[role] = dict(path=source['path'], **identity)
            fragments = source.get('required_fragments', [])
            if not fragments or not all(isinstance(item, str) and item for item in fragments):
                raise RuntimeError(f'{role}: reviewed layout fragments are missing')
            text = path.read_text(encoding='utf-8')
            if any(fragment not in text for fragment in fragments):
                raise RuntimeError(f'{role}: reviewed source fragment changed')
        self.source_identities = observed

    def solver(self):
        solver = z.Solver()
        solver.set(timeout=self.timeout)
        return solver

    def replay(self, path):
        solver = self.solver()
        solver.from_file(str(path))
        return solver.check()

    def check(self, name, assumptions, violation, expected='unsat', witnesses=None):
        started = time.perf_counter()
        premise = self.solver()
        premise.add(*assumptions)
        premise_path = self.output / (name + '.premises.smt2')
        premise_path.write_text(premise.to_smt2(), encoding='utf-8')
        premise_status = premise.check()
        premise_replay = self.replay(premise_path)
        if premise_status != z.sat or premise_replay != z.sat:
            raise RuntimeError(f'{name}: premise {premise_status}, fresh premise {premise_replay}')
        query = self.solver()
        query.add(*assumptions, violation)
        query_path = self.output / (name + '.smt2')
        query_path.write_text(query.to_smt2(), encoding='utf-8')
        status = query.check()
        replay = self.replay(query_path)
        row = dict(name=name, expected=expected, result=str(status), fresh_replay=str(replay),
                   premises=str(premise_status), fresh_premises=str(premise_replay),
                   seconds=round(time.perf_counter() - started, 6),
                   query_sha256=digest(query_path), premise_sha256=digest(premise_path))
        if status == z.sat:
            row['counterexample'] = evaluated(query.model(), witnesses or {})
            (self.output / (name + '.model.json')).write_text(
                json.dumps(row['counterexample'], indent=2) + '\n', encoding='utf-8')
        self.results.append(row)
        print(f'{name}: {status}, fresh={replay}; premises={premise_status}/{premise_replay}', flush=True)
        if str(status) != expected or replay != status:
            raise RuntimeError(f'{name}: expected {expected}, got {status}/{replay}')

    def finish(self):
        self.validate_sources()
        if digest(self.model_path) != self.model_hash or digest(self.binding_path) != self.binding_hash:
            raise RuntimeError('Model or binding changed during this run')
        result = dict(solver=z.get_version_string(), model_sha256=self.model_hash,
                      binding_sha256=self.binding_hash, source_binding=self.binding,
                      observed_sources=self.source_identities,
                      model_domain=dict(max_pages=MAX_PAGES, pa_values=PA_VALUES,
                                        policy_values=POLICY_VALUES, backing_values=BACKING_VALUES,
                                        page_bytes=PAGE_BYTES, offset_bits=64, max_initial_offset=MAX_OFFSET),
                      results=self.results)
        (self.output / 'result.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')


class Planner:
    def __init__(self):
        pair = z.Datatype('ImportPagePair')
        pair.declare('page_pair', ('pa', z.IntSort()), ('policy', z.IntSort()))
        self.pair = pair.create()
        self.old = [z.Const(f'old_{i}', self.pair) for i in range(MAX_PAGES)]
        self.ids = [z.Int(f'new_id_{i}') for i in range(MAX_PAGES)]
        self.policies = [z.Int(f'new_policy_{i}') for i in range(MAX_PAGES)]
        self.n, self.ids_len, self.policies_len = z.Ints('old_len ids_len policies_len')
        self.present = z.Array('physical_present', z.IntSort(), z.BoolSort())
        self.backing = z.Array('physical_backing', z.IntSort(), z.IntSort())
        self.offset = z.Array('physical_offset', z.IntSort(), z.BitVecSort(64))
        self.assumptions = [self.n >= 0, self.n <= MAX_PAGES,
                            self.ids_len == self.n, self.policies_len == self.n]
        for i in range(MAX_PAGES):
            self.assumptions.append(z.Implies(i < self.n, z.And(
                self.ids[i] >= 0, self.ids[i] < PA_VALUES,
                self.policies[i] >= 0, self.policies[i] < POLICY_VALUES,
                self.old[i] == self.pair.page_pair(self.ids[i], self.policies[i]))))
        for key in range(PA_VALUES * POLICY_VALUES):
            self.assumptions.append(z.Implies(self.present[key], z.And(
                self.backing[key] >= 1, self.backing[key] <= BACKING_VALUES,
                z.ULE(self.offset[key], z.BitVecVal(MAX_OFFSET, 64)),
                z.URem(self.offset[key], z.BitVecVal(PAGE_BYTES, 64)) == 0)))

    def pa(self, i, old):
        return self.pair.pa(self.old[i]) if old else self.ids[i]

    def policy(self, i, old):
        return self.pair.policy(self.old[i]) if old else self.policies[i]

    def key(self, i, old):
        return self.pa(i, old) * POLICY_VALUES + self.policy(i, old)

    def witnesses(self):
        return dict(length=self.n, ids_length=self.ids_len, policies_length=self.policies_len,
                    old_pa=[self.pa(i, True) for i in range(MAX_PAGES)],
                    old_policy=[self.policy(i, True) for i in range(MAX_PAGES)],
                    ids=self.ids, policies=self.policies,
                    physical_present=[self.present[i] for i in range(PA_VALUES * POLICY_VALUES)],
                    physical_backing=[self.backing[i] for i in range(PA_VALUES * POLICY_VALUES)],
                    physical_offset=[self.offset[i] for i in range(PA_VALUES * POLICY_VALUES)])

    def old_requirements(self):
        held = z.K(z.IntSort(), False)
        missing = z.K(z.IntSort(), False)
        for i in range(MAX_PAGES):
            key = self.key(i, True)
            held = z.If(z.And(i < self.n, self.present[key]), z.Store(held, self.backing[key], True), held)
            missing = z.If(z.And(i < self.n, z.Not(self.present[key])), z.Store(missing, key, True), missing)
        count = z.Sum([z.If(missing[key], 1, 0) for key in range(PA_VALUES * POLICY_VALUES)])
        return [held[id_] for id_ in range(1, BACKING_VALUES + 1)], count * PAGE_BYTES

    def new_requirements(self, ignore_policy=False):
        keys = [self.key(i, False) for i in range(MAX_PAGES)]
        held = [z.Or([z.And(i < self.ids_len, self.present[keys[i]], self.backing[keys[i]] == id_)
                      for i in range(MAX_PAGES)]) for id_ in range(1, BACKING_VALUES + 1)]
        if ignore_policy:
            first_missing = [z.And(i < self.ids_len, z.Not(self.present[keys[i]]),
                                  z.And([self.ids[i] != self.ids[j] for j in range(i)]))
                             for i in range(MAX_PAGES)]
            count = z.Sum([z.If(value, 1, 0) for value in first_missing])
        else:
            missing_keys = [z.And(z.Not(self.present[key]), z.Or([
                z.And(i < self.ids_len, keys[i] == key) for i in range(MAX_PAGES)]))
                for key in range(PA_VALUES * POLICY_VALUES)]
            count = z.Sum([z.If(value, 1, 0) for value in missing_keys])
        return held, count * PAGE_BYTES

    def old_run(self, first, reuse):
        first_key = self.key(first, True)
        stop = z.IntVal(first + 1)
        active = z.BoolVal(True)
        seen = z.Store(z.K(z.IntSort(), False), self.pa(first, True), True)
        for i in range(first + 1, MAX_PAGES):
            key = self.key(i, True)
            if reuse:
                same = z.And(self.present[key], self.backing[key] == self.backing[first_key],
                             self.offset[key] == self.offset[first_key] + z.BitVecVal((i-first)*PAGE_BYTES, 64))
            else:
                same = z.And(self.policy(i, True) == self.policy(first, True),
                             z.Not(self.present[key]), z.Not(seen[self.pa(i, True)]))
            accepted = z.And(active, i < self.n, same)
            stop = z.If(accepted, i + 1, stop)
            seen = z.If(accepted, z.Store(seen, self.pa(i, True), True), seen)
            active = accepted
        return stop

    def new_run(self, first, reuse, omit_repeated=False, first_policy=False, omit_offset=False):
        first_key = self.key(first, False)
        conditions = []
        stop = z.IntVal(first + 1)
        for i in range(first + 1, MAX_PAGES):
            key = self.ids[i] * POLICY_VALUES + (self.policies[first] if first_policy else self.policies[i])
            if reuse:
                current = z.And(self.present[key], self.backing[key] == self.backing[first_key])
                if not omit_offset:
                    current = z.And(current, self.offset[key] == self.offset[first_key] + z.BitVecVal((i-first)*PAGE_BYTES, 64))
            else:
                current = z.And(self.policies[i] == self.policies[first], z.Not(self.present[key]))
                if not omit_repeated:
                    current = z.And(current, z.And([self.ids[i] != self.ids[j] for j in range(first, i)]))
            conditions.append(z.And(i < self.ids_len, current))
            stop = z.If(z.And(conditions), i + 1, stop)
        return stop

    def observers(self, review):
        first, stop = z.Ints('slice_first slice_stop')
        review.check('ids_slice', self.assumptions + [first >= 0, first <= stop, stop <= self.n],
                     z.Or([z.And(first <= i, i < stop, self.pa(i, True) != self.ids[i]) for i in range(MAX_PAGES)]))
        old_gl2 = z.Or([z.And(i < self.n, self.policy(i, True) != 0) for i in range(MAX_PAGES)])
        new_gl2 = z.Or([z.And(i < self.policies_len, self.policies[i] != 0) for i in range(MAX_PAGES)])
        review.check('uses_gl2', self.assumptions, old_gl2 != new_gl2)
        old_held, old_missing = self.old_requirements()
        new_held, new_missing = self.new_requirements()
        review.check('requirements_held_backings', self.assumptions,
                     z.Or([a != b for a, b in zip(old_held, new_held)]))
        review.check('requirements_missing_pair_keys', self.assumptions, old_missing != new_missing)
        for first in range(MAX_PAGES):
            for reuse in (True, False):
                initial = self.present[self.key(first, True)]
                assumptions = self.assumptions + [self.n > first, initial if reuse else z.Not(initial)]
                mismatch = self.old_run(first, reuse) != self.new_run(first, reuse)
                if reuse:
                    old_key, new_key = self.key(first, True), self.key(first, False)
                    mismatch = z.Or(mismatch, self.backing[old_key] != self.backing[new_key],
                                    self.offset[old_key] != self.offset[new_key])
                else:
                    mismatch = z.Or(mismatch, self.policy(first, True) != self.policies[first])
                review.check(f'run_{"reuse" if reuse else "new"}_first_{first}', assumptions, mismatch)

    def mutants(self, review):
        witness = self.witnesses()
        absent = [z.Not(self.present[key]) for key in range(PA_VALUES * POLICY_VALUES)]
        expected = self.old_requirements()[1]
        wrong = self.new_requirements(ignore_policy=True)[1]
        review.check('mutant_missing_dedup_ignores_policy', self.assumptions + absent + [self.n == 2],
                     expected != wrong, 'sat', dict(witness, expected_bytes=expected, mutant_bytes=wrong))
        for name, reuse, options in (
            ('mutant_new_accepts_repeated_pa', False, dict(omit_repeated=True)),
            ('mutant_reuse_uses_first_policy', True, dict(first_policy=True)),
            ('mutant_reuse_ignores_contiguous_offset', True, dict(omit_offset=True)),
        ):
            initial = self.present[self.key(0, True)]
            expected = self.old_run(0, reuse)
            wrong = self.new_run(0, reuse, **options)
            review.check(name, self.assumptions + [self.n == 2, initial if reuse else z.Not(initial)],
                         expected != wrong, 'sat', dict(witness, expected_stop=expected, mutant_stop=wrong))


def constructor_policies(review):
    length, pieces = z.Ints('constructor_length policy_piece_count')
    starts = [z.Int(f'piece_{i}_start') for i in range(3)]
    ends = [z.Int(f'piece_{i}_end') for i in range(3)]
    policies = [z.Int(f'piece_{i}_policy') for i in range(3)]
    assumptions = [length >= 0, length <= MAX_PAGES, pieces >= 0, pieces <= 3]
    for low, high, policy in zip(starts, ends, policies):
        assumptions += [low >= -PAGE_BYTES, high >= low, high <= (MAX_PAGES+1)*PAGE_BYTES,
                        policy >= 0, policy < POLICY_VALUES]
    old, new, first_wins, rounded_out = [], [], [], []
    for page in range(MAX_PAGES):
        old_value = new_value = first_value = out_value = z.IntVal(0)
        seen_first = z.BoolVal(False)
        for i in range(3):
            clipped_low = z.If(starts[i] < 0, 0, starts[i])
            clipped_end = z.If(ends[i] > length*PAGE_BYTES, length*PAGE_BYTES, ends[i])
            first = (clipped_low + PAGE_BYTES - 1) / PAGE_BYTES
            stop = clipped_end / PAGE_BYTES
            whole_old = z.And(i < pieces, clipped_low < clipped_end, page >= first, page < stop)
            whole_new = z.And(i < pieces, starts[i] <= page*PAGE_BYTES, ends[i] >= (page+1)*PAGE_BYTES)
            intersects = z.And(i < pieces, starts[i] < ends[i],
                               starts[i] < (page+1)*PAGE_BYTES, ends[i] > page*PAGE_BYTES)
            old_value = z.If(whole_old, policies[i], old_value)
            new_value = z.If(whole_new, policies[i], new_value)
            first_value = z.If(z.And(whole_new, z.Not(seen_first)), policies[i], first_value)
            seen_first = z.Or(seen_first, whole_new)
            out_value = z.If(intersects, policies[i], out_value)
        old.append(old_value)
        new.append(new_value)
        first_wins.append(first_value)
        rounded_out.append(out_value)
    def mismatch(other):
        return z.Or([z.And(i < length, old[i] != other[i]) for i in range(MAX_PAGES)])
    witness = dict(length=length, piece_count=pieces, starts=starts, ends=ends, piece_policy=policies,
                   old_policy=old, new_policy=new)
    review.check('constructor_complete_pages_last_wins', assumptions, mismatch(new))
    review.check('mutant_constructor_overlap_first_wins', assumptions + [length == 1, pieces == 2,
                 starts[0] == 0, starts[1] == 0, ends[0] == PAGE_BYTES, ends[1] == PAGE_BYTES,
                 policies[0] != policies[1]],
                 mismatch(first_wins), 'sat', dict(witness, mutant_policy=first_wins))
    review.check('mutant_constructor_partial_rounds_out', assumptions + [length == 1, pieces == 1,
                 starts[0] > 0, ends[0] < PAGE_BYTES, starts[0] < ends[0]],
                 mismatch(rounded_out), 'sat', dict(witness, mutant_policy=rounded_out))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True)
    parser.add_argument('--timeout-ms', type=int, default=30000)
    args = parser.parse_args()
    if args.timeout_ms <= 0:
        parser.error('--timeout-ms must be positive')
    review = Review(args.out, args.timeout_ms)
    planner = Planner()
    planner.observers(review)
    planner.mutants(review)
    constructor_policies(review)
    review.finish()


if __name__ == '__main__':
    try:
        main()
    except RuntimeError as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(1)
