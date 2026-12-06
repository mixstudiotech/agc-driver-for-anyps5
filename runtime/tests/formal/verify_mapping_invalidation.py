"""Manually source-related SMT models of mapping invalidation, not Rust/GPU proofs."""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import time

import z3 as z


class Review:
    BYTE_BITS = 16
    PAGE_BYTES = 4  # Abstract page for bounded counterexamples; hardware uses 4096 bytes.

    def __init__(self, output):
        self.root = Path(__file__).resolve().parents[3]
        self.output = Path(output).resolve()
        self.output.mkdir(parents=True, exist_ok=True)
        self.model_path = Path(__file__).resolve()
        self.binding_path = self.model_path.with_name("mapping-source-bindings.json")
        self.model_digest = hashlib.sha256(self.model_path.read_bytes()).hexdigest()
        self.binding_digest = hashlib.sha256(self.binding_path.read_bytes()).hexdigest()
        self.binding = json.loads(self.binding_path.read_text(encoding="utf-8"))
        self.sources = {}
        for relative, digest in self.binding["files"].items():
            content = (self.root / relative).read_bytes()
            if hashlib.sha256(content).hexdigest() != digest:
                raise RuntimeError(f"Source changed: {relative}; review the model before rebinding")
            self.sources[relative] = content.decode("utf-8")
        self.results = []
        self.source_shape()

    def source_shape(self):
        # These anchors only detect reviewed structural drift; they do not parse/prove Rust.
        frame = self.sources["runtime/src/gpu/agc/frame.rs"]
        forget = frame[frame.index("    pub fn forget("):frame.index("    /// `texture`,", frame.index("    pub fn forget("))]
        assert forget.index("self.attach_aliases(") < forget.index("let stale_written")
        assert "PageSpans::exact(ranges.iter().copied()" in forget
        attach = frame[frame.index("    fn attach_aliases("):frame.index("    fn group(")]
        assert "PageSpans::from_ranges([pages]).not_in(ranges).0.is_empty()" in attach
        assert attach.index("let mut restore") < attach.index("let mut attached") < attach.index("self.converted.remove")
        assert "queues.residency.can_invalidate_mirror(pages)" in attach
        residency = self.sources["runtime/src/residency/mod.rs"]
        assert "range.address <= start && start + bytes <= end" in residency
        guest = self.sources["runtime/src/backend/wddm/guest.rs"]
        assert "guest <= start && start + run.bytes <= end && run.memory.allocation.idle_on(super::QueueKind::Driver)" in guest
        assert "device.retain_through_paging(run.memory.allocation)" in guest
        backend = self.sources["runtime/src/backend/wddm/mod.rs"]
        assert "self.uses.idle_on(queue) && self.sets.borrow().iter().filter_map(Weak::upgrade).all(|set| set.uses.idle_on(queue))" in backend
        assert "self.session.paging_fence.current().is_none_or(|done| done < fence)" in backend
        assert "self.paging_retained.retain(|(fence, _)| *fence > completed)" in backend

    def check(self, name, assumptions, violation, expected="unsat", witnesses=None):
        solver = z.Solver()
        solver.set(timeout=30000)
        solver.add(*assumptions)
        premise = solver.check()
        if premise != z.sat:
            raise RuntimeError(f"{name}: premises are {premise}, not SAT")
        solver.add(violation)
        path = self.output / f"{name}.smt2"
        path.write_text(solver.to_smt2(), encoding="utf-8")
        start = time.perf_counter()
        status = solver.check()
        # Reparse the exported query in a fresh solver; no original solver state is reused.
        replay = z.Solver()
        replay.set(timeout=30000)
        replay.from_file(str(path))
        replayed = replay.check()
        row = dict(name=name, premises="sat", expected=expected, result=str(status),
                   fresh_replay=str(replayed), query_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                   seconds=round(time.perf_counter() - start, 6))
        if status == z.sat:
            model = solver.model()
            row["counterexample"] = {key: str(model.eval(value, model_completion=True))
                                     for key, value in (witnesses or {}).items()}
            (self.output / f"{name}.model.txt").write_text(str(model), encoding="utf-8")
        self.results.append(row)
        print(f"{name}: {status}, fresh={replayed} (expected {expected})", flush=True)
        if str(status) != expected or replayed != status:
            raise RuntimeError(f"{name}: unexpected or unreproducible solver result")

    @staticmethod
    def subset(part, whole):
        return part & ~whole == 0

    def page_run(self, name, bits):
        first, end = z.Ints(f"{name}_first {name}_end")
        mask = z.Sum([z.If(z.And(first <= byte, byte < end), 1 << byte, 0)
                      for byte in range(self.BYTE_BITS)])
        return [first >= 0, first < end, end <= self.BYTE_BITS,
                first % self.PAGE_BYTES == 0, end % self.PAGE_BYTES == 0,
                bits == z.Int2BV(mask, self.BYTE_BITS)], {f"{name}_first": first, f"{name}_end": end}

    def exact_bytes_and_runs(self):
        invalidated, group, logical, physical, readers = z.BitVecs(
            "invalidated_bytes copy_group logical_run physical_run guest_may_read", self.BYTE_BITS)
        base = [invalidated & readers == 0, logical & group != 0, physical & group != 0]
        bounds = {}
        for name, bits in [("group", group), ("logical", logical), ("physical", physical)]:
            constraints, names = self.page_run(name, bits)
            base.extend(constraints)
            bounds.update(names)
        contained = z.And(self.subset(logical, group), self.subset(physical, group))
        accept = z.And(self.subset(group, invalidated), contained)
        unsafe = physical & readers != 0
        values = dict(invalidated=invalidated, group=group, logical=logical, physical=physical, readers=readers, **bounds)
        self.check("exact_bytes_and_actual_runs_preserve_uninvalidated_readers", base,
                   z.And(accept, unsafe))
        self.check("reject_missing_actual_run_containment", base + [self.subset(logical, group)],
                   z.And(self.subset(group, invalidated), unsafe), "sat", values)

        # One invalidated byte cannot grant permission over the rest of its abstract page.
        exact = z.BitVecVal(1 << 1, self.BYTE_BITS)
        rounded = z.BitVecVal((1 << self.PAGE_BYTES) - 1, self.BYTE_BITS)
        self.check("reject_rounding_one_byte_release_outward", base + [
            invalidated == exact, group == rounded, logical == group, physical == group,
            invalidated & readers == 0,
        ], z.And(self.subset(group, rounded), contained, unsafe), "sat", values)

    def driver_uses(self):
        direct_present, direct_known = z.Bools("direct_use_present direct_fence_known")
        serial, done = z.BitVecs("direct_serial direct_completed", 64)
        actual_done = z.BitVec("direct_actual_completed", 64)
        direct_pending = z.And(direct_present, z.Or(z.Not(direct_known), z.ULT(done, serial)))
        actual_pending = [z.And(direct_present, z.ULT(actual_done, serial))]
        observations = [z.Implies(direct_known, done == actual_done)]
        weak_pending, values = [], dict(direct_present=direct_present, direct_known=direct_known,
                                       direct_serial=serial, direct_completed=done)
        for index in range(2):
            live, present, known = z.Bools(f"weak_{index}_live weak_{index}_use_present weak_{index}_fence_known")
            sent, completed = z.BitVecs(f"weak_{index}_serial weak_{index}_completed", 64)
            actual = z.BitVec(f"weak_{index}_actual_completed", 64)
            weak_pending.append(z.And(live, present, z.Or(z.Not(known), z.ULT(completed, sent))))
            actual_pending.append(z.And(live, present, z.ULT(actual, sent)))
            observations.append(z.Implies(known, completed == actual))
            values.update({f"weak_{index}_live": live, f"weak_{index}_present": present,
                           f"weak_{index}_known": known, f"weak_{index}_serial": sent,
                           f"weak_{index}_completed": completed, f"weak_{index}_actual_completed": actual})
        shared_pending = z.Or(*weak_pending)
        guard = z.And(z.Not(direct_pending), z.Not(shared_pending))
        could_write_late = z.Or(*actual_pending)
        values["direct_actual_completed"] = actual_done
        self.check("driver_guard_rejects_direct_or_weak_pending", observations, z.And(guard, could_write_late))
        self.check("reject_missing_weak_targetset_driver_guard", observations + [
            z.Not(direct_pending), values["weak_0_live"], values["weak_0_present"], values["weak_0_known"],
        ],
                   z.And(z.Not(direct_pending), z.Or(*actual_pending[1:])), "sat", values)
        self.check("reject_missing_direct_driver_guard", observations + [z.Not(shared_pending), direct_present, direct_known],
                   z.And(z.Not(shared_pending), actual_pending[0]), "sat", values)

    def allocation_lifetime(self):
        direct_refs, shared_refs = z.Ints("gpu_direct_refs gpu_targetset_refs")
        known = z.Bool("paging_fence_known")
        target, done = z.BitVecs("paging_target paging_completed", 64)
        pending = z.Or(z.Not(known), z.ULT(done, target))
        gpu_hold = z.Or(direct_refs > 0, shared_refs > 0)
        retained_references = direct_refs + shared_refs + z.If(pending, 1, 0)
        alive = retained_references > 0
        assumptions = [direct_refs >= 0, shared_refs >= 0]
        values = dict(direct_refs=direct_refs, shared_refs=shared_refs,
                      paging_known=known, paging_target=target, paging_completed=done)
        self.check("gpu_references_and_paging_both_keep_old_allocation", assumptions,
                   z.And(z.Or(gpu_hold, pending), z.Not(alive)))
        self.check("reject_missing_paging_retention", assumptions + [z.Not(gpu_hold), known],
                   z.And(pending, direct_refs + shared_refs == 0), "sat", values)
        self.check("reject_missing_gpu_reference_retention", assumptions + [z.Not(pending)],
                   z.And(gpu_hold, z.If(pending, 1, 0) == 0), "sat", values)

    def preflight_transaction(self):
        registry, marks, selected = z.BitVecs("registry_before marks_before selected_owners", self.BYTE_BITS)
        valid = z.Bools("group_0_preflight group_1_preflight group_2_preflight")
        applying = z.Bools("group_0_at_apply group_1_at_apply group_2_at_apply")
        accepted = z.And(*valid)
        busy = z.Not(accepted)
        after_registry = z.If(accepted, registry & ~selected, registry)
        after_marks = z.If(accepted, marks & ~selected, marks)
        assumptions = [selected != 0, self.subset(selected, registry)]
        self.check("all_groups_preflight_busy_preserves_registry_and_marks", assumptions,
                   z.And(busy, z.Or(after_registry != registry, after_marks != marks)))
        # Single device writer submits no intervening Driver work; completion can only
        # improve an accepted fence observation. This temporal premise is not proved here.
        # The query checks only AND closure under the supplied implications.
        monotone = [z.Implies(before, after) for before, after in zip(valid, applying)]
        self.check("accepted_preflight_cannot_become_busy_without_new_uses", monotone,
                   z.And(accepted, z.Not(z.And(*applying))))
        values = dict(registry=registry, marks=marks, selected=selected,
                      group_0_valid=valid[0], group_1_valid=valid[1], group_2_valid=valid[2])
        old_after_marks = marks & ~selected
        self.check("reject_marks_removed_before_validation", assumptions,
                   z.And(busy, old_after_marks != marks), "sat", values)
        # A successful first group may not be applied before a later group is checked.
        per_group_registry = z.If(valid[0], registry & ~selected, registry)
        self.check("reject_mutation_before_all_groups_preflight", assumptions + [valid[0], z.Not(valid[1])],
                   z.And(busy, per_group_registry != registry), "sat", values)

    def run(self):
        self.exact_bytes_and_runs()
        self.driver_uses()
        self.allocation_lifetime()
        self.preflight_transaction()
        # Refuse a proof artifact if the checked sources changed during the run.
        for relative, digest in self.binding["files"].items():
            if hashlib.sha256((self.root / relative).read_bytes()).hexdigest() != digest:
                raise RuntimeError(f"Source changed during proof: {relative}")
        for path, digest in [(self.model_path, self.model_digest), (self.binding_path, self.binding_digest)]:
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise RuntimeError(f"Model or binding changed during proof: {path}")
        result = dict(solver=z.get_version_string(), source_binding=self.binding,
                      model_sha256=self.model_digest, binding_sha256=self.binding_digest,
                      current_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=self.root, text=True).strip(),
                      scope="manually related bounded models; no Rust/FFI/GPU/weak-memory/scheduling proof",
                      checks=self.results, proved=sum(row["result"] == "unsat" for row in self.results),
                      expected_counterexamples=sum(row["result"] == "sat" for row in self.results))
        (self.output / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({key: result[key] for key in ["solver", "proved", "expected_counterexamples"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=".build/gtav-render-20261206/formal-mapping")
    Review(parser.parse_args().output).run()
