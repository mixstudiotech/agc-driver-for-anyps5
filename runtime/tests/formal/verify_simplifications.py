"""Source-bound SMT models for the 2026-12-06 simplification review.

These are manually related models of Rust operations, not verification of the
Rust compiler, standard library, atomics, FFI, or GPU execution. See README.md.
"""
from pathlib import Path
import argparse
import hashlib
import json
import re
import subprocess
import time

import z3 as z


class Review:
    def __init__(self, output):
        self.root = Path(__file__).resolve().parents[3]
        self.output = Path(output).resolve()
        self.output.mkdir(parents=True, exist_ok=True)
        self.results = []
        bindings = json.loads(Path(__file__).with_name("source-bindings.json").read_text())
        self.sources = {}
        for relative, digest in bindings["files"].items():
            contents = (self.root / relative).read_bytes()
            actual = hashlib.sha256(contents).hexdigest()
            if actual != digest:
                raise RuntimeError(f"Source changed: {relative}; review the model before rebinding")
            self.sources[relative] = contents.decode("utf-8")
        self.binding = bindings
        self.old_sources = self.sources
        if "baseline" in bindings:
            baseline = bindings["baseline"]
            self.old_sources = {}
            for relative, digest in baseline["files"].items():
                contents = subprocess.check_output(
                    ["git", "show", baseline["commit"] + ":" + relative], cwd=self.root)
                if hashlib.sha256(contents).hexdigest() != digest:
                    raise RuntimeError(f"Baseline changed: {relative}")
                self.old_sources[relative] = contents.decode("utf-8")

    def check(self, name, assumptions, violation, expected="unsat", witnesses=None):
        solver = z.Solver()
        solver.set(timeout=30000)
        solver.add(*assumptions)
        # Check premise consistency separately: an impossible premise is not a proof.
        premise = solver.check()
        if premise != z.sat:
            raise RuntimeError(f"{name}: inconsistent or undecided premises: {premise}")
        solver.add(violation)
        (self.output / f"{name}.smt2").write_text(solver.to_smt2())
        start = time.perf_counter()
        status = solver.check()
        result = dict(name=name, expected=expected, result=str(status),
                      premises="sat", seconds=round(time.perf_counter() - start, 6))
        if status == z.sat:
            model = solver.model()
            result["counterexample"] = {
                key: str(model.eval(value, model_completion=True))
                for key, value in (witnesses or {}).items()
            }
            (self.output / f"{name}.model.txt").write_text(str(model))
        self.results.append(result)
        print(f"{name}: {status} (expected {expected})", flush=True)
        if str(status) != expected:
            raise RuntimeError(f"{name}: unexpected result {status}")

    def queue_conversions(self):
        # Read the actual match arms instead of assuming that all copies agree.
        assert re.search(r"pub enum Queue\s*\{\s*Graphics,\s*Compute,\s*ComputeQueue\(u8\),\s*\}",
                         self.sources["runtime/src/residency/mod.rs"]), "Queue input domain changed"
        pattern = (r"match queue\s*\{\s*Queue::Graphics\s*=>\s*(Self|QueueKind)::(\w+),"
                   r"\s*Queue::Compute\s*=>\s*(?:Self|QueueKind)::(\w+),"
                   r"\s*Queue::ComputeQueue\(index\)\s*=>\s*(?:Self|QueueKind)::(\w+)\(index\),\s*\}")
        tag, index = z.Int("queue_tag"), z.BitVec("queue_index", 8)
        # Full residency::Queue domain: two nullary constructors and ComputeQueue(u8).
        def expression(groups):
            ids = {"Graphics": 0, "Compute": 1, "ComputeQueue": 2}
            if groups[3] != "ComputeQueue":
                raise RuntimeError("Unsupported queue conversion: update model")
            return z.If(tag == 0, ids[groups[1]], z.If(tag == 1, ids[groups[2]], 2)), index
        canonical = re.findall(pattern, self.sources["runtime/src/backend/mod.rs"])
        assert len(canonical) == 1
        want_tag, want_index = expression(canonical[0])
        for number, relative in enumerate([
            "runtime/src/gpu/agc/device.rs", "runtime/src/scheduler/gpu.rs",
            "runtime/src/residency/wddm.rs", "runtime/src/residency/linux.rs",
        ]):
            copies = re.findall(pattern, self.old_sources[relative])
            assert len(copies) == 1, relative
            if "baseline" in self.binding:
                assert "fn kind(" not in self.sources[relative], relative
                assert "QueueKind::from(queue)" in self.sources[relative], relative
            got_tag, got_index = expression(copies[0])
            self.check(f"queue_conversion_{number + 1}", [tag >= 0, tag <= 2],
                       z.Or(got_tag != want_tag, z.And(tag == 2, got_index != want_index)))

    def batch_metadata(self):
        stub = z.Datatype("Stub")
        stub.declare("stub", ("address", z.BitVecSort(64)), ("dwords", z.BitVecSort(32)))
        stub = stub.create()
        waiting = z.Const("waiting", z.SeqSort(stub))
        count = z.Int("count")
        prefix = z.SubSeq(waiting, 0, count)
        valid = [count > 0, count <= z.Length(waiting), z.Length(waiting) <= 2**64 - 1]
        self.check("batch_constructor", valid, z.Or(
            z.Length(prefix) != count,
            stub.address(prefix[0]) != stub.address(waiting[0]),
            stub.address(prefix[count - 1]) != stub.address(waiting[count - 1])))
        # Induction: empty running queue; append a constructor-valid Batch; leave
        # its buffers unchanged; remove whole batches. Retirement is prefix deletion.
        i, j, length, removed = z.Ints("i j running_length removed")
        good = z.Function("metadata_matches_buffers", z.IntSort(), z.BoolSort())
        invariant = z.ForAll(i, z.Implies(z.And(i >= 0, i < length), good(i)))
        self.check("batch_empty_invariant", [length == 0], z.Not(invariant))
        self.check("batch_append_preserves_invariant", [
            length >= 0, invariant, j >= 0, j <= length,
        ], z.Not(z.If(j == length, True, good(j))))
        self.check("batch_retirement_preserves_invariant", [
            length >= 0, removed >= 0, removed <= length, invariant,
            j >= 0, j < length - removed,
        ], z.Not(good(j + removed)))
        # Observer equivalence once the constructor invariant holds, including
        # first/last addresses and count used by stalled()/report().
        old_count = z.Int("old_count")
        old_first, old_last = z.BitVecs("old_first old_last", 64)
        buffers = z.Const("buffers", z.SeqSort(stub))
        invariant = [z.Length(buffers) > 0, old_count == z.Length(buffers),
                     old_first == stub.address(buffers[0]),
                     old_last == stub.address(buffers[z.Length(buffers) - 1])]
        self.check("batch_observers", invariant, z.Or(
            old_count != z.Length(buffers), old_first != stub.address(buffers[0]),
            old_last != stub.address(buffers[z.Length(buffers) - 1])))

    def driver_replies(self):
        serial, completed = z.BitVecs("serial completed", 64)
        present = z.Bool("serial_is_some")
        old_immediate = z.If(present, z.UGE(completed, serial), True)
        helper_immediate = z.Or(z.Not(present), z.UGE(completed, serial))
        self.check("finish_driver_immediate_or_queued", [], old_immediate != helper_immediate)
        success = z.Bool("conversion_success")
        old_queued = z.And(success, present, z.Not(z.UGE(completed, serial)))
        old_send_ok = z.And(success, z.Or(z.Not(present), z.UGE(completed, serial)))
        new_queued = z.And(success, present, z.ULT(completed, serial))
        new_send_ok = z.And(success, z.Not(z.And(present, z.ULT(completed, serial))))
        # Observable routes: 0 sends Ok, 1 enqueues, 2 sends Err and returns Err.
        old_route = z.If(z.Not(success), 2, z.If(old_immediate, 0, 1))
        new_route = z.If(new_queued, 1, z.If(success, 0, 2))
        self.check("finish_driver_conversion_outcomes", [], z.Or(
            old_queued != new_queued, old_send_ok != new_send_ok,
            old_route != new_route))
        # A generic retire-prefix helper must preserve the *first incomplete*
        # boundary, even for a non-monotone serial sequence. No sortedness premise.
        seq = z.Const("pending_serials", z.SeqSort(z.BitVecSort(64)))
        old, new, i = z.Ints("old_cut new_cut prefix_index")
        def boundary(cut):
            return z.And(cut >= 0, cut <= z.Length(seq),
                         z.ForAll(i, z.Implies(z.And(i >= 0, i < cut), z.ULE(seq[i], completed))),
                         z.Or(cut == z.Length(seq), z.UGT(seq[cut], completed)))
        self.check("retire_prefix_cut_is_unique", [boundary(old), boundary(new)], old != new)
        tokens = z.Const("pending_reply_tokens", z.SeqSort(z.BitVecSort(64)))
        self.check("retire_partition_retains_order", [
            z.Length(tokens) == z.Length(seq), boundary(old),
        ], z.Concat(z.SubSeq(tokens, 0, old), z.SubSeq(tokens, old, z.Length(tokens) - old)) != tokens)
        # Explicit negative control for replacing a front-pop loop by a filter.
        self.check("reject_filtering_past_incomplete_front", [completed == 1],
                   z.And(z.UGT(z.BitVecVal(2, 64), completed), z.ULE(z.BitVecVal(1, 64), completed)),
                   expected="sat", witnesses={"completed": completed})

    def hold_removal(self):
        holds = z.Array("holds", z.BitVecSort(64), z.BoolSort())
        queue = z.BitVec("held_queue", 64)
        once = z.Store(holds, queue, False)
        twice = z.Store(once, queue, False)
        self.check("duplicate_hold_remove", [], once != twice)
        due = z.Bool("flush_returns_due")
        # Removing the *inner* remove would miss a successful flush returning false.
        self.check("reject_removing_inner_hold_clear", [z.Select(holds, queue), z.Not(due)],
                   z.Select(holds, queue) != z.Select(once, queue), expected="sat",
                   witnesses={"flush_returns_due": due, "held_before": z.Select(holds, queue)})

    @staticmethod
    def wait_result(function, value, reference, mask, fallback):
        lhs = value & mask
        return z.If(function == 0, True, z.If(function == 1, z.ULT(lhs, reference),
               z.If(function == 2, z.ULE(lhs, reference), z.If(function == 3, lhs == reference,
               z.If(function == 4, lhs != reference, z.If(function == 5, z.UGE(lhs, reference),
               z.If(function == 6, z.UGT(lhs, reference), fallback)))))))

    def unsafe_merges(self):
        function = z.BitVec("wait_function", 32)
        value, reference, mask = z.BitVecs("value reference mask", 64)
        execution = self.wait_result(function, value, reference, mask, False)
        diagnostic = self.wait_result(function, value, reference, mask, True)
        self.check("wait_comparison_valid_functions", [z.ULE(function, 6)], execution != diagnostic)
        self.check("reject_wait_default_policy_merge", [function == 7], execution != diagnostic,
                   expected="sat", witnesses={"function": function, "execution": execution, "diagnostic": diagnostic})
        explicit_policy = z.If(z.UGT(function, 6), True, execution)
        self.check("wait_comparison_explicit_policy", [], explicit_policy != diagnostic)

        base, address = z.BitVecs("display_base display_address", 64)
        offset = address - base
        # DisplaySlot::{BYTES=32, STATE=24, SLOTS=8*(16+2)}.
        diagnostic_slot = z.And(z.UGE(address, base), z.ULT(offset, 144 * 32), z.URem(offset, 32) == 24)
        encoder_slot = z.And(base != 0, diagnostic_slot)
        self.check("display_slot_nonzero_base", [base != 0], encoder_slot != diagnostic_slot)
        self.check("reject_display_zero_base_merge", [base == 0, address == 24],
                   encoder_slot != diagnostic_slot, expected="sat",
                   witnesses={"base": base, "address": address, "encoder": encoder_slot, "diagnostic": diagnostic_slot})

        no_writes, before, after, needed = z.Bools("proven_no_writes protected_before protected_after needed")
        current = z.And(z.Or(no_writes, before), needed, z.Or(no_writes, after))
        remove_recheck = z.And(z.Or(no_writes, before), needed)
        self.check("inline_guard_boolean_factoring", [],
                   current != z.And(needed, z.Or(no_writes, z.And(before, after))))
        self.check("reject_removing_inline_protection_recheck", [
            z.Not(no_writes), before, z.Not(after), needed,
        ], current != remove_recheck, expected="sat", witnesses={
            "proven_no_writes": no_writes, "protected_before": before,
            "protected_after": after, "needed": needed,
            "current_accepts": current, "without_recheck_accepts": remove_recheck})

    def computed_borrow(self):
        old = z.Array("jump_guest_sgprs", z.IntSort(), z.BitVecSort(32))
        arbitrary = z.Array("dispatch_work_sgprs", z.IntSort(), z.BitVecSort(32))
        source, destination, first, count, observed = z.Ints("jump_source jump_destination dispatch_first dispatch_count observed_sgpr")
        call = z.Bool("jump_is_call")
        returned = z.BitVec("guest_return_pc", 64)
        low, high = z.Extract(31, 0, returned), z.Extract(63, 32, returned)
        assumptions = [source >= 0, source <= 104, destination >= 0, destination <= 104,
                       first >= 0, first + count <= 106, z.Or(count == 4, count == 8), observed >= 0, observed < 106]
        original_low, original_high = z.Select(old, source), z.Select(old, source + 1)
        copied = z.Store(z.Store(old, first, original_low), first + 1, original_high)
        captured_low, captured_high = z.Select(copied, first), z.Select(copied, first + 1)
        self.check("computed_jump_captures_original_target", assumptions,
                   z.Concat(captured_high, captured_low) != z.Concat(original_high, original_low))
        physical = z.If(call, z.Store(z.Store(copied, destination, low), destination + 1, high), copied)
        saved = old
        for index, value in [(destination, low), (destination + 1, high)]:
            saved = z.If(z.And(call, index >= first, index < first + count), z.Store(saved, index, value), saved)
        physical = z.Store(z.Store(physical, first, captured_low), first + 1, captured_high)
        register = z.Int("dispatch_register")
        worked = z.Lambda(register, z.If(z.And(register >= first, register < first + count),
                                       z.Select(arbitrary, register), z.Select(physical, register)))
        restored, wrong_return = worked, worked
        for k in range(8):
            restored = z.If(k < count, z.Store(restored, first + k, z.Select(saved, first + k)), restored)
            wrong_return = z.If(k < count, z.Store(wrong_return, first + k, z.Select(old, first + k)), wrong_return)
        expected = z.If(call, z.Store(z.Store(old, destination, low), destination + 1, high), old)
        self.check("computed_landing_restores_guest_registers", assumptions,
                   z.Select(restored, observed) != z.Select(expected, observed))
        self.check("reject_restoring_old_call_destination", assumptions + [call, destination == first, observed == destination],
                   z.Select(wrong_return, observed) != z.Select(expected, observed), expected="sat",
                   witnesses={"source": source, "destination": destination, "first": first, "return_pc": returned})
        self.check("reject_skipping_computed_landing_restore", assumptions + [z.Not(call), observed == first],
                   z.Select(worked, observed) != z.Select(expected, observed), expected="sat",
                   witnesses={"source": source, "first": first, "count": count})

    def run(self):
        self.queue_conversions()
        self.batch_metadata()
        self.driver_replies()
        self.hold_removal()
        self.unsafe_merges()
        self.computed_borrow()
        result = dict(solver=z.get_version_string(), source_binding=self.binding,
                      current_commit=subprocess.check_output(
                          ["git", "rev-parse", "HEAD"], cwd=self.root, text=True).strip(),
                      scope="manually related SMT models; no Rust/FFI/GPU/weak-memory proof",
                      checks=self.results,
                      proved=sum(row["result"] == "unsat" for row in self.results),
                      expected_counterexamples=sum(row["result"] == "sat" for row in self.results))
        (self.output / "result.json").write_text(json.dumps(result, indent=2))
        print(json.dumps({key:result[key] for key in ["solver", "proved", "expected_counterexamples"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=".build/formal-review-20261206")
    Review(parser.parse_args().output).run()
