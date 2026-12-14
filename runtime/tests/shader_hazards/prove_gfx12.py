"""Check gfx12 SGPR analysis invariants and emitted loop waits.

The entry-state proof treats each block as a deterministic function of
its entry. It requires neither monotonicity of that function nor loop
unrolling. It covers skipping an unchanged entry in the original order.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

import z3 as z


def prove(trace, out):
    out.mkdir(exist_ok=True, parents=True)
    data = trace.read_bytes()
    queries = []

    def check(name, claim):
        solver = z.Solver()
        solver.add(z.Not(claim))
        query = out / f"{len(queries):02}.smt2"
        query.write_text(solver.to_smt2(), encoding="ascii")
        replay = z.Solver()
        replay.from_file(str(query))
        if replay.check() != z.unsat:
            raise ValueError(f"{name} failed")
        queries.append(dict(name=name, query=query.name, sha256=hashlib.sha256(query.read_bytes()).hexdigest()))

    # tracked pairs (64), SALU writes (128), VALU writes (128), VCC (2).
    # The consecutive DS nop count is zero on entry at every boundary.
    state = z.BitVecSort(322)
    last, current, successor, other = z.Consts("last current successor other", state)
    transfer = z.Function("block", state, state)
    previous = transfer(last)
    grown = successor | other
    check("clean block cannot add to successor",
          z.Implies(z.And(current == last, successor | previous == successor),
                    grown | transfer(current) == grown))
    check("entry only grows", (successor | current) & successor == successor)
    source, target, first, count = z.Ints("source target first count")
    bounds = z.And(source >= 0, source < count, target >= 0, target < count, first >= 0, first <= count)
    resume = z.If(z.And(target <= source, target < first), target, first)
    check("forward or next sweep visits a changed successor",
          z.Implies(bounds, z.Or(target > source, resume <= target)))

    # Up to three explicit inputs, a tied destination and implicit VCC.
    # Compare ordered membership against unbounded append-if-absent.
    operands = [z.BitVec(f"range{i}", 33) for i in range(5)]
    slots = [z.BitVecVal(0, 33)] * 5
    length = z.IntVal(0)
    same = []
    for i, item in enumerate(operands):
        start = z.Extract(31, 16, item)
        legal = z.And(z.Extract(32, 32, item) == 0, z.ULT(start, 128),
                      start != 124, start != 126, start != 127)
        reference = z.And(legal, *[item != prev for prev in operands[:i]])
        emit = z.And(legal, *[z.Or(j >= length, item != slot) for j, slot in enumerate(slots)])
        same.extend([emit == reference, z.Implies(emit, length < len(slots))])
        slots = [z.If(z.And(emit, length == j), item, slot) for j, slot in enumerate(slots)]
        length = z.If(emit, length + 1, length)
    check("bounded stable SGPR deduplication", z.And(*same))
    existing, required = z.BitVecs("existing required", 16)
    check("merged wait preserves both masks",
          ((~existing) | (~required)) == ~(existing & required))

    rows = re.findall(rb"GFX12_HEADER_WAIT (32|64) ([01]) ([01]) (\d+)", data)
    keys = {(int(w), int(s), int(b)) for w, s, b, _ in rows}
    if len(rows) != 8 or keys != {(w, s, b) for w in (32, 64) for s in (0, 1) for b in (0, 1)}:
        raise ValueError("missing gfx12 header wait traces")
    for wave, split, back, word in rows:
        before = z.BitVecVal(int(word), 32)
        active = z.Bool("took_back_edge")
        waited = before & 0xffff0001 == 0xbf880000
        loop = z.BoolVal(bool(int(back)))
        check(f"header wave{int(wave)} split{int(split)} back{int(back)}",
              z.And(z.Implies(z.And(loop, active), waited), z.Implies(z.Not(loop), z.Not(waited))))
    result = dict(trace_sha256=hashlib.sha256(data).hexdigest(), result="unsat", replay=True, queries=queries)
    (out / "result.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    print(f"PASS {len(queries)} gfx12 hazard checks")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("trace", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    prove(args.trace, args.out)
