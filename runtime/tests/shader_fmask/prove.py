"""Check the 4x fallback's actual SALU guard and packed fragment IDs.

The input contract is four independent, fully expanded color samples.
This makes no claim about compressed, unknown or unshaded fragments.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

import z3 as z


def verify(trace, out):
    out.mkdir(parents=True, exist_ok=True)
    source = trace.read_bytes()
    checks = []

    def check(name, claim):
        solver = z.Solver()
        solver.add(z.Not(claim))
        if solver.check() != z.unsat:
            raise ValueError(f"{name} has a counterexample")
        path = out / f"{len(checks):02}.smt2"
        path.write_text(solver.to_smt2(), encoding="ascii")
        replay = z.Solver()
        replay.from_file(str(path))
        if replay.check() != z.unsat:
            raise ValueError(f"{name} failed replay")
        checks.append(dict(name=name, query=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest()))

    for y in (0, 1):
        rows = re.findall(rf"FMASK_IR {y} (\d+) (.*)", source.decode("utf-8-sig"))
        rows = rows[next(i for i, row in enumerate(rows) if row[0] == "48"):]
        if [int(op) for op, _ in rows] != [48, 22, 7, 34, 22, 7, 34, 7, 1] + [1]*y + [32, 0, 7]:
            raise ValueError("unexpected guard instruction order")
        args = [list(map(int, re.findall(r"(?:Sgpr|Vgpr|Literal|InlineInt|Some)\((\d+)\)", fields)))
                for _, fields in rows]
        saved, one, zero = args[0]
        scc = z.Bool("scc")
        value = z.If(scc, one, zero)
        for line in (7, -1):
            if args[line][0] != saved:
                raise ValueError("SCC restore register differs")
            check(f"restore SCC on path {line} y={y}", (value != args[line][1]) == scc)

        a, b = z.BitVecs("word1 word3", 32)
        passed = []
        for i, src, word in [(1, 9, a), (4, 11, b)]:
            tmp, reg, mask = args[i]
            compare_reg, expected = args[i+1]
            if tmp == saved or tmp != compare_reg or reg != src or args[i+2] != args[3]:
                raise ValueError("wrong T# guard register or branch")
            passed.append(word & mask == expected)
        spec = z.And(z.Extract(28, 20, a) == 161, z.Extract(31, 28, b) == 9)
        check(f"guard iff 2D FMASK8_S4_F4 y={y}", z.And(*passed) == spec)
        if args[8][0] != 4 or (y and args[9] != [5, 0]):
            raise ValueError("wrong packed load destination or high word")
        packed = z.BitVecVal(args[8][1], 32)
        logical = z.BitVec("coverage_sample", 32)
        physical = z.LShR(packed, logical * 4) & 15
        check(f"GetFptr selects the same expanded sample y={y}",
              z.Implies(z.ULT(logical, 4), physical == logical))
        samples = z.Array("expanded_samples", z.BitVecSort(32), z.BitVecSort(32))
        check(f"expanded sample bits unchanged y={y}",
              z.Implies(z.ULT(logical, 4), samples[physical] == samples[logical]))
    # In the two-block fixture each load defines s[4:11]. Uses of that
    # range consume an in-place conversion. Other sources are temporaries
    # converted at use. Treat conversion as an arbitrary pure function,
    # including non-idempotent ones, and allow two unrelated T# values.
    rows = re.findall(rb"FMASK_REUSE ([13]) ([01]) ([01]) (\[[0-9, ]+\])", source)
    keys = {(int(m), int(a), int(b)) for m, a, b, _ in rows}
    if len(rows) != 8 or keys != {(m, a, b) for m in (1, 3) for a in (0, 1) for b in (0, 1)}:
        raise ValueError("incomplete FMASK reaching-definition traces")
    desc = z.BitVecSort(256)
    convert = z.Function("convert", desc, desc)
    old, new = z.Consts("old new", desc)
    for mask, first, reload, values in rows:
        regs = json.loads(values)
        if len(regs) != 4 or any(r not in (4, 12) for r in regs):
            raise ValueError("expected guest s[4:11] or converted temporary s[12:19]")
        valid = []
        for side in (0, 1):
            value = new if side and int(reload) else old
            uses = regs[2*side:2*side+2]
            resident = convert(value) if 4 in (uses if int(reload) else regs) else value
            guarded = bool(int(first)) == (side == 0)
            if guarded:
                valid.append(resident == value)  # the guard reads unconverted format and type
            for r in uses:
                actual = resident if r == 4 else convert(resident)
                valid.append(actual == convert(value))
        check(f"guest T# and ordinary path mask={int(mask)} first={int(first)} reload={int(reload)}",
              z.And(*valid))
    waits = re.findall(rb"FMASK_JOIN (32|64) (\d+)", source)
    if sorted(int(wave) for wave, _ in waits) != [32, 64]:
        raise ValueError("missing wave32 or wave64 join trace")
    for wave, word in waits:
        pending = z.Bool("pending_salu")
        op = z.BitVecVal(int(word), 32)
        retires = op & 0xffff0001 == 0xbf880000
        check(f"joined read has no pending scalar write wave{int(wave)}",
              z.Not(z.And(pending, z.Not(retires))))
    report = dict(result="unsat", replay=True, trace_sha256=hashlib.sha256(source).hexdigest(), queries=checks)
    (out / "result.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(f"PASS {len(checks)} expanded FMASK checks")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("trace", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    arguments = cli.parse_args()
    verify(arguments.trace, arguments.out)
