"""Compare both Rust LOAD orders against PAL CmdSetInputAssemblyState.

Only for draws with a complete linked UC group and a matching hull update.
This does not prove that an arbitrary application obeys that precondition.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path
import z3 as z


def verify(trace, out):
    data = trace.read_bytes()
    rows = re.findall(rb"TESS ([01]) (\d+) (\d+) (\d+)", data)
    observed = {(int(mode), int(cp)): (int(a), int(b)) for mode, cp, a, b in rows}
    domain = {(m, n) for m in range(2) for n in range(1, 33)}
    if set(observed) != domain or len(rows) != len(domain):
        raise ValueError("Need both modes and all patch sizes")
    out.mkdir(parents=True, exist_ok=True)
    queries = []
    count = z.BitVec("cp", 32)
    valid = z.And(z.UGE(count, 1), z.ULE(count, 32))
    # gfx12_merged_registers.h VGT_PRIMITIVE_TYPE bits 5:0, 11:6, 20:12.
    pal = z.Concat(z.BitVecVal(0, 11), z.Extract(8, 0, z.UDiv(256, count)),
                   z.Extract(5, 0, count), z.BitVecVal(9, 6))
    for mode in range(2):
        for order in range(2):
            actual = z.BitVecVal(0, 32)
            for cp in range(1, 33):
                value = observed[mode, cp][order]
                actual = z.If(count == cp, z.BitVecVal(value, 32), actual)
            claim = actual == pal if mode or order else z.And(actual != pal, actual == 9)
            solver = z.Solver()
            solver.add(valid, z.Not(claim))
            if solver.check() != z.unsat:
                raise ValueError(f"Counterexample mode={mode} order={order} {solver.model()}")
            path = out / f"{mode}{order}.smt2"
            path.write_bytes(solver.to_smt2().encode())
            replay = z.Solver()
            replay.from_file(str(path))
            if replay.check() != z.unsat:
                raise ValueError("Proof replay failed")
            queries.append(dict(mode=mode, order=("CX-UC", "UC-CX")[order],
                                expectation="equals PAL" if mode or order else "reproduces loss",
                                query=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    record = dict(z3=z.get_version_string(), result="unsat", queries=queries, replay=True,
                  trace_sha256=hashlib.sha256(data).hexdigest())
    (out / "result.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print("PASS 4 tessellation checks including one negative baseline, 64 Rust traces")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    verify(args.trace, args.out)
