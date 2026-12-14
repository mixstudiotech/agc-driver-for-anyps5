"""Prove both DS lane maps using the actual emitted wave32 and wave64 programs.

EXEC and data are unchanged. Equality of the selected lane for every issuer
preserves the source of a gather and the entire set of contenders of a scatter.
DS arbitration, inactive-lane handling and VALU semantics follow the ISA.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

import z3 as z


def check_code(op, offset, wave, words):
    # Fixture uses v16 for the byte address, v3 for data, v1 for the result.
    # v17 and v18 are free. Allow exactly one DS op and one wait in both modes.
    prefix = []
    address = 16
    if wave == 64:
        add = offset & 127
        if add:
            address = 18
            if add <= 64:
                prefix.append(0x4a242080 + add)
            else:
                prefix += [0x4a2420ff, add]
        prefix += [0xd71f0011, 0x0001fec1, 96,   # mbcnt_lo v17, -1, 96
                   0xd6120011, 0x040222ff | (address << 18), 128]  # bfi v17, 128, v17, vaddr
        address, offset = 17, 0
    expected = prefix + [0xd8000000 | (op << 18) | offset, 0x01000300 | address,
                         0xbfc60000, 0xbfb00000]
    if expected != words:
        raise ValueError(f"unexpected instruction sequence {words}")


def prove(trace, out):
    data = trace.read_bytes()
    rows = re.findall(rb"GFX12_PERMUTE (\d+) (\d+) (\d+) (\[[\d, ]+\])", data)
    cases = {(op, off, w) for op in (178, 179) for off in (0, 4, 127, 128, 255) for w in (32, 64)}
    out.mkdir(parents=True, exist_ok=True)
    queries = []

    def verify(name, equality):
        solver = z.Solver()
        solver.add(z.Not(equality))
        path = out / f"{len(queries):02}.smt2"
        path.write_text(solver.to_smt2(), encoding="ascii")
        replay = z.Solver()
        replay.from_file(str(path))
        if replay.check() != z.unsat:
            raise ValueError(name)
        queries.append(dict(name=name, query=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest()))

    addr, offset = z.BitVecs("byte_address offset", 32)
    lane = z.ZeroExt(26, z.BitVec("lane", 6))
    # MBCNT_LO(-1, seed) counts the set bits below lane in the low 32-bit mask.
    below = (z.BitVecVal(1, 64) << z.ZeroExt(32, lane)) - 1
    count = sum(z.ZeroExt(31, z.Extract(i, i, below)) for i in range(32))

    def selected(effective, bias, mask):
        bfi = ((count + bias) & mask) | (effective & ~mask)
        return z.LShR(bfi, 2) & 63

    def guest(off):
        return (lane & 32) | (z.LShR(addr + off, 2) & 31)

    verify("all byte offsets including carry", selected(addr + (offset & 127), 96, 128) == guest(offset))
    for row in rows:
        op, off, wave = map(int, row[:3])
        cases.remove((op, off, wave))
        words = json.loads(row[3])
        check_code(op, off, wave, words)
        if wave == 64:
            prefix = words[:-10]
            add = 0 if not prefix else prefix[0] - 0x4a242080 if len(prefix) == 1 else prefix[1]
            result = selected(addr + add, words[-8], words[-5])
        else:
            result = z.LShR(addr + (words[-4] & 255), 2) & 31
        verify(f"op {op} offset {off} wave{wave}", z.Implies(z.ULT(lane, wave), result == guest(off)))
    if cases:
        raise ValueError(f"missing permute traces {cases}")

    # Each pair uses two different data registers, as in the refit kernels.
    # A source write, register change, changed low offset or EXEC update must
    # force a fresh index. An offset differing only in bit 7 can share it.
    pairs = re.findall(rb"GFX12_PERMUTE_PAIR (\w+) (\[[\d, ]+\])", data)
    controls = {"pair", "wrapped", "clobber", "register", "offset", "exec"}
    for label, row in pairs:
        name = label.decode("ascii")
        controls.remove(name)
        code = json.loads(row)
        dest = 16 if name == "clobber" else 1
        source = 15 if name == "register" else 16
        off = {"wrapped": 128, "offset": 4}.get(name, 0)
        prefix = [0xd71f0011, 0x1fec1, 96, 0xd6120011, 0x44222ff, 128]
        expected = prefix + [0xdacc0000, (dest << 24) | 0x311]
        if name == "exec":
            expected.append(0xbefe01c1)
        if name == "offset":
            expected.append(0x4a242084)
        if name not in ("pair", "wrapped"):
            reg = 18 if name == "offset" else source
            expected += prefix[:4] + [0x040222ff | (reg << 18), 128]
        expected += [0xdacc0000, 0x05000211, 0xbfc60000, 0xbfb00000]
        if code != expected:
            raise ValueError(f"unexpected address reuse for {name}")
        value = z.BitVec("new_address", 32) if name in ("clobber", "register") else addr
        operand = value + 4 if name == "offset" else value
        second = selected(operand, code[-8], code[-5]) if name not in ("pair", "wrapped") else selected(addr, code[2], code[5])
        verify(f"second gather {name}", second == ((lane & 32) | (z.LShR(value + off, 2) & 31)))
    if controls:
        raise ValueError(f"missing permute pairs {controls}")
    report = dict(trace_sha256=hashlib.sha256(data).hexdigest(), result="unsat", replay=True, queries=queries)
    (out / "result.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(f"PASS {len(queries)} gfx12 lane checks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    prove(args.trace, args.out)
