"""Replay the ray operand packing and post-intersection fixup on four real compiler traces.

Assume the guest shader has loaded its inputs and both ray units report the same
intersection. The ray unit, numerical tolerance of BVH traversal and scheduling
are outside this model. Require the actual emitted opcodes before proving the
register transfers and normalization for all bit patterns.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

import z3 as z


def require(condition, message):
    if not condition:
        raise ValueError(message)


def ray_inputs(name, words, at):
    # The four input kernels load v16:31. Single pointers skip the high word.
    regs = {i: z.BitVec(f"v{i}", 32) for i in range(16, 32)}
    first = [regs[16], regs[18], regs[20], regs[21], regs[22]]
    expected = first + [regs[i] for i in (24, 25, 26, 28, 29, 30)]
    if name == "wide":
        expected.insert(1, regs[17])
    head, data, addr = words[at:at+3]
    require(head == {"wide": 0xd3c68010, "halves": 0xd3c64050}.get(name, 0xd3c64010),
            "unexpected VIMAGE operation")
    dst = 48 if name == "contiguous" else 32
    require(data & 0xffffff == 0x800 | dst, "unexpected destination or BVH descriptor")
    slots = list(addr.to_bytes(4, "little")) + [data >> 24]
    if name == "halves":
        # Start at the already packed A16 inputs v44:46. The half conversion
        # itself is a guest operation. GPU data is not read by this proof.
        x, y, zz, ix, iy, iz = z.BitVecs("x y z ix iy iz", 16)
        a, b, c = z.Concat(y, x), z.Concat(ix, zz), z.Concat(iz, iy)
        expected = first + [z.Concat(ix, x), z.Concat(iy, y), z.Concat(iz, zz)]
        require(words[at-10:at-2] == [
            0xd612003d, 0x04b658ff, 65535, 0xd616003e, 0x0242592e,
            0xd612003f, 0x04ba5aff, 65535,
        ], "expected v_bfi / v_alignbit / v_bfi for packed directions")
        regs[61] = (a & 65535) | (b & ~65535)
        regs[62] = (c << 16) | z.LShR(a, 16)
        regs[63] = (b & 65535) | (c & ~65535)
    else:
        for word in words[14:at-2]:
            require(word & 0xfe00ff00 == 0x7e000300, "expected v_mov_b32")
            regs[(word >> 17) & 255] = regs[word & 255]
    sizes = [2 if name == "wide" else 1, 1, 3, 3]
    if name != "halves":
        sizes.append(3)
    actual = [regs[base+i] for base, count in zip(slots, sizes) for i in range(count)]
    require(len(actual) == len(expected), "operand count")
    require(words[at-2] & ~255 == 0xd6100000 and words[at-1] == (0x02050500 | slots[0]),
            "expected pre-intersection v_bfe_u32 on the node")
    return z.And(*[a == b for a, b in zip(actual, expected)]), dst, (words[at-2] & 255)


def repair(words, at, dst, other):
    # s_wait_bvhcnt 0, AND, XOR, OR, unsigned MIN, ADD -1, two v_bfi.
    mask = other + 1
    expected = [
        0xbfc30000, 0x360000ff | mask << 17 | dst << 9, 0x7fffffff,
        0x3a0000ff | mask << 17 | mask << 9, 0x7f800000,
        0x38000100 | mask << 17 | other << 9 | mask,
        0x26000081 | mask << 17 | mask << 9, 0x4a0000c1 | mask << 17 | mask << 9,
        0xd6120000 | dst, 0x0401ff00 | dst << 18 | mask, 0x7f800000,
        0xd6120000 | (dst+1), 0x0401e500 | (dst+1) << 18 | mask,
    ]
    require(words[at+3:at+3+len(expected)] == expected, "changed wait or miss repair sequence")
    node, n, d = z.BitVecs("node numerator denominator", 32)
    raw = ((n & 0x7fffffff) ^ 0x7f800000) | (z.LShR(node, 2) & 1)
    select = z.If(z.ULT(raw, 1), raw, z.BitVecVal(1, 32)) - 1
    miss = z.And(z.ULT(node & 7, 4), z.Or(n == 0x7f800000, n == 0xff800000))
    return z.And(*[((select & v) | (~select & before)) == z.If(miss, v, before)
                   for v, before in [(0x7f800000, n), (0x3f800000, d)]])


def verify(trace, out):
    data = trace.read_bytes()
    rows = re.findall(rb"RAY_KERNEL (\w+) (\d+) (\d+) (\[[^\n]*\])", data)
    require(len(rows) == 8 and {(n, w) for n, w, _, _ in rows} ==
            {(n, w) for n in [b"contiguous", b"halves", b"wide", b"scattered"] for w in [b"32", b"64"]},
            "need four compiler traces per wave size")
    out.mkdir(parents=True, exist_ok=True)
    checks = []
    for name, wave, pc, code in rows:
        words, at = json.loads(code), int(pc)
        operands, dst, other = ray_inputs(name.decode(), words, at)
        for label, predicate in [("inputs", operands), ("miss", repair(words, at, dst, other))]:
            check = f"{name.decode()}-{wave.decode()}-{label}"
            solver = z.Solver()
            solver.add(z.Not(predicate))
            query = out / (check + ".smt2")
            query.write_text(solver.to_smt2(), encoding="utf8")
            replay = z.Solver()
            replay.from_file(str(query))
            require(replay.check() == z.unsat, check)
            checks.append(dict(name=check, query=query.name, sha256=hashlib.sha256(query.read_bytes()).hexdigest()))
    report = dict(trace_sha256=hashlib.sha256(data).hexdigest(), queries=checks, replay=True, result="unsat")
    (out / "result.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print("PASS", len(checks), "ray packing and miss checks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    verify(args.trace, args.out)
