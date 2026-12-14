"""Replay the ring tests' ACP-independent PM4 traces with Python and z3-solver.

Use APS5_GFX12_PROOF_TRACE=1 and cargo test --test cmd_tables -- --nocapture
--test-threads=1. Scope: packet packing, call range and the SDK rollover budget.
The offline IB2 call model executes the selected body once and returns to the
next packet. The first-segment fixture is synthetic. The model does not cover
host residency, device firmware, empty LOAD behavior or guest scheduling.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

import z3 as z

# 23 context companions with space for one RMW each plus the stage slots.
GFX12_SUFFIX_DW = 23 * 4 + 15


def active_packets(words):
    """Discard padding only. Preserve the exact order, predicates and payloads."""
    pc = 0
    while pc < len(words):
        header = words[pc]
        opcode = (header >> 8) & 255
        if header >> 30 != 3 or opcode not in (0x10, 0x51, 0x69, 0x76, 0x79):
            raise ValueError("Unexpected control flow in suffix")
        n = 1 if header == 0xffff1000 else 2 + (header >> 16 & 0x3fff)
        if pc + n > len(words) or (opcode != 0x10 and n != (4 if opcode == 0x51 else 3)):
            raise ValueError("Bad companion packet length")
        if opcode != 0x10:
            yield words[pc:pc + n]
        pc += n


def check_rollover(traces, stencil_sizes, prove):
    if len(traces) != 1:
        raise ValueError("Expected a single synthetic gfx12 first segment")
    first, full, end = map(json.loads, traces[0])
    if (len(first) != 31 or len(full) != 5 + GFX12_SUFFIX_DW or len(end) != 16
            or first[0] != 0xc0065800 or first[8] != 0xc0079300
            or first[17:22] != full[:5] or full[0] != 0xc0039f00 or full[4] != 6
            or first[22] != 0xc0023f00 or first[25] != len(full) - 5
            or first[26:] != [0xc0036300, 8, 0, 0x80000000, 0]
            or end[0] != 0xc0065800 or end[8] != 0xc0064900):
        raise ValueError("Unexpected invalidate, wait, CX, SH, writeback or release layout")

    # A finalized copy of this one material can fit without a non-chain IB.
    # This is not a replacement patch layout. Earlier appends can change the
    # required size, and every filtering decision must follow the last patch.
    active = list(active_packets(full[5:]))
    compact = full[:5] + [dw for packet in active for dw in packet]
    if len(compact) != 17 or len(active) != 4:
        raise ValueError("Unexpected one-attachment companion footprint")
    compact += [0xc0011000, 0, 0]
    if list(active_packets(compact[5:])) != active:
        raise ValueError("Changed a register update")
    # Only replace a known, abandoned, unpatched SH on the completed copy.
    candidate = first[:17] + compact + [0xc0031000, *first[27:]] + end
    if candidate[:17] != first[:17] or candidate[-16:] != end or len(candidate) != 58:
        raise ValueError("Lost synchronization or changed the tail")
    width = z.Int("reserved_cx_dw")
    fits = z.And(8 + 9 + width + 5 + 256 <= 302,
                 8 + 8 + width + 5 + 5 + 256 <= 302)
    prove("stable CX reservation for both segment layouts is at most 20 DW",
          fits == (width <= 20), width >= 5)
    prove("one material fits and forces next SH scratch allocation to roll over",
          z.And(fits, 8 + 9 + width + 5 + 512 > 302), width >= 17, width <= 20)
    if stencil_sizes != {3: 22, 5: 18, 6: 18}:
        raise ValueError("Missing partial and complete stencil counterexamples")
    prove("no stable inline reservation fits every recorded gfx12 stencil update",
          z.And(*(5 + n > width for n in stencil_sizes.values())), fits, width >= 5)
    old, new = z.BitVecs("initial_space initial_capacity", 32)
    # The SDK's pointer arithmetic uses sizeof(register pair) == 8. A
    # freshly opened packet is not the same as a callback's null placeholder.
    offset = (new - old) * 8
    prove("an initial empty chunk can leave a nonzero SH placeholder",
          z.And(offset == first[27], offset != 0), old == -1, new == 0)


def select(words, index):
    val = z.BitVecVal(0, 32)
    for k, word in enumerate(words):
        val = z.If(index == k, z.BitVecVal(word, 32), val)
    return val


def check_linear(rows, prove):
    counts = []
    for row in rows:
        first, second, reference, output = map(json.loads, row)
        if (len(first) != 35 or len(second) != 45 or len(reference) != 5 + GFX12_SUFFIX_DW
                or first[17:22] != reference[:5] or first[22] != 0xc0021000
                or first[25] != int.from_bytes(b"CX12", "little")
                or first[26:31] != [0xc0036300, 8, 0, 0x80000000, 0]
                or first[31:] != [0xc0023f00, 0x598, 2, 0x900000 | len(second)]
                or second[8:13] != [0xc0036400, 0, 0, 0x80000000, 0]):
            raise ValueError("Changed SDK chain, CX marker or empty register placeholders")
        counts.append(reference[4])
        nop = [0xc0031000, 0, 0, 0, 0]
        expected = first[:17] + reference + nop + second[:8] + nop + second[13:]
        if len(output) != len(first) + len(second) - 4 + GFX12_SUFFIX_DW - 4 or len(output) != len(expected):
            raise ValueError("Linear primary extent changed")
        pc = 0
        while pc < len(output):
            head = output[pc]
            op = head >> 8 & 255
            n = 1 if head == 0xffff1000 else 2 + (head >> 16 & 0x3fff)
            if head >> 30 != 3 or pc + n > len(output) or op == 0x3f:
                raise ValueError("Invalid primary or residual IB")
            if op in (0x63, 0x64, 0x9f) and (n != 5 or not output[pc + 4]):
                raise ValueError("Residual empty LOAD")
            pc += n
        i = z.Int("linear_dw")
        prove(f"linear primary matches inline CX plus original waits and signals, {counts[-1]} pairs",
              select(output, i) == select(expected, i), i >= 0, i < len(output))
    if sorted(counts) != [3, 5, 6]:
        raise ValueError("Missing linear ring traces")


def verify(trace, out):
    out.mkdir(parents=True, exist_ok=True)
    checked = []

    def prove(name, claim, *premises):
        s = z.Solver()
        s.add(*premises)
        if s.check() != z.sat:
            raise RuntimeError("Unreachable premises: " + name)
        s.add(z.Not(claim))
        if s.check() != z.unsat:
            raise RuntimeError(f"{name} counterexample: {s.model()}")
        data = s.to_smt2().encode()
        path = out / f"{len(checked) + 1:02}.smt2"
        path.write_bytes(data)
        replay = z.Solver()
        replay.from_file(str(path))
        if replay.check() != z.unsat:
            raise RuntimeError("Failed replay: " + name)
        checked.append(dict(name=name, query=path.name, sha256=hashlib.sha256(data).hexdigest()))

    text = trace.read_text(encoding="utf-8-sig")
    triple = r"(\[[\d, ]+\]) (\[[\d, ]+\]) (\[[\d, ]+\])"
    levels = set()
    for row in re.findall("LEVEL " + triple, text):
        stub, successor, call = map(json.loads, row)
        if any(len(ib) != 4 or ib[0] != 0xc0023f00 for ib in (stub, successor, call)):
            raise ValueError("Expected three graphics INDIRECT_BUFFER packets")
        if (stub[3], successor[3]) != (0x90000d, 0x900009) or call[3] not in (35, GFX12_SUFFIX_DW):
            raise ValueError("Bad CHAIN, VALID, length or call flags")
        # A CHAIN replaces the current IB. A non-chain call returns once at
        # the end of its straight-line suffix. Induct on completed segments.
        levels.add(call[3])
        segments = z.Int("completed_segments")
        entry = 1 + (1 - (stub[3] >> 20 & 1))
        push = 1 - (call[3] >> 20 & 1)
        step = push - 1 + (1 - (successor[3] >> 20 & 1))
        current = entry + segments * step
        prove(f"primary ring at every segment, {call[3]} DW suffix",
              z.And(current == 1, current + push == 2, current + push - 1 == 1), segments >= 0)
    if levels != {35, GFX12_SUFFIX_DW}:
        raise ValueError("Missing host queue traces")
    seen = set()
    stencil_sizes = {}
    emitted = re.findall("RING " + triple, text)
    for row in emitted:
        ring, inline, stored = map(json.loads, row)
        # PAL gfx12CmdUtil.cpp BuildIndirectBuffer, graphics non-chain call.
        # The 5-DW direct LOAD must still name the same private chunk.
        if (len(ring) != 9 or ring[:5] != inline[:5] or ring[0] != 0xc0039f00
                or ring[5] != 0xc0023f00 or ring[6] & 3 or ring[7] >> 16
                or ring[8] != len(inline) - 5 or len(stored) != (ring[8] + 1) // 2 * 2):
            raise ValueError("Bad LOAD, call or backing extent")
        n, count = ring[8], ring[4]
        # Decode packet boundaries independently. NOP, CONTEXT_REG_RMW
        # and SET_{CONTEXT,SH,UCONFIG}_REG cannot transfer control.
        active_size = sum(map(len, active_packets(stored[:n])))
        if n == GFX12_SUFFIX_DW:
            stencil_sizes[count] = active_size
        seen.add((n, count))
        i = z.Int("index")
        # A symbolic selection covers every reachable dword, excluding pair padding.
        actual = z.If(i < 5, select(ring[:5], i), select(stored, i - 5))
        prove(f"expanded {n} DW, {count} pairs", actual == select(inline, i), i >= 0, i < 5 + n)
    if seen != {(n, count) for n in [35, GFX12_SUFFIX_DW] for count in [3, 5, 6]}:
        raise ValueError("Missing a host or append trace")
    check_rollover(re.findall("ROLLOVER " + triple, text), stencil_sizes, prove)
    check_linear(re.findall("LINEAR " + triple + r" (\[[\d, ]+\])", text), prove)
    lo, hi = z.BitVecs("lo hi", 32)
    pair = z.ZeroExt(32, lo) | (z.ZeroExt(32, hi) << 32)
    prove("arbitrary suffix words round-trip in a stored pair",
          z.And(z.Extract(31, 0, pair) == lo, z.Extract(63, 32, pair) == hi))
    sh, uc, release = z.Bools("sh uc release")
    needed = 8 + z.If(release, 8, 0) + 9 + z.If(sh, 5, 0) + z.If(uc, 5, 0) + 128 * 2
    for capacity in (302, 320):
        prove(f"reopened LOADs and chunk fit {capacity} DW", needed <= capacity)
    report = dict(z3=z.get_version_string(), queries=checked, result="unsat", replay=True,
                  trace_sha256=hashlib.sha256(trace.read_bytes()).hexdigest())
    (out / "result.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"PASS {len(checked)} UNSAT checks including {len(emitted)} Rust ring traces")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    verify(args.trace, args.out)
