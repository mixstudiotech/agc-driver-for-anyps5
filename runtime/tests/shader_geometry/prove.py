"""Prove the gfx12 GS lowering trace, using Z3 and a one-lane instruction model.

Run shader's gfx12_geometry_primitive_fields_are_not_passthrough test with
APS5_GFX12_PROOF_TRACE=1 and --nocapture. This covers the emitted IR, before
encoding, for 4-DWORD inputs, at most 3 vertices and 8-bit output indices.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

import z3 as z


def prove(trace, out):
    source = trace.read_bytes()
    if (b"gfx12_geometry_primitive_fields_are_not_passthrough ..." not in source
            or b"test result: ok." not in source or b"test result: FAILED" in source):
        raise ValueError("missing successful lowering test")
    out.mkdir(exist_ok=True, parents=True)
    lines = re.findall(r"GS_PRIM (\d+) (.+)", source.decode("utf-8-sig"))
    opcodes = list(map(lambda pair: int(pair[0]), lines))
    if opcodes != [0, 1, 528, 598, 528, 528, 598, 598, 37, 37, 27, 528, 598, 528, 598, 528, 598, 0, 48]:
        raise ValueError("unexpected lowering trace")

    packed, prim_id, export = z.BitVecs("host_packed prim_id guest_export", 32)
    registers = {0: packed, 1: prim_id}
    results = []

    def check(label, actual, expected):
        solver = z.Solver()
        solver.add(actual != expected)
        if solver.check() != z.unsat:
            raise ValueError(f"{label}: {solver.model()}")
        path = out / f"{len(results):02d}.smt2"
        path.write_bytes(solver.to_smt2().encode())
        restored = z.Solver()
        restored.from_file(str(path))
        if restored.check() != z.unsat:
            raise ValueError(f"{label}: cannot replay")
        results.append(dict(name=label, query=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest()))

    for n, (opcode, fields) in enumerate(lines):
        if n == 8:
            for index, value in enumerate([registers[0] & 65535, z.LShR(registers[0], 16), registers[1]]):
                expected = (z.LShR(packed, 9 * index) & 255) * 4
                check(f"vertex {index} DWORD offset", value, expected)
            check("preserve primitive ID", registers[2], prim_id)
            # Treat the guest body as producing any packed primitive, independent of inputs.
            registers = {10: export}
        if n in (0, 8, 9, 18):
            continue
        if n == 17:
            index = int(re.search(r"target: 20, en: 1, .*vsrc: \[(\d+),", fields)[1])
            result = registers[index]
            # Independent specification, including zero reserved bits and the NULL flag.
            expected = export & (1 << 31)
            for j in range(3):
                vertex = z.LShR(export, 10 * j) & 255
                edge = z.LShR(export, 10 * j + 9) & 1
                expected |= vertex << (9 * j)
                expected |= edge << (9 * j + 8)
            check("EXP_PRIM indices edge flags reserved and null", result, expected)
            check("keep guest export source", registers[10], export)
            continue
        operands = re.findall(r"(Vgpr|InlineInt|Literal)\((\d+)\)", fields)
        (kind, dst), *src = operands
        if kind != "Vgpr" or (int(opcode) in (528, 598) and not fields.rstrip().endswith(
                "abs: 0, neg: 0, opsel: 0, clamp: false, omod: 0 })")):
            raise ValueError(f"unrecognized modifiers: {fields}")
        args = [registers[int(k)] if t == "Vgpr" else int(k) for t, k in src]
        match int(opcode):
            case 1:
                value, = args
            case 27:
                mask, x = args
                value = x & mask
            case 528:
                x, shift, width = args
                value = z.LShR(x, shift) & ((1 << width) - 1)
            case 598:
                x, shift, y = args
                value = (x << shift) | y
            case _:
                raise ValueError(opcode)
        registers[int(dst)] = value

    # Mesh uses the same EXP_PRIM lowering with different VGPR allocation.
    # Compare every generated export operation after renaming the three VGPRs.
    mesh = re.findall(r"MESH_IR (\d+) (.+)", source.decode("utf-8-sig"))
    if [int(op) for op, _ in mesh] != [1, 528, 528, 2, 2, 27, 528, 598, 528, 598, 528, 598, 0, 48]:
        raise ValueError("unexpected mesh trace")
    for (_, geom), (_, inst) in zip(lines[10:18], mesh[5:13], strict=True):
        mapped = re.sub(r"Vgpr\((18|19|20)\)", lambda m: f"Vgpr({int(m[1])-8})", inst)
        if mapped.replace("vsrc: [19,", "vsrc: [11,") != geom:
            raise ValueError("mesh and geometry primitive encodings diverged")
    x, y = z.BitVecs("group_x instance_y", 16)
    xy = z.Concat(y, x)
    for slot, value in enumerate((x, y)):
        pattern = (r"Vop3\(Vop3 { vdst: Vgpr\((\d+)\), sdst: None, src: \[Sgpr\(4\), "
                   r"InlineInt\((\d+)\), InlineInt\((\d+)\)\], abs: 0, neg: 0, opsel: 0, clamp: false, omod: 0 }\)")
        extract = re.fullmatch(pattern, mesh[1 + slot][1].rstrip())
        if not extract or int(extract[1]) != 5 + slot:
            raise ValueError("packed mesh inputs missing")
        shift, width = map(int, extract.groups()[1:])
        if not (0 <= shift < 32 and 1 <= width < 32):
            raise ValueError("unsupported BFE range")
        check(f"mesh input v{5+slot}", z.LShR(xy, shift) & ((1 << width) - 1), z.ZeroExt(16, value))

    launches = re.findall(r"MESH_STATE (\d+) (\d+) (\d+) (\d+) (\d+) \[([0-9, ]+)\]", source.decode("utf-8-sig"))
    if len(launches) != 5:
        raise ValueError("missing mesh launch traces")
    for index, row in enumerate(launches):
        local, verts, prims, groups, instances = map(int, row[:5])
        packet = list(map(int, row[-1].split(", ")))
        if len(packet) != 13 or any(n < 0 or n >= 1 << 32 for n in packet):
            raise ValueError("invalid mesh packet length or word")
        # Decode each Rust trace in field order, including all unused bits.
        expected = [0xc0016900, 0x2a6, 0x80000, 0xc0037600, 0xac,
                    (local - 1) * 0x01000001, verts + 512 * prims, 0,
                    0xc0034e00, groups, instances, 1, 2]
        def packed_words(dw):
            return z.Concat(*(z.BitVecVal(n, 32) for n in dw))
        check(f"direct mesh launch trace {index}", packed_words(packet), packed_words(expected))

    report = dict(result="unsat", replay=True, trace_sha256=hashlib.sha256(source).hexdigest(), queries=results)
    (out / "result.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"gfx12 primitive IR: {len(results)} queries UNSAT, replay verified")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("trace", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    prove(args.trace, args.out)
