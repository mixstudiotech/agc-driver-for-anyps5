"""Compare AGC clamp-before-truncate and the Rust saturating 14-bit bin.

Model IEEE binary32 on the finite [0, 1] domain accepted by classify_htile.
The Rust integration tests exercise both ends of every bin and invalid inputs.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

import z3 as z


def verify(out, trace=None):
    out.mkdir(parents=True, exist_ok=True)
    checked = []

    def prove(name, claim, *assumptions):
        s = z.Solver()
        s.set(timeout=30000)
        s.add(*assumptions)
        if s.check() != z.sat:
            raise ValueError("Unreachable premises")
        s.add(z.Not(claim))
        if s.check() != z.unsat:
            raise ValueError(f"Failed proof: {name}")
        path = out / f"{len(checked) + 1:02}.smt2"
        path.write_text(s.to_smt2(), encoding="ascii")
        replay = z.Solver()
        replay.set(timeout=30000)
        replay.from_file(str(path))
        if replay.check() != z.unsat:
            raise ValueError(f"Failed replay: {name}")
        checked.append(dict(name=name, query=path.name,
                            sha256=hashlib.sha256(path.read_bytes()).hexdigest()))

    f32 = z.Float32()
    x = z.FP("depth", f32)
    valid = z.And(z.fpGEQ(x, z.FPVal(0, f32)), z.fpLEQ(x, z.FPVal(1, f32)))
    saturation = z.FPVal(16383 / 16384, f32)

    def truncate(value):
        scaled = z.fpMul(z.RNE(), value, z.FPVal(16384, f32))
        return z.fpToUBV(z.RTZ(), scaled, z.BitVecSort(32))

    raw = truncate(x)
    guest = truncate(z.If(z.fpGT(x, saturation), saturation, x))
    driver = z.If(z.UGT(raw, 0x3fff), z.BitVecVal(0x3fff, 32), raw)
    prove("clamp then truncate equals saturating the truncated integer", driver == guest, valid)
    zbin = z.BitVec("bin", 32)
    word = (zbin << 18) | (zbin << 4)
    prove("depth-only min and max both select the same 14-bit bin",
          z.And(z.LShR(word, 18) == zbin, z.LShR(word, 4) & 0x3fff == zbin, word & 15 == 0),
          z.ULE(zbin, 0x3fff))
    prove("the last bin includes all depths from 16383/16384 to one",
          driver == 0x3fff, valid, z.fpGEQ(x, saturation))
    report = dict(z3=z.get_version_string(), queries=checked, result="unsat", replay=True)
    if trace is not None:
        source = trace.read_bytes()
        rows = re.findall(rb"D32_CLEAR (\d+) (\d+) (\d+) (\d+) (\d+) (\d+) (\d+)", source)
        if len(rows) != 2 or {int(row[0]) for row in rows} != {0x3f800000, 0x3f7fff58}:
            raise ValueError("Missing distinct Z32 clear traces")
        report["trace_sha256"] = hashlib.sha256(source).hexdigest()
        for index, row in enumerate(rows):
            bits, base, size, count, step, tail, end = map(int, row)
            if (base, size) != (0x203fc0000, 33423360) or count < 2 or not 0 < tail <= step:
                raise ValueError("Unexpected Z32 allocation or empty DMA segment")
            start = base + (1 << 40)
            i, j, byte = z.Ints("i j byte")
            def address(n):
                return start + n * step
            def length(n):
                return z.If(n == count - 1, tail, step)
            # For every emitted interval and every byte of the allocation.
            valid_i = z.And(i >= 0, i < count)
            prove(f"DMA bounds {index}", z.And(address(i) >= start, address(i) % 4 == 0,
                  length(i) % 4 == 0, length(i) <= 32764,
                  address(i) + length(i) <= start + size, start + size == end), valid_i)
            prove(f"DMA disjoint {index}", address(i) + length(i) <= address(j),
                  valid_i, i < j, j < count)
            k = byte / step
            prove(f"DMA coverage {index}", z.And(k < count, address(k) <= start + byte,
                  start + byte < address(k) + length(k)), byte >= 0, byte < size)
    (out / "result.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"PASS {len(checked)} HTILE UNSAT checks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--trace", type=Path)
    args = parser.parse_args()
    verify(args.out, args.trace)
