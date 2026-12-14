"""Check the VRS register model against Rust SET/LOAD traces and PAL.

Set APS5_GFX12_PROOF_TRACE=1 and run cargo test -p runtime --lib trinity_tests
--features wddm -- --nocapture. Supply that log and an --out directory.
Only the affine bit routing inferred from basis traces and the finite rate
tables are modeled. No claim about shaders, surfaces, scheduling or firmware.
"""
import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import z3 as z

ROOT = Path(__file__).resolve().parents[5]
REGS = {
    0x18: "DB_SPI_VRS_CENTER_LOCATION", 0x1b7: "SPI_BARYC_SSAA_CNTL",
    0x212: "PA_CL_VRS_CNTL", 0x263: "GE_VRS_RATE", 0x2a6: "VGT_DRAW_PAYLOAD_CNTL",
}
RATES = {0: "1x1", 1: "2x1", 16: "1x2", 17: "2x2", 3: "2xSsaa", 51: "4xSsaa"}


def bv(x):
    return z.BitVecVal(x, 32)


def select(values, key):
    result = bv(0xffffffff)
    for k, v in values.items():
        result = z.If(key == k, bv(v), result)
    return result


def routing(row, key, mask):
    result = bv(row[0])
    for bit in range(32):
        m = 1 << bit
        if mask & m:
            result ^= z.If(key & m != 0, bv(row[m] ^ row[0]), bv(0))
    return result


def verify(trace, out, pal):
    out.mkdir(parents=True, exist_ok=True)
    checks, inputs = [], {}

    def load(path):
        data = path.read_bytes()
        inputs[path.name] = hashlib.sha256(data).hexdigest()
        return data.decode("utf-8-sig")

    def prove(name, premise, actual, expected):
        solver = z.Solver()
        solver.add(premise)
        if solver.check() != z.sat:
            raise ValueError(f"unreachable {name}")
        solver.add(actual != expected)
        if solver.check() != z.unsat:
            raise ValueError(f"{name} mismatch {solver.model()}")
        file = out / f"{len(checks) + 1:02}.smt2"
        file.write_bytes(solver.to_smt2().encode())
        replay = z.Solver()
        replay.from_file(str(file))
        if replay.check() != z.unsat:
            raise ValueError(f"replay failed {name}")
        checks.append(dict(name=name, query=file.name, sha256=hashlib.sha256(file.read_bytes()).hexdigest()))

    rows = defaultdict(dict)
    pattern = r"VRS (Gfx115|Gfx12) (Context|UserConfig)((?: \d+){6})"
    for host, bank, words in re.findall(pattern, load(trace)):
        src, value, set_reg, direct, load_reg, indirect = map(int, words.split())
        if (set_reg, direct) != (load_reg, indirect) or (bank == "UserConfig") != (src == 0x263):
            raise ValueError("SET and LOAD differ or wrong bank")
        group = rows[host.lower(), src]
        if value in group:
            raise ValueError("duplicate trace")
        group[value] = (set_reg, direct)
    key = z.BitVec("guest", 32)
    for host, family in (("gfx115", "gfx9"), ("gfx12", "gfx12")):
        db = json.loads(load(ROOT / "pm4-proc/mesa" / f"{host}.json"))
        regs = {r["name"]: r for r in db["register_mappings"]}
        command = load(pal / "src/core/hw/gfxip" / family / f"{family}UniversalCmdBuffer.cpp")
        rates = {name: (int(x) & 3) | ((int(y) & 3) << 4) for x, y, name in re.findall(
            r"\{\s*(-?\d+),\s*(-?\d+)\s*\},\s*// VrsShadingRate::_(\w+)", command)}
        for source, reg in REGS.items():
            mapping = regs[reg]
            target = mapping["map"]["at"] // 4 - (0xc000 if source == 0x263 else 0xa000)
            pairs = rows[host, source]
            if {at for at, _ in pairs.values()} != {target}:
                raise ValueError(f"wrong target for {host} {reg}")
            fields = db["register_types"][mapping["type_ref"]]["fields"]
            shift = {f["name"]: f["bits"][0] for f in fields}
            data = {k: v for k, (_, v) in pairs.items()}
            if source == 0x263:
                if set(data) != set(RATES):
                    raise ValueError("missing a guest shading rate")
                expect = {k: rates[v] for k, v in RATES.items()}
                prove(f"{host} {reg}", z.Or(*[key == k for k in RATES]), select(data, key), select(expect, key))
                continue
            mask = {0x18: 0xffffffff, 0x1b7: 3, 0x212: 0x6fff, 0x2a6: 31}[source]
            valid = (key & ~mask) == 0
            spec = key
            if source == 0x212:
                valid = z.And(valid, *[z.ULE(z.Extract(i+2, i, key), 4) for i in (0, 3, 6, 9)])
                if host == "gfx12":
                    expose = z.LShR(key, shift["EXPOSE_VRS_PIXELS_MASK"]) & 1
                    spec |= expose << shift["SAMPLE_COVERAGE_ENCODING"]
            if source == 0x1b7 and host == "gfx12":
                spec |= bv(1 << shift["COVERED_CENTROID_IS_CENTER"])
            if source == 0x2a6:
                spec = (key & ~5) | (1 << shift["EN_VRS_RATE"])
            actual = routing(data, key, mask)
            for k, v in data.items():
                if z.simplify(z.substitute(actual, (key, bv(k)))).as_long() != v:
                    raise ValueError(f"non-affine trace {host} {reg} {k}")
            prove(f"{host} {reg}", valid, actual, spec)
    count = sum(map(len, rows.values()))
    report = dict(result="unsat", replay=True, z3=z.get_version_string(), inputs=inputs, queries=checks, traces=count)
    (out / "result.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(f"PASS {len(checks)} UNSAT checks and {count} matched SET/LOAD traces")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pal", type=Path, default=ROOT.parent / "pal")
    args = parser.parse_args()
    verify(args.trace, args.out, args.pal)
