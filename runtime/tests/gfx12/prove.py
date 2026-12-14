"""Offline bit-vector equivalence checks for the gfx12 command encoder.

Run with Python and z3-solver. The input is the --nocapture, --test-threads=1
output of --test cmd_tables --test queue_state --test gfx12 with
APS5_GFX12_PROOF_TRACE=1. The command model
is the fixed-mask bit routing reconstructed from Rust's zero and basis traces.
It is not a proof of arbitrary Rust code, the compiler, a GPU or a KMD.
"""
import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import z3 as z

ROOT = Path(__file__).resolve().parents[3]
parser = argparse.ArgumentParser()
parser.add_argument("trace", type=Path)
parser.add_argument("--pal", type=Path, default=ROOT.parent / "pal")
parser.add_argument("--mesa", type=Path, default=Path("D:/projects/mesa-manet"))
parser.add_argument("--out", type=Path, help="retain SMT2 and input digests for this run")
args = parser.parse_args()
reports = []
if args.out:
    args.out.mkdir(parents=True, exist_ok=True)
checked = 0


def prove(name, same, *assumptions):
    global checked
    solver = z.Solver()
    solver.add(*assumptions)
    if solver.check() != z.sat:
        raise RuntimeError(f"unreachable premise for {name}")
    solver.add(z.Not(same))
    result = solver.check()
    if result != z.unsat:
        raise RuntimeError(f"{name} {result} {solver.model() if result == z.sat else ''}")
    # Replay the serialized query in a fresh solver, independently of AST sharing.
    query = solver.to_smt2()
    replay = z.Solver()
    replay.from_string(query)
    if replay.check() != z.unsat:
        raise RuntimeError(f"failed to replay {name}")
    if args.out:
        file = args.out / f"{checked + 1:02d}.smt2"
        file.write_bytes(query.encode())
        reports.append(dict(name=name, query=file.name, sha256=hashlib.sha256(file.read_bytes()).hexdigest()))
    print(f"UNSAT {name}")
    checked += 1


def require(condition, message):
    if not condition:
        raise ValueError(message)


def constants(kind):
    path = args.pal / f"src/core/hw/gfxip/gfx12/chip/gfx12_merged_{kind}.h"
    return {name: int(value, 16) for name, value in
            re.findall(r"unsigned int (\w+)\s*=\s*(0x\w+)", path.read_text())}


offsets, masks, shifts = map(constants, ["offset", "mask", "shift"])
db = json.loads((ROOT / "pm4-proc/mesa/gfx10.json").read_bytes())
source = {r["name"]: r for r in db["register_mappings"]}
trace = args.trace.read_text(encoding="utf-8-sig")
require("test result: ok." in trace and "FAILED" not in trace, "incomplete Rust test run")
samples = defaultdict(dict)
equations = {}
for tag, a, b, raw in re.findall(r"\b(REG|ADDR) (\d+) (\d+) (\[[^\n]*\])", trace):
    if tag == "REG":
        samples[int(a)][int(b)] = json.loads(raw)
    else:
        equations[int(a), int(b)] = json.loads(raw)


def packets(words):
    out = {}
    while words:
        op = words[0] >> 8 & 255
        n = ((words[0] >> 16) & 0x3fff) + 2
        require((op, n) in {(0x51, 4), (0x69, 3), (0x76, 3)} and n <= len(words), "bad packet")
        reg = (0x2c00 if op == 0x76 else 0xa000) + words[1]
        require(reg not in out, "duplicate destination")
        out[reg] = (words[2] if n == 4 else 0xffffffff, words[n - 1])
        words = words[n:]
    return out


# Guest fields are taken from the guest database. These assignments describe
# PAL's ColorTargetView, DepthStencilView, MsaaState and GraphicsPipeline.
routes = {
    "CB_COLOR0_VIEW": [
        ("CB_COLOR0_VIEW", "SLICE_START SLICE_MAX"), ("CB_COLOR0_VIEW2", "MIP_LEVEL")],
    "CB_COLOR0_ATTRIB2": [
        ("CB_COLOR0_ATTRIB2", "MIP0_HEIGHT MIP0_WIDTH"), ("CB_COLOR0_ATTRIB3", "MAX_MIP")],
    "DB_DEPTH_VIEW": [
        ("DB_DEPTH_VIEW", "SLICE_START SLICE_MAX"),
        ("DB_DEPTH_VIEW1", "Z_READ_ONLY STENCIL_READ_ONLY MIPID")],
    "DB_EQAA": [
        ("DB_EQAA", "MASK_EXPORT_NUM_SAMPLES ALPHA_TO_MASK_NUM_SAMPLES HIGH_QUALITY_INTERSECTIONS "
         "STATIC_ANCHOR_ASSOCIATIONS OVERRASTERIZATION_AMOUNT ENABLE_POSTZ_OVERRASTERIZATION"),
        ("PA_SC_AA_CONFIG", "PS_ITER_SAMPLES")],
    "PA_SC_AA_CONFIG": [
        ("PA_SC_AA_CONFIG", "MSAA_NUM_SAMPLES AA_MASK_CENTROID_DTMN MSAA_EXPOSED_SAMPLES DETAIL_TO_EXPOSED_MODE"),
        ("SPI_PS_INPUT_ENA", "COVERAGE_TO_SHADER_SELECT")],
    "SPI_PS_INPUT_ENA": [("SPI_PS_INPUT_ENA",
        "PERSP_SAMPLE_ENA PERSP_CENTER_ENA PERSP_CENTROID_ENA PERSP_PULL_MODEL_ENA "
        "LINEAR_SAMPLE_ENA LINEAR_CENTER_ENA LINEAR_CENTROID_ENA LINE_STIPPLE_TEX_ENA "
        "POS_X_FLOAT_ENA POS_Y_FLOAT_ENA POS_Z_FLOAT_ENA POS_W_FLOAT_ENA FRONT_FACE_ENA "
        "ANCILLARY_ENA SAMPLE_COVERAGE_ENA POS_FIXED_PT_ENA")],
    "SPI_VS_OUT_CONFIG": [("SPI_SHADER_GS_OUT_CONFIG_PS", "VS_EXPORT_COUNT NO_PC_EXPORT")],
    "SPI_PS_IN_CONTROL": [("SPI_PS_IN_CONTROL", "PARAM_GEN BC_OPTIMIZE_DISABLE PS_W32_EN"),
                          ("SPI_SHADER_GS_OUT_CONFIG_PS", "NUM_INTERP")],
}
for suffix in ("", "_BF"):
    routes["DB_STENCILREFMASK" + suffix] = [
        ("DB_STENCIL_REF", "TESTVAL" + suffix), ("DB_STENCIL_OPVAL", "OPVAL" + suffix),
        ("DB_STENCIL_READ_MASK", "TESTMASK" + suffix), ("DB_STENCIL_WRITE_MASK", "WRITEMASK" + suffix)]


def bv(n):
    return z.BitVecVal(n, 32)


word, old, newer = z.BitVecs("word old newer", 32)
routing = {}
for guest, targets in routes.items():
    mapping = source[guest]
    location = mapping["map"]["at"] // 4 - 0xa000
    fields = {f["name"]: f["bits"] for f in db["register_types"][mapping["type_ref"]]["fields"]}
    rows = {v: packets(w) for v, w in samples[location].items()}
    require(len(rows) == 35 and set(rows[0]) == {offsets["mm" + t] for t, _ in targets}, guest)

    def extract(name):
        lo, hi = fields[name]
        return z.LShR(word, lo) & ((1 << (hi - lo + 1)) - 1)

    for target, names in targets:
        at = offsets["mm" + target]
        mask, zero = rows[0][at]
        require(zero == 0 and all(row[at][0] == mask and set(row) == set(rows[0])
                                  for row in rows.values()), f"not a fixed linear route {guest}")
        columns = [rows[1 << bit][at][1] for bit in range(32)]
        model = bv(0)
        for bit, column in enumerate(columns):
            if column:
                model |= z.If(word & (1 << bit) != 0, bv(column), bv(0))
        for v in (0xffffffff, 0x5a5a5a5a):
            require(z.simplify(z.substitute(model, (word, bv(v)))).as_long() == rows[v][at][1],
                    f"nonlinear sample {guest}")
        spec, field_mask = bv(0), 0
        for field in names.split():
            key = target + "__" + field
            dest_mask, dest_shift = masks[key + "_MASK"], shifts[key + "__SHIFT"]
            src = field
            if guest.startswith("DB_STENCILREFMASK"):
                src = "STENCIL" + field.replace("TESTMASK", "MASK")
            value = extract(src)
            if guest == "DB_DEPTH_VIEW" and src in ("SLICE_START", "SLICE_MAX"):
                value |= extract(src + "_HI") << 11
            spec |= (value << dest_shift) & dest_mask
            field_mask |= dest_mask
        # Whole-register SETs zero reserved bits. An RMW must preserve all
        # unrelated bits for every possible state at the CP, even a prior IB.
        partial = target in {"CB_COLOR0_ATTRIB3", "PA_SC_AA_CONFIG", "SPI_PS_INPUT_ENA"} or guest.startswith("DB_STENCILREFMASK")
        expected_mask = field_mask if partial else 0xffffffff
        require(mask == expected_mask, f"wrong packet ownership {guest} -> {target}")
        prove(f"{guest} -> {target}", z.And(model == spec,
              ((old & ~mask) | (model & mask)) == ((old & ~expected_mask) | spec)))
        routing[guest, target] = mask, model

for a, b, dest in [("DB_STENCILREFMASK", "DB_STENCILREFMASK_BF", n)
                   for n in ("DB_STENCIL_REF", "DB_STENCIL_OPVAL", "DB_STENCIL_READ_MASK", "DB_STENCIL_WRITE_MASK")] + [
                       ("DB_EQAA", "PA_SC_AA_CONFIG", "PA_SC_AA_CONFIG"),
                       ("PA_SC_AA_CONFIG", "SPI_PS_INPUT_ENA", "SPI_PS_INPUT_ENA")]:
    ma, va = routing[a, dest]
    mb, vb = routing[b, dest]
    vb = z.substitute(vb, (word, newer))
    prove(f"{dest} independent appends",
          z.And((((old & ~ma) | va) & ~mb | vb) == (((old & ~mb) | vb) & ~ma | va),
                ((old & ~(ma | mb)) | va | vb) == (((old & ~ma) | va) & ~mb | vb)))

gs = "SPI_SHADER_GS_OUT_CONFIG_PS"
vs, ps = routing["SPI_VS_OUT_CONFIG", gs][1], routing["SPI_PS_IN_CONTROL", gs][1]
ps = z.substitute(ps, (word, newer))
ps_mask = masks[gs + "__NUM_INTERP_MASK"]
prove("independent VS and PS stage merge", z.And((vs & ~ps_mask | ps) == (ps & ps_mask | vs),
                                                (vs | ps) & ps_mask == ps))
# Independent oracle from AMD Addrlib. Compare every address bit, including
# the XOR from PAL's 256-byte base encoding, for all coordinates per block.
pattern = (args.mesa / "src/amd/addrlib/src/gfx12/gfx12SwizzlePattern.h").read_text()


def table(name):
    part = pattern.split(name + "[", 1)[1].split("};", 1)[0]
    return [re.findall(r"[XYZ]\d+|\d+", row) for row in re.findall(r"\{([^{}]+)\}", part)]


nibbles = [table("GFX12_SW_PATTERN_NIBBLE" + str(i)) for i in range(1, 4)]
x, y, xor = z.BitVecs("x y xor", 32)
xy = (x & 0xfff) | ((y & 0xfff) << 12)
for mode, name, bits in [(1, "256B", 8), (2, "4KB", 12), (3, "64KB", 16)]:
    index = table("GFX12_SW_" + name + "_2D_1xAA_PATINFO")
    for log2 in range(5):
        tokens = [v for n, t in enumerate(nibbles) for v in t[int(index[log2][n])]]
        spec, model = bv(0), bv(0)
        for i, token in enumerate(tokens):
            if token != "0":
                coord = {"X": x, "Y": y}[token[0]]
                spec |= (z.LShR(coord, int(token[1:])) & 1) << i
        for bit, column in enumerate(equations[mode, log2]):
            require(column.bit_count() <= 1, "unexpected multi-source Addr3 coordinate")
            model |= z.If(xy & column != 0, bv(1 << bit), bv(0))
        if mode == 3 and log2 == 2:
            rgba8 = model
        delta = xor << 8
        prove(f"Addr3 {name} {1 << log2} BPE",
              z.And(model ^ delta == spec ^ delta, z.ULT(model ^ delta, 1 << bits),
                    (model ^ delta) & ((1 << log2) - 1) == 0), z.ULT(xor, 1 << (bits - 8)))

prove("128x128 driver recovery tile destination", z.ULT(y * 512 + x * 4 + 3, 65536),
      z.ULT(x, 128), z.ULT(y, 128))
va = z.BitVec("va", 64)
prove("guest base and high-byte mirror bit", ((va >> 8 | (1 << 32)) << 8) == va + (1 << 40),
      z.ULT(va, 0xfc00000000), va & 255 == 0)
# Induction step for arbitrarily long groups of SET, RMW and mixed writes.
n, total, width = z.Ints("n total width")
prove("register packet footprint induction", total + width <= 16 * (n + 1),
      n >= 0, total >= 0, total <= 16 * n, z.Or(*[width == k for k in (3, 4, 6, 7, 16)]))

# The real queue preamble must remain correct for *any* legacy shadow contents.
# Decode LOAD_UCONFIG_REG and SET_UCONFIG_REG independently of the Rust code.
ring_trace = re.findall(r"\bRINGS (\[[^\n]*\])", trace)
require(len(ring_trace) == 1, "expected one queue_state RINGS trace")
pre = json.loads(ring_trace[0])
names = ["SPI_ATTRIBUTE_RING_BASE", "SPI_ATTRIBUTE_RING_SIZE", "GE_POS_RING_BASE",
         "GE_POS_RING_SIZE", "GE_PRIM_RING_BASE", "GE_PRIM_RING_SIZE"]
regs = [offsets["mm" + name] - 0xc000 for name in names]
state = {reg: z.BitVec("stale_" + str(reg), 32) for reg in regs}
release = idle = firmware = False
while pre:
    n = ((pre[0] >> 16) & 0x3fff) + 2
    require(pre[0] >> 30 == 3 and n <= len(pre), "bad queue packet")
    op, body, pre = pre[0] >> 8 & 255, pre[1:n], pre[n:]
    if op == 0x49 and body[0] == 0x80000528:
        release = True
    if op == 0x58 and body[0] == 0x22000 and body[5] == 0x80000000:
        idle = release
    if op == 0x28:
        firmware = body == [0x81018002, 0x81018003]
    require(op not in {0x5e, 0x5f, 0x61}, "GFX12 restores an unpopulated external shadow")
    if op == 0x79:
        for reg, value in enumerate(body[1:], body[0]):
            if reg in state:
                require(idle and firmware and len(body) == 5, "partial or early GE update")
                state[reg] = bv(value)

def capacity(index, unit, bias=0):
    return ((state[regs[index]] & masks[names[index] + "__MEM_SIZE_MASK"]) + bias) * unit

# Navi48. PAL's attribute allocation is per SE. GE export rings are per SE pair.
se = 4
require((state[regs[0]].as_long() << 16) == 0x2040000000, "wrong test allocation")
for j, (offset, required) in enumerate([(0, 0x580000), (0x580000, 0x400000), (0x980000, 0xffc00)]):
    size = [capacity(1, 65536, 1) * se, capacity(3, 32) * se**2, capacity(5, 32) * se**2][j]
    prove(names[2*j] + " restored and sized",
          z.And(state[regs[2*j]] == (0x2040000000 + offset) >> 16, size == required))
    region = z.BitVec("region", 64)
    relative = z.BitVec("relative", 64)
    address = region + offset + relative
    prove(names[2*j] + " 48-bit VA in allocation",
          z.And(z.UGE(address, region), z.ULT(address, region + 0xa80000)),
          z.ULE(region, (1 << 48) - 0xa80000), region & 65535 == 0,
          z.ULT(relative, z.ZeroExt(32, size)))

# The 3840x2160 RGBA8 frame has 30x17 64 KiB blocks. Exclude both observed
# fault pages under the recorded allocation and validated block equation.
block = z.LShR(y, 7) * 30 + z.LShR(x, 7)
pixel = (block << 16) + rgba8
color_va = 0x10200020000 + z.ZeroExt(32, pixel)
prove("triangle CB0 bounds and fault-page exclusion",
      z.And(z.ULE(pixel, 0x1fe0000 - 4),
            color_va & ~4095 != 0xa82a3eba4000, color_va & ~4095 != 0xb82a3eb88000),
      z.ULT(x, 3840), z.ULT(y, 2160))

# Full LOAD companions may zero reserved bits. Compare the guest-owned mask
# to the result of all individual writes, with arbitrary incoming state.
for a, b, dest in [("DB_STENCILREFMASK", "DB_STENCILREFMASK_BF", n)
                   for n in ("DB_STENCIL_REF", "DB_STENCIL_OPVAL", "DB_STENCIL_READ_MASK", "DB_STENCIL_WRITE_MASK")] + [
                       ("DB_EQAA", "PA_SC_AA_CONFIG", "PA_SC_AA_CONFIG"),
                       ("PA_SC_AA_CONFIG", "SPI_PS_INPUT_ENA", "SPI_PS_INPUT_ENA")]:
    ma, va_bits = routing[a, dest]
    mb, vb_bits = routing[b, dest]
    vb_bits = z.substitute(vb_bits, (word, newer))
    prove(dest + " SET vs two RMWs on owned bits",
          (((old & ~ma | va_bits) & ~mb | vb_bits) & (ma | mb)) == (va_bits | vb_bits))

attr = "CB_COLOR0_ATTRIB3"
ma, mip = routing["CB_COLOR0_ATTRIB2", attr]
mb = sum(masks[attr + "__" + field + "_MASK"] for field in ["MIP0_DEPTH", "COLOR_SW_MODE", "RESOURCE_TYPE"])
prove("ATTRIB3 complete SET vs append and replace", z.And(
      ((old & ~ma | mip) & ~mb | newer & mb) & (ma | mb) == (mip | newer & mb),
      ((old & ~mb | newer & mb) & ~ma | mip) & (ma | mb) == (mip | newer & mb)))

# Firmware-managed banks must not be initialized from an unpopulated external
# image. Reconstruct default writes and explicit saves from actual queue packets.
def queue_packets(label):
    rows = re.findall(r"\b" + label + r" (\[[^\n]*\])", trace)
    require(len(rows) == 1, f"need exactly one {label} record")
    stream = json.loads(rows[0])
    pos = 0
    while pos < len(stream):
        n = ((stream[pos] >> 16) & 0x3fff) + 2
        require(stream[pos] >> 30 == 3 and pos + n <= len(stream), f"malformed {label}")
        yield stream[pos] >> 8 & 255, stream[pos+1:pos+n]
        pos += n


shadow_base = 0x2010000000
default_base = shadow_base + 0x19000
saved_base = default_base + 0x19000
set_offsets = {0x76: 0, 0x69: 0x1000, 0x79: 0x9000}
expected, image = {}, {}
for op, body in queue_packets("DEFAULTS"):
    if op in set_offsets:
        start = set_offsets[op] + 4 * body[0]
        for i, w in enumerate(body[1:]):
            expected[start + 4*i] = w
    if op == 0x37:
        require(body[0] == 0x100500, "unconfirmed default image")
        start = body[1] + (body[2] << 32) - default_base
        for i, w in enumerate(body[3:]):
            image[start + 4*i] = w
require(expected and image.keys() == expected.keys(), "incomplete reset image")
# Offline launch policy. RADV SPI_SHADER_PGM_RSRC4 fields with disabled
# instruction prefetch for a shared queue default of unknown code length.
launch = {
    "PS": {"WAVE_LIMIT": 1023, "LDS_GROUP_SIZE": 1},
    "GS": {"WAVE_LIMIT": 1023, "GLG_FORCE_DISABLE": 1, "SPI_SHADER_LATE_ALLOC_GS": 127},
    "HS": {"WAVE_LIMIT": 1023, "GLG_FORCE_DISABLE": 1},
}
for stage, fields in launch.items():
    name = "SPI_SHADER_PGM_RSRC4_" + stage
    key = 4 * (offsets["mm" + name] - 0x2c00)
    require(key in expected, f"missing {name} in startup")
    reference = 0
    for field, value in fields.items():
        name_field = name + "__" + field
        bits = value << shifts[name_field + "__SHIFT"]
        require(bits & ~masks[name_field + "_MASK"] == 0, "launch field overflow")
        reference |= bits
    prove(name + " startup and reset match launch policy",
          z.And(bv(expected[key]) == reference, bv(image[key]) == reference))

# Fixed-function state that causes uninitialized-register faults or misrendering on GFX12.
for name, reference in [
    ("PA_SC_EDGERULE", 0xaa99_aaaa),
    ("PA_SC_VRS_OVERRIDE_CNTL", 0),
    ("PA_SC_VRS_RATE_BASE", 0),
    ("PA_CL_NGG_CNTL", 0x78),
    ("PA_CL_VRS_CNTL", 0),
    ("PA_SC_HIZ_INFO", 0),
    ("PA_SC_BINNER_CNTL_0", 0x19fc_0123),
    ("CB_COLOR0_FDCC_CONTROL", 0x0900_0004),
]:
    key = 0x1000 + 4 * (offsets["mm" + name] - 0xa000)
    require(key in expected, f"missing {name} in startup")
    prove(name + " startup and reset match GFX12 policy",
          z.And(bv(expected[key]) == reference, bv(image[key]) == reference))

index = z.BitVec("register_byte", 32)
for bank, low, high in [("SH", 0, 0x1000), ("CX", 0x1000, 0x9000), ("UC", 0x9000, 0x19000)]:
    selected = [key for key in expected if low <= key < high]
    require(selected, "empty bank")
    prove(bank + " reset image agrees with startup SETs",
          z.And(*[z.Implies(index == key, bv(expected[key]) == bv(image[key])) for key in selected]),
          z.UGE(index, low), z.ULT(index, high))

copies = [(p[1], p[3] + (p[4] << 32)) for op, p in queue_packets("PUSH") if op == 0x40]
require(len(copies) > 100 and len(dict(copies)) == len(copies), "push range")
for reg, dst in copies:
    require(0xa000 <= reg < 0xa400 and dst == saved_base + 4 * (reg - 0xa000), "bad push slot")
other = z.BitVec("other_byte", 32)
prove("GFX12 push slots disjoint and in save image",
      z.And(index - 0x28000 != other - 0x28000, z.ULT(index - 0x28000, 0x1000)),
      z.UGE(index, 0x28000), z.ULT(index, 0x29000), index != other)

# Decode PAL's direct-address + offset-and-size LOAD_*_REG_INDEX.
# Check memory sources, coverage and aliasing for actual reset, pop and CS packets.
def indexed(label):
    slots = {}
    synced = False
    for op, p in queue_packets(label):
        if op == 0x42:
            synced = True
            continue
        if op in (0x37, 0x46, 0x58):
            continue
        require(synced and op in (0x63, 0x64, 0x9f) and len(p) == 4, label + " load mode")
        addr = p[0] + (p[1] << 32)
        off, count = p[2:]
        require(op != 0x9f or count <= 8, label + " PAL context fetch limit")
        start, limit = {0x63: (0, 0x1000), 0x64: (0x9000, 0x19000), 0x9f: (0x1000, 0x2000)}[op]
        require(not addr % 4 and 0 < count <= 0x3fff and start + 4*(off+count) <= limit, label + " direct range")
        for i in range(count):
            key = start + 4 * (off + i)
            require(key not in slots, label + " duplicate register")
            slots[key] = addr + i*4
    require(slots, label + " empty")
    return slots


reset = indexed("RESET")
require(expected.keys() <= reset.keys(), "reset does not cover every startup SET")
require(all(0x9000 + 4*i not in reset for i in (*range(0x268, 0x26c), *range(0x444, 0x448))), "reset touches queue rings")
cx = {0x1000 + 4*(r - 0xa000): a for r, a in copies}
cs = {4*(p[1] - 0x2c00): p[3] + (p[4] << 32) for op, p in queue_packets("CS_SAVE") if op == 0x40}
require(cs and all(0x800 <= key < 0x1000 and a == saved_base + 0x1000 + key for key, a in cs.items()), "CS save range")
require(cx.keys() == {k for k in reset if 0x1000 <= k < 0x2000}, "context save coverage")
require(cs.keys() == {k for k in reset if 0x800 <= k < 0x1000}, "CS save coverage")
for label, model in (("RESET", {k: default_base+k for k in reset}),
                     ("CLEAR", {k: default_base+k for k in cx}), ("POP", cx), ("CS_RESTORE", cs)):
    actual = indexed(label)
    require(actual.keys() == model.keys(), label + " coverage")
    # Group runs of slots with the same displacement. A single mismatch
    # leaves a reachable index even if all other runs agree.
    displacements = defaultdict(list)
    for key in model:
        displacements[actual[key] - key, model[key] - key].append(key)
    i64 = z.ZeroExt(32, index)
    prove(label + " indexed source agrees for arbitrary register image",
          z.And(*[z.Implies(z.Or(*[index == key for key in keys]), i64 + got == i64 + want)
                  for (got, want), keys in displacements.items()]),
          z.ULT(index, 0x19000))

if args.out:
    inputs = [Path(__file__), args.trace, ROOT / "pm4-proc/mesa/gfx10.json",
              args.mesa / "src/amd/addrlib/src/gfx12/gfx12SwizzlePattern.h"]
    inputs.extend(args.pal / f"src/core/hw/gfxip/gfx12/chip/gfx12_merged_{kind}.h"
                  for kind in ("offset", "mask", "shift"))
    manifest = dict(z3=z.get_version_string(), result="unsat", replay=True, queries=reports,
                    inputs={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs})
    (args.out / "result.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print(f"PASS {checked} unsat obligations with Z3 {z.get_version_string()} and {sum(map(len, samples.values()))} register traces")
