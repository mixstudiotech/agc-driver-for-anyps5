import pathlib
import struct
import subprocess
import tempfile

MC = r"D:\projects\apple-llvm-project\.build-amdgpu\bin\llvm-mc.exe"
ROOT = pathlib.Path(__file__).resolve().parent


def words(assembly):
    with tempfile.TemporaryDirectory() as directory:
        obj = pathlib.Path(directory) / "shader.o"
        subprocess.run([MC, "-arch=amdgcn", "-mcpu=gfx1013", "-mattr=+wavefrontsize64", "-filetype=obj", "-o", str(obj)], input=assembly.encode(), check=True)
        data = obj.read_bytes()
    offset = struct.unpack_from("<Q", data, 0x28)[0]
    stride, count, strings = struct.unpack_from("<HHH", data, 0x3a)
    sections = [struct.unpack_from("<IIQQQQ", data, offset + i * stride) for i in range(count)]
    names = sections[strings][4]
    for name, _, _, _, start, size in sections:
        if data[names + name:data.index(b"\0", names + name)] == b".text":
            return struct.unpack_from(f"<{size // 4}I", data, start)
    raise RuntimeError("no text section")


# One wave of 64 threads, v0 the thread. Every lane gives its LDS word (address 4 * thread) and
# the word at offset 8 of its scratch a value of their own, then stores 0x1000 + thread through
# a flat address: lanes 0 to 15 in the PS5's shared aperture (its LDS word), lanes 16 to 31 in
# the private one (its scratch word), the others at their dword of the buffer s[4:5] names. It
# then reads its LDS word and its scratch word back and stores them with the address it used
# into the buffer of s[0:3].
STACK = """
v_lshlrev_b32 v1, 2, v0
v_add_nc_u32 v2, 0x1000, v0
v_or_b32 v10, 0xdead0000, v0
v_or_b32 v11, 0xbeef0000, v0
v_mov_b32 v12, 8
ds_write_b32 v1, v10
scratch_store_dword v12, v11, off
s_mov_b64 s[10:11], exec
v_mov_b32 v5, s5
v_add_nc_u32 v4, s4, v1
s_mov_b32 exec_lo, 0xffff
s_mov_b32 exec_hi, 0
v_mov_b32 v5, 0x80000000
v_mov_b32 v4, v1
s_mov_b32 exec_lo, 0xffff0000
v_mov_b32 v5, 0x70000000
v_mov_b32 v4, 8
s_mov_b64 exec, s[10:11]
flat_store_dword v[4:5], v2
ds_read_b32 v6, v1
scratch_load_dword v7, v12, off
s_waitcnt vmcnt(0) lgkmcnt(0)
v_mov_b32 v8, v4
v_mov_b32 v9, v5
buffer_store_dwordx4 v[6:9], v0, s[0:3], 0 idxen
s_waitcnt_vscnt null, 0
s_endpgm
"""

output = ["// Generated with generate.py using llvm-mc gfx1013."]
for name, assembly in [("STACK", STACK)]:
    binary = words(assembly)
    output.append(f"pub const {name}: &[u32] = &[")
    for i in range(0, len(binary), 6):
        output.append("    " + ", ".join(f"0x{x:08x}" for x in binary[i:i+6]) + ",")
    output.append("];\n")
ROOT.joinpath("kernels.rs").write_text("\n".join(output) + "\n", encoding="utf-8")
