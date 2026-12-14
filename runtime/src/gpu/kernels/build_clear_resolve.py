"""Compiles clear_resolve.cl for the hosts with LLVM's AMDGPU backend and writes
clear_resolve_words.rs: the machine words, the program registers of the kernel descriptor, the
user data register that holds the address of the arguments' address, and the wave size.

  python driver/runtime/src/gpu/kernels/build_clear_resolve.py [--clang clang] [--llc llc]

clang only makes LLVM IR (any clang knows the amdgcn triple); llc needs the AMDGPU backend.
The wave size is the one clang picks for the host; the dispatch sets CS_W32_EN to match.
"""
import argparse
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

NAME = 'agc_clear_resolve'
# The kernel descriptor's enable bits in the order the SGPRs are handed out, with their widths.
SGPR_INPUTS = [('private segment buffer', 0, 4), ('dispatch pointer', 1, 2), ('queue pointer', 2, 2),
               ('kernarg segment pointer', 3, 2), ('dispatch id', 4, 2), ('flat scratch init', 5, 2),
               ('private segment size', 6, 1)]


def kernel(path):
    data = path.read_bytes()
    header = struct.unpack_from('<16sHHIQQQIHHHHHH', data)
    assert header[0][:6] == b'\x7fELF\x02\x01'
    sections = [struct.unpack_from('<IIQQQQIIQQ', data, header[6] + i * header[11]) for i in range(header[12])]

    def section(index):
        h = sections[index]
        return data[h[4]:h[4] + h[5]]

    symbols = {}
    for h in sections:
        if h[1] != 2:
            continue
        names = section(h[6])
        for at in range(h[4], h[4] + h[5], h[9]):
            n, info, other, index, value, size = struct.unpack_from('<IBBHQQ', data, at)
            symbols[names[n:names.index(b'\0', n)].decode()] = (index, value, size)
    index, value, size = symbols[NAME]
    for h in sections:
        assert not (h[1] in (4, 9) and h[7] == index and h[5]), 'the kernel has unresolved text relocations'
    code = section(index)[value:value + size]
    kd_index, kd_value, _ = symbols[NAME + '.kd']
    descriptor = section(kd_index)[kd_value:kd_value + 64]
    lds, scratch, kernarg = struct.unpack_from('<III', descriptor, 0)
    assert lds == 0, 'the kernel uses LDS'
    assert scratch == 0, 'the kernel spills to scratch'
    # One pointer to the arguments; LLVM adds 256 bytes of its own that the kernel does not read.
    assert kernarg in (8, 264), f'the kernel takes {kernarg} bytes of arguments, not one pointer'
    rsrc3, rsrc1, rsrc2 = struct.unpack_from('<III', descriptor, 44)
    properties, preload = struct.unpack_from('<HH', descriptor, 56)
    assert preload == 0, 'the kernel preloads arguments'
    sgpr, argument = 0, None
    for label, bit, width in SGPR_INPUTS:
        if properties >> bit & 1:
            if label == 'kernarg segment pointer':
                argument = sgpr
            sgpr += width
    assert argument is not None, 'the kernel takes no argument pointer'
    assert sgpr == (rsrc2 >> 1) & 0x1f, 'the user SGPRs of RSRC2 are not the descriptor inputs'
    assert rsrc2 & 1 == 0, 'the kernel wants scratch'
    assert rsrc2 >> 7 & 1 == 1, 'the kernel does not take the group id'
    assert rsrc2 >> 11 & 3 == 0, 'the kernel takes more than the x thread id'
    return code, (rsrc1, rsrc2, rsrc3), argument


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--clang', default=shutil.which('clang'))
    parser.add_argument('--llc', default='D:/projects/apple-llvm-project/.build-amdgpu/bin/llc.exe')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    output = args.output or here / 'clear_resolve_words.rs'
    lines = ['//! Machine words of `clear_resolve.cl` for each host, built by `build_clear_resolve.py`',
             '//! (LLVM 21.1.6). Do not edit by hand.']
    with tempfile.TemporaryDirectory(prefix='agc-clear-resolve-') as directory:
        work = Path(directory)
        for target, label in [('gfx1151', 'GFX115'), ('gfx1200', 'GFX12')]:
            ir, obj = work / (target + '.ll'), work / (target + '.o')
            subprocess.run([args.clang, '-target', 'amdgcn-amd-amdhsa', '-mcpu=' + target,
                            '-x', 'cl', '-cl-std=CL2.0', '-nogpulib', '-nogpuinc', '-fno-jump-tables',
                            '-Xclang', '-finclude-default-header', '-S', '-emit-llvm', '-O2',
                            str(here / 'clear_resolve.cl'), '-o', str(ir)], check=True)
            subprocess.run([args.llc, '-march=amdgcn', '-mcpu=' + target, '-filetype=obj', str(ir), '-o', str(obj)], check=True)
            features = ir.read_text(encoding='utf-8')
            wave32 = '+wavefrontsize32' in features
            assert wave32 != ('+wavefrontsize64' in features), 'the wave size of the build is not clear'
            code, rsrc, argument = kernel(obj)
            assert len(code) % 4 == 0
            words = struct.unpack('<' + 'I' * (len(code) // 4), code)
            lines += ['',
                      f'/// COMPUTE_PGM_RSRC1, RSRC2 and RSRC3 of the {target} build.',
                      f'pub const {label}_RSRC: [u32; 3] = [0x{rsrc[0]:08x}, 0x{rsrc[1]:08x}, 0x{rsrc[2]:08x}];',
                      "/// The first of the two user data registers that hold the address of the arguments' address.",
                      f'pub const {label}_ARGUMENT: u32 = {argument};',
                      '/// Whether the build is for waves of 32 lanes (CS_W32_EN of the dispatch).',
                      f'pub const {label}_WAVE32: bool = {str(wave32).lower()};',
                      f'pub const {label}: &[u32] = &[']
            lines += ['    ' + ', '.join(f'0x{x:08x}' for x in words[first:first + 8]) + ',' for first in range(0, len(words), 8)]
            lines.append('];')
            print(f'{target} {NAME}: {len(code)} code bytes, RSRC {rsrc[0]:08x} {rsrc[1]:08x} {rsrc[2]:08x}, '
                  f'arguments in user data {argument}, wave{32 if wave32 else 64}')
    output.write_text('\n'.join(lines) + '\n', encoding='utf-8', newline='\n')


if __name__ == '__main__':
    main()
