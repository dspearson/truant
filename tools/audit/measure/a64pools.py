#!/usr/bin/env python3
"""Which patched words of a rewritten AArch64 ELF are the target of a literal load?
usage: a64pools.py ORIGINAL REWRITTEN"""
import struct, sys

def text_of(data):
    shoff, = struct.unpack_from('<Q', data, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from('<HHH', data, 0x3A)
    def sh(i):
        return struct.unpack_from('<IIQQQQIIQQ', data, shoff + i * shentsize)
    stroff = sh(shstrndx)[4]
    for i in range(shnum):
        name, typ, flags, addr, off, size = sh(i)[:6]
        end = data.index(b'\0', stroff + name)
        if data[stroff + name:end] == b'.text':
            return addr, off, size
    raise SystemExit('no .text')

orig = open(sys.argv[1], 'rb').read()
new = open(sys.argv[2], 'rb').read()
va, off, size = text_of(orig)
targets = {}
for i in range(0, size - 3, 4):
    w, = struct.unpack_from('<I', orig, off + i)
    top = w & 0xFF000000
    n = {0x18000000: 4, 0x58000000: 8, 0x98000000: 4, 0x1C000000: 4, 0x5C000000: 8, 0x9C000000: 16}.get(top)
    if n is None:
        continue
    imm19 = (w >> 5) & 0x7FFFF
    if imm19 & 0x40000:
        imm19 -= 0x80000
    t = va + i + imm19 * 4
    if va <= t < va + size:
        for k in range(0, n, 4):
            targets.setdefault(t + k, va + i)
patched = [va + i for i in range(0, size - 3, 4) if orig[off + i:off + i + 4] != new[off + i:off + i + 4]]
hit = [p for p in patched if p in targets]
print(f'{sys.argv[2]}: text 0x{va:x}+0x{size:x}, literal-load target words {len(targets)}, patched words {len(patched)}, patched literal words {len(hit)}')
for p in hit[:12]:
    w, = struct.unpack_from('<I', orig, off + (p - va))
    print(f'  0x{p:x}: word 0x{w:08x} loaded by 0x{targets[p]:x}')
