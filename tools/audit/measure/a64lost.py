#!/usr/bin/env python3
"""Which patch sites of REWRITTEN_A are not patched in REWRITTEN_B? Classified by the original word.
usage: a64lost.py ORIGINAL REWRITTEN_A REWRITTEN_B"""
import struct, sys, collections
def text_of(data):
    shoff, = struct.unpack_from('<Q', data, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from('<HHH', data, 0x3A)
    sh = lambda i: struct.unpack_from('<IIQQQQIIQQ', data, shoff + i * shentsize)
    stroff = sh(shstrndx)[4]
    for i in range(shnum):
        name, typ, flags, addr, off, size = sh(i)[:6]
        end = data.index(b'\0', stroff + name)
        if data[stroff + name:end] == b'.text':
            return addr, off, size
    raise SystemExit('no .text')
o = open(sys.argv[1], 'rb').read(); a = open(sys.argv[2], 'rb').read(); b = open(sys.argv[3], 'rb').read()
va, off, size = text_of(o)
kinds = collections.Counter(); ex = []
runs = []
for i in range(0, size - 3, 4):
    w = o[off + i:off + i + 4]
    if a[off + i:off + i + 4] != w and b[off + i:off + i + 4] == w:
        x, = struct.unpack('<I', w)
        k = 'nop' if x == 0xD503201F else 'bti/pac hint' if (x & 0xFFFFF01F) == 0xD503201F else 'other'
        kinds[k] += 1
        if k != 'nop':
            if runs and va + i - runs[-1][1] <= 0x40: runs[-1][1] = va + i; runs[-1][2] += 1
            else: runs.append([va + i, va + i, 1])
print(sys.argv[1], dict(kinds), 'stretches of lost code:', len(runs))
for r in sorted(runs, key=lambda r: -r[2])[:6]:
    print(f'  0x{r[0]:x}..0x{r[1]:x}: {r[2]} patch sites')
