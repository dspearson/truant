#!/usr/bin/env python3
"""How much of .text do the FDEs of .eh_frame cover? Reads `llvm-dwarfdump --eh-frame FILE` on stdin.
usage: fdecov.py FILE [REWRITTEN]   (with REWRITTEN: how many patched words lie outside every FDE)"""
import re, struct, sys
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
orig = open(sys.argv[1], 'rb').read()
va, off, size = text_of(orig)
covered = bytearray(size)
n = 0
for l in sys.stdin:
    m = re.search(r'FDE .*pc=([0-9a-f]+)\.\.\.([0-9a-f]+)', l)
    if not m: continue
    a, b = int(m.group(1), 16), int(m.group(2), 16)
    n += 1
    for x in range(max(a, va), min(b, va + size)):
        covered[x - va] = 1
c = sum(covered)
msg = f'{sys.argv[1]}: {n} FDEs cover {c} of {size} text bytes ({100.0 * c / size:.1f}%)'
if len(sys.argv) > 2:
    new = open(sys.argv[2], 'rb').read()
    out = [va + i for i in range(0, size - 3, 4) if orig[off + i:off + i + 4] != new[off + i:off + i + 4] and not covered[i]]
    tot = sum(1 for i in range(0, size - 3, 4) if orig[off + i:off + i + 4] != new[off + i:off + i + 4])
    msg += f'; {len(out)} of {tot} patched words are outside every FDE'
print(msg)
