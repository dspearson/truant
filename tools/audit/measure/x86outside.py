#!/usr/bin/env python3
"""Patch sites of a rewritten x86-64 ELF that lie outside every FDE of .eh_frame.
Reads `llvm-dwarfdump --eh-frame ORIGINAL` on stdin.  usage: x86outside.py ORIGINAL REWRITTEN"""
import re, struct, sys, collections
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
o = open(sys.argv[1], 'rb').read(); n = open(sys.argv[2], 'rb').read()
va, off, size = text_of(o)
cov = bytearray(size)
for l in sys.stdin:
    m = re.search(r'FDE .*pc=([0-9a-f]+)\.\.\.([0-9a-f]+)', l)
    if m:
        a, b = int(m.group(1), 16), int(m.group(2), 16)
        for x in range(max(a, va), min(b, va + size)): cov[x - va] = 1
sites = []; i = 0
while i < size:
    if o[off + i] != n[off + i] and n[off + i] == 0xE9:
        sites.append(i); i += 5
    else:
        i += 1
out = [s for s in sites if not cov[s]]
kinds = collections.Counter()
for s in out:
    b = o[off + s:off + s + 5]
    kinds['nop/int3 padding' if b[0] in (0x90, 0xCC, 0x66, 0x0F) and (b[0] != 0x0F or b[1] == 0x1F) else 'other'] += 1
print(f'{sys.argv[1]}: {len(sites)} patch sites, {len(out)} outside every FDE ({100.0 * sum(cov) / size:.1f}% of the text is in FDEs): {dict(kinds)}')
shown = 0
for s in out:
    b = o[off + s:off + s + 5]
    if not (b[0] in (0x90, 0xCC, 0x66, 0x0F) and (b[0] != 0x0F or b[1] == 0x1F)):
        print(f'  0x{va + s:x}: {o[off + s:off + s + 16].hex() + "  " + "".join(chr(c) if 32 <= c < 127 else "." for c in o[off + s - 8:off + s + 24])}'); shown += 1
        if shown >= 40: break
