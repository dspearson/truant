#!/usr/bin/env python3
"""Print the words of [start, end) in ORIGINAL and REWRITTEN side by side.
usage: a64words.py ORIGINAL REWRITTEN START END"""
import struct, sys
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
orig = open(sys.argv[1], 'rb').read(); new = open(sys.argv[2], 'rb').read()
va, off, size = text_of(orig)
a, b = int(sys.argv[3], 0), int(sys.argv[4], 0)
n = 0
for x in range(a, b, 4):
    o, = struct.unpack_from('<I', orig, off + x - va); w, = struct.unpack_from('<I', new, off + x - va)
    if o != w: n += 1
    print(f'0x{x:x}: {o:08x} {"" if o == w else "-> %08x PATCHED" % w}')
print(f'{n} patched')
