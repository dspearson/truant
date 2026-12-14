#!/usr/bin/env python3
"""v8words.py FILE DATA_VA CODE_VA CODE_SIZE: the first words of the data of V8's blob in an
ELF file, and the bytes around the start and the end of its code."""
import struct, sys
data = open(sys.argv[1], 'rb').read()
blob, code, code_size = (int(x, 0) for x in sys.argv[2:5])
phoff, = struct.unpack_from('<Q', data, 0x20)
phnum, = struct.unpack_from('<H', data, 0x38)
loads = []
for i in range(phnum):
    t, f, off, va, _, filesz, memsz, al = struct.unpack_from('<IIQQQQQQ', data, phoff + i * 56)
    if t == 1:
        loads.append((va, off, filesz))
def fo(va):
    for v, off, size in loads:
        if v <= va < v + size:
            return off + va - v
    raise SystemExit('no file bytes at %#x' % va)
b = fo(blob)
print('data at file offset %#x, code at file offset %#x' % (b, fo(code)))
words = struct.unpack_from('<48I', data, b)
for i in range(0, 48, 8):
    print('  +%3d: %s' % (i * 4, ' '.join('%#x' % w for w in words[i:i + 8])))
c = fo(code)
print('code begins', data[c:c + 16].hex(), '; in front of it', data[c - 16:c].hex())
print('code ends', data[c + code_size - 16:c + code_size].hex(), '; behind it', data[c + code_size:c + code_size + 16].hex())
