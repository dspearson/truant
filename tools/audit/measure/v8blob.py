#!/usr/bin/env python3
"""Show the embedded blob of V8 in an ELF file that names it: where the code and the data
of the blob are, how big, and the first words of the data. Usage: v8blob.py FILE"""
import struct, subprocess, sys
path = sys.argv[1]
data = open(path, 'rb').read()
syms = {}
for line in subprocess.run(['nm', path], capture_output=True, text=True).stdout.splitlines():
    parts = line.split()
    if len(parts) == 3 and 'embedded_blob' in parts[2]:
        syms[parts[2]] = int(parts[0], 16)
phoff, = struct.unpack_from('<Q', data, 0x20)
phnum, = struct.unpack_from('<H', data, 0x38)
loads = []
for i in range(phnum):
    t, f, off, va, _, filesz, memsz, al = struct.unpack_from('<IIQQQQQQ', data, phoff + i * 56)
    if t == 1:
        loads.append((va, off, filesz, f))
def at(va, n):
    for v, off, size, _ in loads:
        if v <= va < v + size:
            return data[off + va - v: off + va - v + n]
    raise SystemExit('no file bytes at %#x' % va)
for name, va in sorted(syms.items(), key=lambda kv: kv[1]):
    print('%-44s %#x' % (name, va))
code = next(v for k, v in syms.items() if k.endswith('blob_code_'))
blob = next(v for k, v in syms.items() if k.endswith('blob_data_'))
code_size, = struct.unpack('<I', at(next(v for k, v in syms.items() if k.endswith('code_size_')), 4))
data_size, = struct.unpack('<I', at(next(v for k, v in syms.items() if k.endswith('data_size_')), 4))
print('code %#x..%#x (%d bytes), data %#x..%#x (%d bytes)' % (code, code + code_size, code_size, blob, blob + data_size, data_size))
head = at(blob, 24 + 12 * 8)
print('hashes', ' '.join('%016x' % x for x in struct.unpack_from('<3Q', head, 0)))
for i in range(8):
    print('  entry %d: %s' % (i, ' '.join('%#x' % x for x in struct.unpack_from('<3I', head, 24 + 12 * i))))
print('page before the code ends with', at(code - 16, 16).hex(), '; code begins', at(code, 16).hex())
print('bytes behind the code', at(code + code_size - 8, 24).hex())
