#!/usr/bin/env python3
"""Patched words of a rewritten AArch64 ELF whose straight-line code runs into a word that
is no instruction: almost certainly data that was patched as code.
usage: a64garbage.py ORIGINAL REWRITTEN   (reads `llvm-objdump -d ORIGINAL` from stdin)"""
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

orig = open(sys.argv[1], 'rb').read(); new = open(sys.argv[2], 'rb').read()
va, off, size = text_of(orig)
mn = {}
line = re.compile(r'^\s*([0-9a-f]+):\s+([0-9a-f]{8})\s+(\S+)')
for l in sys.stdin:
    m = line.match(l)
    if m:
        mn[int(m.group(1), 16)] = m.group(3)
ENDS = ('b', 'br', 'bl', 'blr', 'ret', 'eret', 'cbz', 'cbnz', 'tbz', 'tbnz', 'braa', 'brab', 'retaa', 'retab', 'blraa', 'blrab', 'braaz', 'brabz', 'blraaz', 'blrabz')
bad = []
patched = 0
for i in range(0, size - 3, 4):
    if orig[off + i:off + i + 4] == new[off + i:off + i + 4]:
        continue
    patched += 1
    a = va + i
    for k in range(0, 4 * 64, 4):
        m = mn.get(a + k)
        if m is None or m in ('<unknown>', 'udf', '.word', '.byte'):
            bad.append((a, k // 4, m)); break
        if m in ENDS or m.startswith('b.') or m.startswith('bc.'):
            break
print(f'{sys.argv[1]}: {patched} patched words, {len(bad)} of them run into a word that is no instruction')
for a, k, m in bad[:10]:
    w, = struct.unpack_from('<I', orig, off + a - va)
    print(f'  0x{a:x}: {w:08x}, {k} words on: {m}')
