#!/usr/bin/env python3
"""Experiment 2: section headers for the new segment of a truant output, with a relocated
.dynamic described by the .dynamic section header.  usage: addsec2.py IN OUT"""
import struct, sys
src, dst = sys.argv[1], sys.argv[2]
d = bytearray(open(src, 'rb').read())
e_phoff, e_shoff = struct.unpack_from('<QQ', d, 32)
e_phentsize, e_phnum, e_shentsize, e_shnum, e_shstrndx = struct.unpack_from('<HHHHH', d, 54)
seg = dyn = None
for i in range(e_phnum):
    p_type, p_flags, p_offset, p_vaddr, p_paddr, p_filesz, p_memsz, p_align = struct.unpack_from('<IIQQQQQQ', d, e_phoff + i * e_phentsize)
    if p_type == 1 and p_paddr == 0x0100544e41555254:
        seg = (p_offset, p_vaddr, p_filesz, p_flags)
    if p_type == 2:
        dyn = (p_offset, p_vaddr, p_filesz)
assert seg
shdrs = [bytearray(d[e_shoff + i * 64: e_shoff + (i + 1) * 64]) for i in range(e_shnum)]
name_off, name_size = struct.unpack_from('<QQ', shdrs[e_shstrndx], 24)
strtab = bytearray(d[name_off:name_off + name_size])
n1 = len(strtab); strtab += b'.truant\0'
n2 = len(strtab); strtab += b'.truant.1\0'
while len(d) % 8: d.append(0)
new_str_off = len(d); d += strtab
while len(d) % 8: d.append(0)
struct.pack_into('<QQ', shdrs[e_shstrndx], 24, new_str_off, len(strtab))
flags = 2 | (4 if seg[3] & 1 else 0) | (1 if seg[3] & 2 else 0)
def sec(name, va, off, size):
    return struct.pack('<IIQQQQIIQQ', name, 1, flags, va, off, size, 0, 0, 1, 0)
new = []
inside = dyn and seg[1] <= dyn[1] and dyn[1] + dyn[2] <= seg[1] + seg[2]
if inside:
    for s in shdrs:
        if struct.unpack_from('<I', s, 4)[0] == 6:      # SHT_DYNAMIC
            struct.pack_into('<QQQ', s, 16, dyn[1], dyn[0], dyn[2])
    head = dyn[1] - seg[1]
    new.append(sec(n1, seg[1], seg[0], head))
    tail = seg[1] + seg[2] - (dyn[1] + dyn[2])
    if tail: new.append(sec(n2, dyn[1] + dyn[2], dyn[0] + dyn[2], tail))
else:
    new.append(sec(n1, seg[1], seg[0], seg[2]))
new_shoff = len(d)
for s in shdrs: d += s
for s in new: d += s
struct.pack_into('<Q', d, 40, new_shoff)
struct.pack_into('<H', d, 60, e_shnum + len(new))
open(dst, 'wb').write(d)
print("dynamic inside the new segment:", bool(inside), "sections added:", len(new))
