#!/usr/bin/env python3
"""Experiment: give the new segment of a truant output a section header.
usage: addsec.py IN OUT   (new .shstrtab and section header table are appended to the file)"""
import struct, sys
src, dst = sys.argv[1], sys.argv[2]
d = bytearray(open(src, 'rb').read())
e_phoff, e_shoff = struct.unpack_from('<QQ', d, 32)
e_phentsize, e_phnum, e_shentsize, e_shnum, e_shstrndx = struct.unpack_from('<HHHHH', d, 54)
seg = None
for i in range(e_phnum):
    p_type, p_flags, p_offset, p_vaddr, p_paddr, p_filesz, p_memsz, p_align = struct.unpack_from('<IIQQQQQQ', d, e_phoff + i * e_phentsize)
    if p_type == 1 and p_paddr == 0x0100544e41555254:
        seg = (p_offset, p_vaddr, p_filesz, p_memsz, p_flags)
assert seg, "no truant segment"
shdrs = [bytearray(d[e_shoff + i * 64: e_shoff + (i + 1) * 64]) for i in range(e_shnum)]
name_off, name_size = struct.unpack_from('<QQ', shdrs[e_shstrndx], 24)
strtab = bytearray(d[name_off:name_off + name_size])
new_name = len(strtab)
strtab += b'.truant\0'
while len(d) % 8: d.append(0)
new_str_off = len(d)
d += strtab
while len(d) % 8: d.append(0)
struct.pack_into('<QQ', shdrs[e_shstrndx], 24, new_str_off, len(strtab))
flags = 2 | (4 if seg[4] & 1 else 0) | (1 if seg[4] & 2 else 0)   # ALLOC, EXECINSTR, WRITE
new = struct.pack('<IIQQQQIIQQ', new_name, 1, flags, seg[1], seg[0], seg[2], 0, 0, 16, 0)
new_shoff = len(d)
for s in shdrs: d += s
d += new
struct.pack_into('<Q', d, 40, new_shoff)
struct.pack_into('<H', d, 60, e_shnum + 1)
open(dst, 'wb').write(d)
