#!/usr/bin/env python3
"""fde_at.py FILE VA...   Does the search table of .eh_frame_hdr have a function at VA, and
which functions come before and after it (with the length the FDE gives)?"""
import bisect
import struct
import sys

d = open(sys.argv[1], "rb").read()
shoff, = struct.unpack_from("<Q", d, 0x28)
shentsize, shnum, shstrndx = struct.unpack_from("<HHH", d, 0x3A)
secs = []
for i in range(shnum):
    name, typ, flags, addr, off, size = struct.unpack_from("<IIQQQQ", d, shoff + i * shentsize)
    secs.append((name, addr, off, size))
stroff = secs[shstrndx][2]
def nm(n):
    e = d.find(b"\0", stroff + n)
    return d[stroff + n:e].decode()
by = {nm(n): (a, o, s) for n, a, o, s in secs}
hva, hoff, hsize = by[".eh_frame_hdr"]
eva, eoff, esize = by[".eh_frame"]
version, eh_ptr_enc, count_enc, table_enc = d[hoff:hoff + 4]
assert table_enc == 0x3B and count_enc == 0x03, (hex(table_enc), hex(count_enc))
count, = struct.unpack_from("<I", d, hoff + 8)
table = [struct.unpack_from("<ii", d, hoff + 12 + 8 * i) for i in range(count)]
starts = [hva + loc for loc, _ in table]
def length(i):
    fde_va = hva + table[i][1]
    fo = eoff + (fde_va - eva)
    ln, cie = struct.unpack_from("<II", d, fo)
    # pc_begin (assume pcrel sdata4, the usual encoding), then pc_range as udata4
    rng, = struct.unpack_from("<I", d, fo + 12)
    return rng
print("%d functions in the search table" % count)
for va in (int(x, 0) for x in sys.argv[2:]):
    i = bisect.bisect_right(starts, va) - 1
    for j in (i, i + 1):
        if 0 <= j < count:
            print("  0x%x: function 0x%x, %d bytes%s" % (va, starts[j], length(j), "  <- starts here" if starts[j] == va else ""))
