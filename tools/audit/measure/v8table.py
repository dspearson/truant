#!/usr/bin/env python3
"""v8table.py FILE BLOB_FILE_OFFSET CODE_SIZE [HEADER ENTRY ALIGN]: walks the table of
builtins in the data of V8's blob and says where it stops being a tiling of the code."""
import struct, sys
data = open(sys.argv[1], 'rb').read()
blob, code_size = int(sys.argv[2], 0), int(sys.argv[3], 0)
header, entry, align = (int(x) for x in (sys.argv[4:7] or (24, 12, 64)))
at, total, n, expect, odd = blob + header, 0, 0, 0, 0
while total < code_size and n < 5000:
    off, length, meta = struct.unpack_from('<III', data, at)
    padded = -(-(off + length) // align) * align - off
    if off != expect or length == 0 or off % align:
        odd += 1
        if odd <= 12:
            print('entry %d: offset %#x length %#x meta %#x, expected offset %#x (gap %d)' % (n, off, length, meta, expect, off - expect))
    expect = off + padded
    total += padded
    n += 1
    at += entry
print('%d entries, total %d of %d, %d odd; next words: %s' % (n, total, code_size, odd, ' '.join('%#x' % x for x in struct.unpack_from('<8I', data, at))))
