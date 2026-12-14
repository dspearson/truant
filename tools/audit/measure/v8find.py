#!/usr/bin/env python3
"""v8find.py FILE...   Finds the embedded builtins of V8 in a file of any format by what the
file says about them itself: behind the data of the blob stand the size of its code and
the size of that data (two 32-bit numbers), and the data begins with a table that says
where in the code each builtin lies. The code is then where the padding between the
builtins is. Prints file offsets. A prototype for the rule in truant."""
import struct, sys, re

FILL = 0xCC

def tables(data, p, code_size, data_size):
    """The (offset, length) of every builtin, sorted, if a table of them begins in the
    data in front of `p`; with the size of the header, of an entry and the alignment."""
    blob = (p - data_size) & ~7
    for header in (24, 16):
        for entry in (12, 16, 28, 32, 8, 20, 24, 36, 40, 44, 48, 52, 56, 60, 64):
            for align in (64, 32, 16):
                at = blob + header
                total, found = 0, []
                while total < code_size and len(found) < 100000 and at + 8 <= p:
                    off, length = struct.unpack_from('<II', data, at)
                    if off % align or length == 0 or off + length > code_size:
                        break
                    # At least one byte of padding stands behind every builtin.
                    padded = ((off + length) // align + 1) * align - off
                    total += padded
                    found.append((off, length))
                    at += entry
                if total != code_size or len(found) < 16:
                    continue
                # The table ends here: an entry of a longer table would go on with the
                # tiling (then this is a piece of that table, not the end of the data).
                if at + 4 <= len(data) and struct.unpack_from('<I', data, at)[0] == total and at != p:
                    continue
                if at == p:
                    continue
                found.sort()
                expect = 0
                for off, length in found:
                    if off != expect:
                        break
                    expect = ((off + length) // align + 1) * align
                else:
                    return found, header, entry, align
    return None

def code_of(data, found, code_size, step):
    gaps = [(off + length, nxt) for (off, length), (nxt, _) in zip(found, found[1:] + [(code_size, 0)]) if nxt > off + length]
    first = gaps[:8]
    hits = []
    for start in range(0, len(data) - code_size + 1, step):
        if all(data[start + a] == FILL and data[start + b - 1] == FILL for a, b in first):
            if all(data[start + a:start + b] == bytes([FILL]) * (b - a) for a, b in gaps):
                hits.append(start)
    return hits, len(gaps)

def scan(path):
    data = open(path, 'rb').read()
    out = []
    # A cheap sieve first: the two sizes are aligned to four bytes.
    for p in range(0, len(data) - 8, 4):
        code_size, data_size = struct.unpack_from('<II', data, p)
        if code_size < 4096 or code_size % 16 or code_size > len(data):
            continue
        if data_size < 64 or data_size > p or data_size > (64 << 20):
            continue
        blob = (p - data_size) & ~7
        off, length = struct.unpack_from('<II', data, blob + 24)
        off2, length2 = struct.unpack_from('<II', data, blob + 16)
        if not ((off % 16 == 0 and 0 < length and off + length <= code_size) or (off2 % 16 == 0 and 0 < length2 and off2 + length2 <= code_size)):
            continue
        t = tables(data, p, code_size, data_size)
        if not t:
            continue
        found, header, entry, align = t
        hits, gaps = code_of(data, found, code_size, 4096)
        how = 'page'
        if not hits:
            hits, gaps = code_of(data, found, code_size, align)
            how = 'aligned to %d' % align
        out.append((p, code_size, data_size, len(found), header, entry, align, hits, gaps, how))
    return out

for path in sys.argv[1:]:
    res = scan(path)
    if not res:
        print('%s: no embedded builtins found' % path)
    for p, code_size, data_size, n, header, entry, align, hits, gaps, how in res:
        print('%s: sizes at file offset %#x: code %d bytes, data %d bytes; %d builtins (header %d, entry %d, aligned to %d); code at file offset %s (%s, %d gaps of padding)' % (
            path, p, code_size, data_size, n, header, entry, align, ', '.join('%#x' % h for h in hits) or 'NOT FOUND', how, gaps))
