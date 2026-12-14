#!/usr/bin/env python3
"""v8census.py FILE|DIRECTORY...   For every ELF file for x86-64 or AArch64: does it carry
builtins of V8, by the rule of tools/v8find.py (the two sizes behind the data of the blob,
a table that tiles the code, padding in the code where the table says)? The sieve over the
places where the sizes could stand is done with numpy; the rest is the prototype's.
Prints one line for each file that has them, and a count at the end."""
import mmap, os, struct, sys
import numpy

FILL = 0xCC
ENTRIES = (12, 16, 28, 32, 8, 20, 24, 36, 40, 44, 48, 52, 56, 60, 64)

def table(data, sizes, code_size, data_size):
    blob = (sizes - data_size) & ~7
    for header in (24, 16):
        at0 = blob + header
        if at0 + 8 > len(data):
            continue
        off, length = struct.unpack_from('<II', data, at0)
        if off % 16 or length == 0 or off + length >= code_size:
            continue
        for entry in ENTRIES:
            for align in (64, 32, 16):
                at, total, found = at0, 0, []
                while total < code_size and len(found) < 65536 and at + entry <= sizes:
                    off, length = struct.unpack_from('<II', data, at)
                    if off % align or length == 0:
                        break
                    end = ((off + length) // align + 1) * align
                    if end > code_size:
                        break
                    total += end - off
                    found.append((off, length))
                    at += entry
                if total != code_size or len(found) < 16 or at >= sizes:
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

def code_of(data, found, code_size, align):
    gaps = [(off + length, nxt) for (off, length), (nxt, _) in zip(found, found[1:] + [(code_size, 0)])]
    arr = numpy.frombuffer(data, dtype=numpy.uint8)
    limit = len(arr) - code_size
    if limit < 0:
        return []
    count = limit // 16 + 1
    mask = numpy.ones(count, dtype=bool)
    for a, b in gaps[:8]:
        # Every sixteenth byte from `a` on: the byte at `start + a` for each aligned start.
        mask &= arr[a::16][:count] == FILL
        mask &= arr[b - 1::16][:count] == FILL
    hits = []
    for start in numpy.flatnonzero(mask):
        start = int(start) * 16
        if all(data[start + a:start + b] == bytes([FILL]) * (b - a) for a, b in gaps):
            hits.append(start)
    return hits

def scan(path):
    # The file is mapped, not read: the biggest ELF files of a system are gigabytes.
    try:
        with open(path, 'rb') as f:
            if os.fstat(f.fileno()).st_size < 4096:
                return []
            data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    except (OSError, ValueError):
        return None
    n = len(data) // 4
    words = numpy.frombuffer(data, dtype='<u4', count=n)
    out = []
    CHUNK = 1 << 22
    for base in range(0, n - 1, CHUNK):
        cs = words[base:base + CHUNK]
        ds = words[base + 1:base + CHUNK + 1]
        m = min(len(cs), len(ds))
        cs, ds = cs[:m], ds[:m]
        where = (numpy.arange(m, dtype=numpy.int64) + base) * 4
        mask = (cs >= 256) & ((cs & 15) == 0) & (cs <= len(data)) & (ds >= 128) & (ds <= where) & (ds <= (64 << 20))
        for i in numpy.flatnonzero(mask):
            p = (base + int(i)) * 4
            code_size, data_size = int(cs[i]), int(ds[i])
            t = table(data, p, code_size, data_size)
            if not t:
                continue
            found, header, entry, align = t
            hits = code_of(data, found, code_size, align)
            out.append((p, code_size, data_size, len(found), header, entry, align, hits))
    return out

seen, paths = set(), []
for root in sys.argv[1:]:
    if os.path.isfile(root):
        paths.append(root)
        continue
    for dirpath, _, names in os.walk(root):
        for name in sorted(names):
            path = os.path.join(dirpath, name)
            try:
                if os.path.islink(path) or not os.path.isfile(path):
                    continue
                st = os.stat(path)
                if (st.st_dev, st.st_ino) in seen:
                    continue
                seen.add((st.st_dev, st.st_ino))
                with open(path, 'rb') as f:
                    head = f.read(20)
                if head[:4] != b'\x7fELF' or head[4] != 2 or head[5] != 1:
                    continue
                if struct.unpack_from('<H', head, 18)[0] not in (62, 183):
                    continue
            except OSError:
                continue
            paths.append(path)
with_blob = unreadable = 0
print('%d ELF files for x86-64 and AArch64 to look at' % len(paths), file=sys.stderr, flush=True)
for k, path in enumerate(paths):
    if k % 500 == 0:
        print('at file %d: %s' % (k, path), file=sys.stderr, flush=True)
    res = scan(path)
    if res is None:
        unreadable += 1
        continue
    for p, code_size, data_size, n, header, entry, align, hits in res:
        with_blob += 1
        print('%s: sizes at %#x, code %d bytes, %d builtins (header %d, entry %d, aligned to %d), code at file offset %s' % (
            path, p, code_size, n, header, entry, align, ', '.join('%#x' % h for h in hits) or 'NOT FOUND'), flush=True)
print('%d ELF files for x86-64 and AArch64, %d unreadable, %d blob(s)' % (len(paths), unreadable, with_blob), flush=True)
