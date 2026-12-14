#!/usr/bin/env python3
"""usage: pe-execsec.py FILE...   Lists PE files with more than one section that holds code."""
import struct, sys
files = multi = 0
for path in sys.argv[1:]:
    try:
        with open(path, "rb") as f:
            d = f.read(4096)
    except OSError:
        continue
    if len(d) < 0x40 or d[:2] != b"MZ":
        continue
    pe, = struct.unpack_from("<I", d, 0x3C)
    if pe + 24 > len(d) or d[pe:pe + 4] != b"PE\0\0":
        continue
    nsec, = struct.unpack_from("<H", d, pe + 6)
    optsize, = struct.unpack_from("<H", d, pe + 20)
    tab = pe + 24 + optsize
    files += 1
    code = []
    for i in range(nsec):
        o = tab + 40 * i
        if o + 40 > len(d):
            break
        name = d[o:o + 8].rstrip(b"\0").decode(errors="replace")
        vsize, va, rsize, roff = struct.unpack_from("<IIII", d, o + 8)
        ch, = struct.unpack_from("<I", d, o + 36)
        if ch & 0x20000020 and rsize:   # MEM_EXECUTE or CNT_CODE, with bytes in the file
            code.append((name, vsize))
    if len(code) > 1:
        multi += 1
        print(path, " ".join(f"{n}={s}" for n, s in code))
print(f"{files} PE files, {multi} with more than one code section", file=sys.stderr)
