#!/usr/bin/env python3
"""noteorder.py DIR...

Counts the 64-bit ELF files under each DIR by where their first PT_NOTE entry stands in
the program header table: behind the last PT_LOAD entry, or in front of one. Prints the
files of the second kind.
"""
import os
import struct
import sys

counts = {"after": 0, "before": 0, "no note": 0}
shown = 0
for top in sys.argv[1:]:
    for dirpath, dirnames, filenames in os.walk(top):
        for name in filenames:
            p = os.path.join(dirpath, name)
            try:
                if os.path.islink(p) or not os.path.isfile(p):
                    continue
                with open(p, "rb") as f:
                    head = f.read(64)
                    if len(head) < 64 or head[:4] != b"\x7fELF" or head[4] != 2 or head[5] != 1:
                        continue
                    e_type, = struct.unpack_from("<H", head, 0x10)
                    phoff, = struct.unpack_from("<Q", head, 0x20)
                    phentsize, phnum = struct.unpack_from("<HH", head, 0x36)
                    if e_type not in (2, 3) or phnum == 0 or phentsize != 56:
                        continue
                    f.seek(phoff)
                    table = f.read(phentsize * phnum)
            except OSError:
                continue
            types = [struct.unpack_from("<I", table, i * 56)[0] for i in range(len(table) // 56)]
            loads = [i for i, t in enumerate(types) if t == 1]
            notes = [i for i, t in enumerate(types) if t == 4]
            if not loads:
                continue
            if not notes:
                counts["no note"] += 1
            elif notes[0] > loads[-1]:
                counts["after"] += 1
            else:
                counts["before"] += 1
                if shown < 40:
                    shown += 1
                    print("%s  type=%s  first note %d, last load %d" % (p, "DYN" if e_type == 3 else "EXEC", notes[0], loads[-1]))
print(counts)
