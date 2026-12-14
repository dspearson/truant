#!/usr/bin/env python3
"""textrel.py DIRECTORY...

Which 64-bit little-endian ELF files have relocations that the loader applies to their
code (DT_TEXTREL, or DF_TEXTREL in DT_FLAGS)? For each: how many dynamic relocations lie
in an executable segment."""
import os
import struct
import sys

def one(path):
    try:
        with open(path, "rb") as f:
            d = f.read()
    except OSError:
        return None
    if len(d) < 64 or d[:4] != b"\x7fELF" or d[4] != 2 or d[5] != 1:
        return None
    machine = struct.unpack_from("<H", d, 18)[0]
    phoff, = struct.unpack_from("<Q", d, 0x20)
    phentsize, phnum = struct.unpack_from("<HH", d, 0x36)
    loads, dyn = [], None
    for i in range(phnum):
        at = phoff + i * phentsize
        if at + 56 > len(d):
            return None
        typ, flags, off, vaddr, paddr, filesz, memsz, align = struct.unpack_from("<IIQQQQQQ", d, at)
        if typ == 1:
            loads.append((vaddr, off, filesz, memsz, flags))
        elif typ == 2:
            dyn = (off, filesz)
    if dyn is None:
        return ("nodyn", machine, 0)
    tags = {}
    for at in range(dyn[0], min(dyn[0] + dyn[1], len(d) - 15), 16):
        tag, val = struct.unpack_from("<qQ", d, at)
        if tag == 0:
            break
        tags.setdefault(tag, val)
    textrel = 22 in tags or (tags.get(30, 0) & 4)
    def off_of(va):
        for vaddr, off, filesz, memsz, flags in loads:
            if vaddr <= va < vaddr + filesz:
                return off + va - vaddr
        return None
    def executable(va):
        return any(vaddr <= va < vaddr + memsz and flags & 1 for vaddr, off, filesz, memsz, flags in loads)
    in_code = 0
    for tab, size in ((7, 8), (23, 2)):  # DT_RELA/DT_RELASZ, DT_JMPREL/DT_PLTRELSZ
        if tab not in tags or size not in tags:
            continue
        start = off_of(tags[tab])
        if start is None:
            continue
        for at in range(start, min(start + tags[size], len(d) - 23), 24):
            r_offset, = struct.unpack_from("<Q", d, at)
            if executable(r_offset):
                in_code += 1
    return ("textrel" if textrel else "plain", machine, in_code)

files = flagged = withcode = 0
seen = set()
for root in sys.argv[1:]:
    for dirpath, _, names in os.walk(root):
        for name in names:
            path = os.path.join(dirpath, name)
            if os.path.islink(path) or not os.path.isfile(path):
                continue
            st = os.stat(path)
            if (st.st_dev, st.st_ino) in seen:
                continue
            seen.add((st.st_dev, st.st_ino))
            r = one(path)
            if r is None or r[0] == "nodyn":
                continue
            files += 1
            if r[0] == "textrel" or r[2]:
                flagged += r[0] == "textrel"
                withcode += r[2] > 0
                print("%-8s machine=%-4d relocations in code=%-6d %s" % (r[0], r[1], r[2], path))
print("TOTAL dynamic ELF files=%d with the TEXTREL mark=%d with relocations in code=%d" % (files, flagged, withcode))
