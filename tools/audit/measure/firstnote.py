#!/usr/bin/env python3
"""firstnote.py DIR...

For the 64-bit ELF files under each DIR: what the FIRST PT_NOTE entry of the program
header table describes (the rewrite turns that entry into its new segment), and whether
another PT_NOTE entry still describes a build-id note afterwards.
"""
import os
import struct
import sys

def notes_in(blob, align):
    out, at = [], 0
    while at + 12 <= len(blob):
        namesz, descsz, typ = struct.unpack_from("<III", blob, at)
        name = blob[at + 12: at + 12 + namesz].rstrip(b"\0")
        out.append((name, typ))
        step = lambda n: (n + align - 1) & ~(align - 1)
        at += 12 + step(namesz) + step(descsz)
        if namesz > 256 or descsz > 1 << 20:
            break
    return out

counts = {}
examples = {}
for top in sys.argv[1:]:
    for dp, dn, fn in os.walk(top):
        for name in fn:
            p = os.path.join(dp, name)
            try:
                if os.path.islink(p) or not os.path.isfile(p):
                    continue
                with open(p, "rb") as f:
                    head = f.read(64)
                    if len(head) < 64 or head[:4] != b"\x7fELF" or head[4] != 2 or head[5] != 1:
                        continue
                    e_type, = struct.unpack_from("<H", head, 0x10)
                    if e_type not in (2, 3):
                        continue
                    phoff, = struct.unpack_from("<Q", head, 0x20)
                    phentsize, phnum = struct.unpack_from("<HH", head, 0x36)
                    f.seek(phoff)
                    table = f.read(phentsize * phnum)
                    entries = []
                    for i in range(len(table) // 56):
                        typ, flags, off, va, pa, filesz, memsz, align = struct.unpack_from("<IIQQQQQQ", table, i * 56)
                        if typ == 4:
                            f.seek(off)
                            entries.append(notes_in(f.read(min(filesz, 1 << 16)), 8 if align == 8 else 4))
            except (OSError, struct.error):
                continue
            is_build_id = lambda n: n == (b"GNU", 3)
            if not entries:
                key = "no PT_NOTE"
            else:
                first_has = any(is_build_id(n) for n in entries[0])
                later_has = any(is_build_id(n) for e in entries[1:] for n in e)
                any_has = first_has or later_has
                if not any_has:
                    key = "no build-id in any PT_NOTE"
                elif first_has and not later_has:
                    key = "build-id only in the FIRST PT_NOTE (lost from the table)"
                else:
                    key = "build-id in a later PT_NOTE (kept)"
            counts[key] = counts.get(key, 0) + 1
            examples.setdefault(key, []).append(p)
for key, n in sorted(counts.items(), key=lambda kv: -kv[1]):
    print("%6d  %s   e.g. %s" % (n, key, ", ".join(examples[key][:3])))
