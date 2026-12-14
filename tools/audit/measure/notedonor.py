#!/usr/bin/env python3
"""notedonor.py DIRECTORY...   For every x86-64 / AArch64 ELF program or library: does every
PT_NOTE entry hold a GNU build ID (so that giving one up loses it), and is there a
PT_GNU_PROPERTY or PT_NULL entry that could be given up instead?"""
import os, struct, sys
PT_NULL, PT_NOTE, PT_GNU_PROPERTY = 0, 4, 0x6474E553
def build_id(b, align):
    at = 0
    while at + 12 <= len(b):
        n, d, t = struct.unpack_from("<III", b, at)
        if t == 3 and b[at + 12:at + 12 + n] == b"GNU\0":
            return True
        pad = lambda x: (x + align - 1) & ~(align - 1)
        at += 12 + pad(n) + pad(d)
    return False
seen, total, every, donor, example = set(), 0, 0, 0, None
for root in sys.argv[1:]:
    for dirpath, _, names in os.walk(root):
        for name in names:
            p = os.path.join(dirpath, name)
            try:
                if os.path.islink(p) or not os.path.isfile(p): continue
                st = os.stat(p)
                if (st.st_dev, st.st_ino) in seen: continue
                seen.add((st.st_dev, st.st_ino))
                with open(p, "rb", buffering=0) as f:
                    h = f.read(64)
                    if len(h) < 64 or h[:4] != b"\x7fELF" or h[4] != 2 or h[5] != 1: continue
                    etype, machine = struct.unpack_from("<HH", h, 16)
                    if etype not in (2, 3) or machine not in (62, 183): continue
                    phoff, = struct.unpack_from("<Q", h, 32); phentsize, phnum = struct.unpack_from("<HH", h, 54)
                    f.seek(phoff); table = f.read(phentsize * phnum)
                    phs = [struct.unpack_from("<IIQQQQQQ", table, i * phentsize) for i in range(phnum)]
                    notes = [ph for ph in phs if ph[0] == PT_NOTE]
                    if not notes: continue
                    total += 1
                    holds = []
                    for ph in notes:
                        f.seek(ph[2]); holds.append(build_id(f.read(min(ph[5], 1 << 16)), 8 if ph[7] == 8 else 4))
            except (OSError, struct.error):
                continue
            if all(holds):
                every += 1
                if any(ph[0] in (PT_NULL, PT_GNU_PROPERTY) for ph in phs):
                    donor += 1
                    example = example or p
print(f"{total} files with notes; in {every} every PT_NOTE entry holds a build ID; {donor} of those have a PT_GNU_PROPERTY or PT_NULL entry to give up instead (for example {example})")
