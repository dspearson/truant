#!/usr/bin/env python3
"""vgpreamble.py TRUANT WORKDIR DIRECTORY...

Valgrind knows a client request by sixteen bytes of code in front of it (four rotations
of %rdi that add up to nothing). In which x86-64 ELF files does a rewrite change one of
those preambles, or the three bytes of the request behind it?"""
import os
import subprocess
import sys

PRE = bytes.fromhex("48c1c70348c1c70d48c1c73d48c1c733")
truant, work = sys.argv[1], sys.argv[2]
files = with_pre = total = damaged = 0
seen = set()
for root in sys.argv[3:]:
    for dirpath, _, names in os.walk(root):
        for name in sorted(names):
            p = os.path.join(dirpath, name)
            try:
                if os.path.islink(p) or not os.path.isfile(p):
                    continue
                st = os.stat(p)
                if (st.st_dev, st.st_ino) in seen:
                    continue
                seen.add((st.st_dev, st.st_ino))
                with open(p, "rb") as f:
                    d = f.read()
            except OSError:
                continue
            if d[:4] != b"\x7fELF" or d[4] != 2 or d[18:20] != b"\x3e\x00":
                continue
            files += 1
            places = []
            at = d.find(PRE)
            while at >= 0:
                places.append(at)
                at = d.find(PRE, at + 1)
            if not places:
                continue
            with_pre += 1
            total += len(places)
            out = os.path.join(work, "vg.out")
            r = subprocess.run([truant, p, "-o", out], capture_output=True, text=True, timeout=900)
            if r.returncode != 0:
                print("REFUSED %s" % p)
                continue
            b = open(out, "rb").read()
            bad = [at for at in places if b[at:at + 19] != d[at:at + 19]]
            damaged += len(bad)
            if bad:
                print("%-50s preambles=%-4d changed=%d (first at file offset 0x%x)" % (os.path.basename(p)[:50], len(places), len(bad), bad[0]), flush=True)
print("TOTAL x86-64 ELF files=%d with a preamble=%d preambles=%d changed by the rewrite=%d" % (files, with_pre, total, damaged))
