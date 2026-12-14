#!/usr/bin/env python3
"""loglines.py TRUANT PATTERN JOBS DIRECTORY...

Runs `TRUANT --dry-run` on every x86-64 and AArch64 ELF file of the directories (each
inode once, links not followed) and prints the files whose log has a line with PATTERN,
with that line. For asking how often a rule of the block finder applies on a system."""
import os
import re
import struct
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

truant, pattern, jobs = sys.argv[1], re.compile(sys.argv[2]), int(sys.argv[3])
seen, files = set(), []
for root in sys.argv[4:]:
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
                with open(path, "rb") as f:
                    head = f.read(20)
            except OSError:
                continue
            if len(head) < 20 or head[:4] != b"\x7fELF" or head[4] != 2 or head[5] != 1:
                continue
            if struct.unpack_from("<H", head, 18)[0] in (62, 183):
                files.append(path)


def one(path):
    try:
        r = subprocess.run([truant, "--dry-run", path], capture_output=True, text=True, timeout=1800)
    except subprocess.TimeoutExpired:
        return path, None, ["TIMEOUT"]
    lines = [l.split("truant::", 1)[-1] for l in r.stderr.splitlines() if pattern.search(l)]
    return path, r.returncode, lines


hits = refused = 0
with ThreadPoolExecutor(max_workers=jobs) as pool:
    for path, rc, lines in pool.map(one, files):
        if rc != 0:
            refused += 1
        if lines:
            hits += 1
            print("%s\t%s" % (path, " | ".join(l[:160] for l in lines)), flush=True)
print("TOTAL files=%d with-a-match=%d not-rewritten=%d" % (len(files), hits, refused))
