#!/usr/bin/env python3
"""census.py TRUANT PATTERN JOBS DIRECTORY...

Runs `TRUANT --dry-run` on every x86-64 and AArch64 ELF file of the directories (each
inode once, links not followed). Prints a line for each file whose log has a line with
PATTERN (`HIT`, with the lines), for each file that is not rewritten (`NOT`, with the exit
status and the last line of the log) and for each that takes longer than a minute
(`SLOW`), then the reasons of the files that are not rewritten with their counts, and the
totals. Like loglines.py, which only counts what is not rewritten."""
import os
import re
import struct
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

truant, pattern, jobs = sys.argv[1], re.compile(sys.argv[2]), int(sys.argv[3])
ANSI = re.compile(r"\x1b\[[0-9;]*m")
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
                # (Unbuffered: a buffered read takes 128 KiB of every file of the system.)
                with open(path, "rb", buffering=0) as f:
                    head = f.read(20)
            except OSError:
                continue
            if len(head) < 20 or head[:4] != b"\x7fELF" or head[4] != 2 or head[5] != 1:
                continue
            if struct.unpack_from("<H", head, 18)[0] in (62, 183):
                files.append(path)
print("%d ELF files for x86-64 and AArch64 to look at" % len(files), file=sys.stderr, flush=True)


def one(path):
    start = time.time()
    try:
        r = subprocess.run([truant, "--dry-run", path], capture_output=True, text=True, errors="replace", timeout=1800)
    except subprocess.TimeoutExpired:
        return path, "timeout", [], "TIMEOUT", time.time() - start
    log = [ANSI.sub("", l) for l in r.stderr.splitlines()]
    hits = [l.split("truant::", 1)[-1] for l in log if pattern.search(l)]
    last = ([l.strip() for l in log if l.strip()] or [""])[-1]
    return path, r.returncode, hits, last, time.time() - start


hits = 0
reasons = Counter()
status = Counter()
with ThreadPoolExecutor(max_workers=jobs) as pool:
    for k, (path, rc, lines, last, took) in enumerate(pool.map(one, files)):
        if k % 1000 == 0:
            print("at file %d: %s" % (k, path), file=sys.stderr, flush=True)
        status[rc] += 1
        if lines:
            hits += 1
            print("HIT\t%s\t%s" % (path, " | ".join(l[:200] for l in lines)), flush=True)
        if rc != 0:
            print("NOT\t%s\t%s\t%s" % (path, rc, last[:200]), flush=True)
            reasons[re.sub(r"0x[0-9a-fA-F]+|\d+", "N", last)[:110]] += 1
        if took > 60:
            print("SLOW\t%s\t%.0f s" % (path, took), flush=True)
for reason, count in reasons.most_common():
    print("REASON\t%d\t%s" % (count, reason))
print("TOTAL files=%d with-a-match=%d by-exit-status=%s" % (len(files), hits, dict(status)))
