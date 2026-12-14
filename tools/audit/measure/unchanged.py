#!/usr/bin/env python3
"""unchanged.py ORIGINAL REWRITTEN OFFSET SIZE [CHUNK]
Long stretches of a region (file offset and size, e.g. the text) that a rewrite left
unchanged, by chunks: where the code is that got no patch at all."""
import sys
a = open(sys.argv[1], "rb").read()
b = open(sys.argv[2], "rb").read()
off, size = int(sys.argv[3], 0), int(sys.argv[4], 0)
chunk = int(sys.argv[5], 0) if len(sys.argv) > 5 else 65536
run_start = None
total_unchanged = 0
for at in range(off, off + size, chunk):
    same = a[at:at + chunk] == b[at:at + chunk]
    if same:
        total_unchanged += chunk
        if run_start is None:
            run_start = at
    elif run_start is not None:
        if at - run_start >= 4 * chunk:
            print("unchanged 0x%x..0x%x (%d KiB)" % (run_start, at, (at - run_start) // 1024))
        run_start = None
if run_start is not None and off + size - run_start >= 4 * chunk:
    print("unchanged 0x%x..0x%x (%d KiB)" % (run_start, off + size, (off + size - run_start) // 1024))
print("unchanged chunks in all: %d KiB of %d KiB" % (total_unchanged // 1024, size // 1024))
