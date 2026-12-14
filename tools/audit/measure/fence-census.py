#!/usr/bin/env python3
"""fence-census.py DIRECTORY...   Which ELF files for x86-64 have runs of `ud2` (0f 0b) of a
page or more, and in which of them two such runs are at most 64 KiB apart: the byte-level
half of truant's rule for the code that a tool of Valgrind keeps for the program under it
(x86_blocks::fenced_code)."""
import mmap, os, re, struct, sys
FENCE = re.compile(rb'(?:\x0f\x0b){2048,}')
seen, files, with_fence, fenced = set(), 0, 0, 0
for root in sys.argv[1:]:
    for dirpath, _, names in os.walk(root):
        for name in sorted(names):
            path = os.path.join(dirpath, name)
            try:
                if os.path.islink(path) or not os.path.isfile(path):
                    continue
                st = os.stat(path)
                if (st.st_dev, st.st_ino) in seen or st.st_size < 8192:
                    continue
                seen.add((st.st_dev, st.st_ino))
                with open(path, 'rb') as f:
                    head = f.read(20)
                    if head[:4] != b'\x7fELF' or head[4] != 2 or head[5] != 1:
                        continue
                    if struct.unpack_from('<H', head, 18)[0] != 62:
                        continue
                    data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            except (OSError, ValueError):
                continue
            files += 1
            runs = [(m.start(), m.end()) for m in FENCE.finditer(data)]
            if runs:
                with_fence += 1
                pairs = [(a, b) for a, b in zip(runs, runs[1:]) if b[0] - a[1] <= 65536]
                fenced += bool(pairs)
                print('%s: %d run(s)%s' % (path, len(runs), ''.join(', %d bytes fenced in at %#x' % (b[0] - a[1], a[1]) for a, b in pairs)), flush=True)
print('%d ELF files for x86-64, %d with a page of ud2, %d with code fenced in' % (files, with_fence, fenced), flush=True)
