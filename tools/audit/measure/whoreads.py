#!/usr/bin/env python3
"""whoreads.py FILE TEXT_VA TEXT_OFFSET TEXT_SIZE TARGET_VA...
Which places of the text hold a 32-bit displacement that, taken relative to the end of the
displacement, leads to TARGET_VA: the instructions that address it relative to themselves
(when the displacement is the last thing in the instruction). Needs numpy."""
import sys
import numpy as np

path = sys.argv[1]
text_va, text_off, text_size = (int(x, 0) for x in sys.argv[2:5])
data = np.fromfile(path, dtype=np.uint8, count=text_size, offset=text_off)
for target in (int(x, 0) for x in sys.argv[5:]):
    hits = []
    for a in range(4):
        n = (len(data) - a) // 4
        disp = data[a:a + 4 * n].view("<i4").astype(np.int64)
        pos = text_va + a + 4 * np.arange(n, dtype=np.int64)
        idx = np.nonzero(pos + 4 + disp == target)[0]
        hits.extend(int(pos[i]) for i in idx)
    print("0x%x is addressed by a displacement at: %s" % (target, " ".join("0x%x" % h for h in sorted(hits)[:12]) or "nothing"))
