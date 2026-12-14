#!/usr/bin/env python3
"""ud2runs.py FILE...: the long runs of `ud2` (0f 0b) in a file, as file offsets, and what
lies between two of them when they are near each other."""
import re, sys
for path in sys.argv[1:]:
    data = open(path, 'rb').read()
    runs = [(m.start(), m.end()) for m in re.finditer(rb'(?:\x0f\x0b){256,}', data)]
    print('%s: %d run(s) of 512 bytes or more' % (path, len(runs)))
    for (a, b), nxt in zip(runs, runs[1:] + [None]):
        line = '  %#x..%#x (%d bytes)' % (a, b, b - a)
        if nxt and nxt[0] - b < (1 << 16):
            line += ', then %d bytes of something else: %s ...' % (nxt[0] - b, data[b:b + 24].hex())
        print(line)
