#!/usr/bin/env python3
"""changed.py ORIGINAL REWRITTEN OFFSET SIZE: how many bytes of a region (file offset and
size) a rewrite changed, and where the first changes are."""
import sys
a = open(sys.argv[1], 'rb').read()
b = open(sys.argv[2], 'rb').read()
off, size = int(sys.argv[3], 0), int(sys.argv[4], 0)
x, y = a[off:off + size], b[off:off + size]
diff = [i for i in range(min(len(x), len(y))) if x[i] != y[i]]
runs = sum(1 for i, d in enumerate(diff) if i == 0 or d != diff[i - 1] + 1)
print('%d of %d bytes changed in %d place(s); first at %s' % (len(diff), size, runs, ', '.join('%#x' % (off + d) for d in diff[:3]) or '-'))
