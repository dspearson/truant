#!/usr/bin/env python3
"""findbytes.py HEX FILE...   Where a byte sequence occurs in files (offsets), and the 48 bytes from there."""
import sys
needle = bytes.fromhex(sys.argv[1])
for path in sys.argv[2:]:
    d = open(path, "rb").read()
    at = d.find(needle)
    n = 0
    while at >= 0 and n < 8:
        print("%s: offset 0x%x  %s" % (path, at, d[at:at + 48].hex()))
        n += 1
        at = d.find(needle, at + 1)
    if n == 0:
        print("%s: not found" % path)
