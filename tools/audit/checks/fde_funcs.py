#!/usr/bin/env python3
"""List function starts of an ELF from its .eh_frame (FDE pc ranges inside .text).
Usage: fde_funcs.py <binary> [max]   -> lines "hexaddr fde_<n>" (evenly sampled when max is given)"""
import re, subprocess, sys

binary = sys.argv[1]
limit = int(sys.argv[2]) if len(sys.argv) > 2 else 0
sections = subprocess.run(["readelf", "-SW", binary], capture_output=True, text=True).stdout
text = None
for line in sections.splitlines():
    m = re.search(r"\]\s+\.text\s+PROGBITS\s+([0-9a-f]+)\s+[0-9a-f]+\s+([0-9a-f]+)", line)
    if m:
        text = (int(m.group(1), 16), int(m.group(1), 16) + int(m.group(2), 16))
assert text, "no .text"
frames = subprocess.run(["readelf", "-wF", binary], capture_output=True, text=True).stdout
starts = sorted({int(m.group(1), 16) for m in re.finditer(r"FDE .*pc=([0-9a-f]+)\.\.", frames)})
starts = [s for s in starts if text[0] <= s < text[1]]
if limit and len(starts) > limit:
    step = len(starts) / limit
    starts = [starts[int(i * step)] for i in range(limit)]
for i, s in enumerate(starts):
    print(f"{s:x} fde_{i}")
