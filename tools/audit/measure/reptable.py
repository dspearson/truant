#!/usr/bin/env python3
"""reptable.py FILE...

Runs of one short byte sequence that is repeated many times in the executable part of an
ELF file: tables of trampolines (libffi maps the page with its table again at other
addresses, so what is in it has to work wherever it lies). Prints file offset, address,
period, number of repeats, the first period in hex, and whether the run begins on a page
boundary and fills whole pages.
"""
import struct
import sys


def exec_segments(d):
    phoff, = struct.unpack_from("<Q", d, 0x20)
    phentsize, phnum = struct.unpack_from("<HH", d, 0x36)
    for i in range(phnum):
        typ, flags, off, vaddr, paddr, filesz, memsz, align = struct.unpack_from(
            "<IIQQQQQQ", d, phoff + i * phentsize)
        if typ == 1 and flags & 1:
            yield off, vaddr, filesz


def runs(d, off, vaddr, size, min_repeats=16):
    end = off + size
    for period in (8, 12, 16, 20, 24, 32, 40, 48, 56, 64):
        at = off
        while at + period * min_repeats <= end:
            unit = d[at:at + period]
            if len(set(unit)) < 4:
                at += period
                continue
            n = 1
            while d[at + n * period:at + (n + 1) * period] == unit:
                n += 1
            if n >= min_repeats:
                # Is it really this period, not a multiple of a shorter one?
                shorter = any(unit == unit[:q] * (period // q) for q in (1, 2, 4, 8, 16, 20) if q < period and period % q == 0)
                if not shorter:
                    yield at, vaddr + (at - off), period, n, unit
                at += n * period
            else:
                at += 4
    return


for path in sys.argv[1:]:
    try:
        d = open(path, "rb").read()
    except OSError as e:
        print(path, e)
        continue
    if d[:4] != b"\x7fELF" or d[4] != 2:
        continue
    found = False
    for off, vaddr, size in exec_segments(d):
        for at, va, period, n, unit in runs(d, off, vaddr, size):
            found = True
            whole = (va % 4096 == 0) and (period * n) % 4096 < period
            print("%s: offset 0x%x va 0x%x period %d x %d = %d bytes%s\n    %s" % (
                path, at, va, period, n, period * n,
                "  PAGE-ALIGNED, WHOLE PAGES" if whole else "", unit.hex()))
    if not found:
        print("%s: no repeated run" % path)
