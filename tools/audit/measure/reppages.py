#!/usr/bin/env python3
"""reppages.py DIRECTORY...

Which ELF files (x86-64 and AArch64) have a whole page in an executable segment that one
piece of at most 256 bytes fills by being repeated: the byte-level half of truant's rule
for tables of trampolines (src/replicated.rs). Prints each file with its pages and the
piece, so that truant can be run on exactly these files.
"""
import os
import struct
import sys

PAGE = 4096
LONGEST = 256


def exec_segments(d):
    phoff, = struct.unpack_from("<Q", d, 0x20)
    phentsize, phnum = struct.unpack_from("<HH", d, 0x36)
    for i in range(phnum):
        at = phoff + i * phentsize
        if at + 56 > len(d):
            return
        typ, flags, off, vaddr, paddr, filesz, memsz, align = struct.unpack_from("<IIQQQQQQ", d, at)
        if typ == 1 and flags & 1:
            yield off, vaddr, filesz


def piece_of(page):
    start = page[:2 * LONGEST]
    for piece in range(4, LONGEST + 1):
        if start[piece:] == start[:len(start) - piece]:
            compared = PAGE - 2 * piece
            if page[piece:piece + compared] == page[:compared]:
                return piece
            return None
    return None


def main():
    seen = set()
    files = pages = 0
    for root in sys.argv[1:]:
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
                        if head[:4] != b"\x7fELF" or head[4] != 2 or head[5] != 1:
                            continue
                        machine, = struct.unpack_from("<H", head, 18)
                        if machine not in (62, 183):
                            continue
                        d = head + f.read()
                except OSError:
                    continue
                files += 1
                found = []
                for off, vaddr, size in exec_segments(d):
                    at = (PAGE - vaddr % PAGE) % PAGE
                    while at + PAGE <= size and off + at + PAGE <= len(d):
                        page = d[off + at:off + at + PAGE]
                        piece = piece_of(page)
                        if piece is not None:
                            found.append((vaddr + at, piece, page[:piece]))
                        at += PAGE
                if found:
                    pages += len(found)
                    kinds = {}
                    for va, piece, unit in found:
                        kinds.setdefault((piece, bytes(unit)), []).append(va)
                    for (piece, unit), vas in kinds.items():
                        print("%s\t%d page(s) from 0x%x\tpiece %d\t%s" % (
                            path, len(vas), vas[0], piece, unit[:48].hex()), flush=True)
    print("TOTAL files=%d pages=%d" % (files, pages))


main()
