#!/usr/bin/env python3
"""overlay.py DIR...

Lists the 64-bit ELF programs and libraries under each DIR that have bytes behind
everything their headers describe (the ELF header, both tables, every section with
contents and every segment): data that was appended to the file.
"""
import os
import struct
import sys

total = with_overlay = 0
for top in sys.argv[1:]:
    for dirpath, dirnames, filenames in os.walk(top):
        for name in filenames:
            p = os.path.join(dirpath, name)
            try:
                if os.path.islink(p) or not os.path.isfile(p):
                    continue
                size = os.path.getsize(p)
                with open(p, "rb") as f:
                    head = f.read(64)
                    if len(head) < 64 or head[:4] != b"\x7fELF" or head[4] != 2 or head[5] != 1:
                        continue
                    e_type, = struct.unpack_from("<H", head, 0x10)
                    if e_type not in (2, 3):
                        continue
                    phoff, shoff = struct.unpack_from("<QQ", head, 0x20)
                    phentsize, phnum, shentsize, shnum = struct.unpack_from("<HHHH", head, 0x36)
                    end = max(64, phoff + phentsize * phnum, shoff + shentsize * shnum if shoff else 0)
                    f.seek(phoff)
                    table = f.read(phentsize * phnum)
                    for i in range(len(table) // 56):
                        off, = struct.unpack_from("<Q", table, i * 56 + 8)
                        filesz, = struct.unpack_from("<Q", table, i * 56 + 32)
                        end = max(end, off + filesz)
                    if shoff:
                        f.seek(shoff)
                        table = f.read(shentsize * shnum)
                        for i in range(len(table) // 64):
                            typ, = struct.unpack_from("<I", table, i * 64 + 4)
                            off, sz = struct.unpack_from("<QQ", table, i * 64 + 24)
                            if typ != 8:
                                end = max(end, off + sz)
            except (OSError, struct.error):
                continue
            total += 1
            if end < size:
                with_overlay += 1
                print("%10d bytes appended  (file %d)  shoff=%s  %s" % (size - end, size, "none" if not shoff else shoff, p))
print("%d ELF files, %d with appended data" % (total, with_overlay))
