#!/usr/bin/env python3
"""cpshape.py DIRECTORY...

Which x86-64 ELF files hold code of the shape that the rewrite takes for the cancellable
system call of a C library (flag load through %rdi, test, conditional branch, register and
stack moves, syscall, ret)? An approximation on bytes of x86_blocks::cancellable_syscalls,
to see that nothing but C libraries has it."""
import os
import re
import struct
import sys

MOVE = rb"(?:[\x48\x49\x4c\x4d][\x89\x8b][\xc0-\xff]|[\x48\x4c][\x89\x8b][\x44\x4c\x54\x5c\x64\x6c\x74\x7c]\x24.)"
SHAPE = re.compile(
    rb"\x8b\x07"                                  # mov (%rdi),%eax
    rb"(?:\x85\xc0|\xa8.|\xf6\x07.|\xa9....)"     # test %eax,%eax | test $i8,%al | testb $i8,(%rdi) | test $i32,%eax
    rb"(?:[\x70-\x7f].|\x0f[\x80-\x8f]....)"      # jcc
    + MOVE + rb"{1,16}"
    rb"\x0f\x05\xc3", re.S)

files = hits = 0
seen = set()
for root in sys.argv[1:]:
    for dirpath, _, names in os.walk(root):
        for name in names:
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
                    if head[:4] != b"\x7fELF" or head[4] != 2 or struct.unpack_from("<H", head, 18)[0] != 62:
                        continue
                    d = head + f.read()
            except OSError:
                continue
            files += 1
            n = len(SHAPE.findall(d))
            if n:
                hits += 1
                print("%d  %s" % (n, path))
print("TOTAL x86-64 ELF files=%d with the shape=%d" % (files, hits))
