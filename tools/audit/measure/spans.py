#!/usr/bin/env python3
"""spans.py SYMBOLS_FROM INPUT OUTPUT

Lists the patches of OUTPUT (stretches of .text that differ from INPUT) that reach over
the start of a function without beginning there. The function starts are taken from the
symbol table of SYMBOLS_FROM, a twin of INPUT that was not stripped.
"""
import struct
import sys


def sections(d):
    shoff, = struct.unpack_from("<Q", d, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", d, 0x3A)
    hdrs = []
    for i in range(shnum):
        name, typ, flags, addr, off, size, link, info, align, entsize = struct.unpack_from(
            "<IIQQQQIIQQ", d, shoff + i * shentsize)
        hdrs.append(dict(name=name, type=typ, addr=addr, off=off, size=size, link=link,
                         entsize=entsize))
    strtab = hdrs[shstrndx]
    for h in hdrs:
        start = strtab["off"] + h["name"]
        h["name"] = d[start:d.index(b"\0", start)].decode()
    return hdrs


def functions(d):
    hdrs = sections(d)
    out = {}
    for h in hdrs:
        if h["type"] != 2:  # SHT_SYMTAB
            continue
        strs = hdrs[h["link"]]
        for i in range(h["size"] // 24):
            name, info, other, shndx, value, size = struct.unpack_from(
                "<IBBHQQ", d, h["off"] + i * 24)
            if info & 0xF == 2 and shndx != 0:
                start = strs["off"] + name
                out[value] = d[start:d.index(b"\0", start)].decode()
    return out


def main():
    twin, inp, outp = (open(p, "rb").read() for p in sys.argv[1:4])
    funcs = functions(twin)
    text = next(h for h in sections(inp) if h["name"] == ".text")
    a, b = inp[text["off"]:text["off"] + text["size"]], outp[text["off"]:text["off"] + text["size"]]
    patches, i = [], 0
    while i < len(a):
        if a[i] != b[i]:
            j = i
            # A patch is a 5-byte jump and its padding; bytes that happen to be equal
            # inside it do not end it.
            while j < len(a) and (a[j] != b[j] or (j + 1 < len(a) and a[j + 1] != b[j + 1])):
                j += 1
            patches.append((text["addr"] + i, text["addr"] + j))
            i = j
        else:
            i += 1
    bad = 0
    for start, end in patches:
        for f in sorted(funcs):
            if start < f < end:
                bad += 1
                print("patch 0x%x..0x%x reaches over the start of %s at 0x%x" % (start, end, funcs[f], f))
    print("%d patches, %d functions, %d patches over a function start" % (len(patches), len(funcs), bad))


main()
