#!/usr/bin/env python3
"""relrsim.py TRUANT WORKDIR FILE...

What would the rewrite do to each FILE if it had been linked with packed relative
relocations (DT_RELR)? Such a file has no R_X86_64_RELATIVE entries: the addends stand in
the relocated words themselves. Each FILE is copied with its relative relocations turned
into that form (the addend written to the word, the entry made R_X86_64_NONE), the copy
is rewritten (it is never run), and every patch that reaches over an address which a
relative relocation names, without beginning there, is reported: an indirect call or
jump to that address would land inside the patch.
"""
import os
import struct
import subprocess
import sys

R_RELATIVE, R_IRELATIVE = 8, 37


def sections(d):
    shoff, = struct.unpack_from("<Q", d, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", d, 0x3A)
    hdrs = []
    for i in range(shnum):
        name, typ, flags, addr, off, size, link, info, align, entsize = struct.unpack_from(
            "<IIQQQQIIQQ", d, shoff + i * shentsize)
        hdrs.append(dict(name=name, type=typ, flags=flags, addr=addr, off=off, size=size))
    if shstrndx < len(hdrs):
        strtab = hdrs[shstrndx]
        for h in hdrs:
            start = strtab["off"] + h["name"]
            h["name"] = d[start:d.index(b"\0", start)].decode("latin-1")
    return hdrs


def loads(d):
    phoff, = struct.unpack_from("<Q", d, 0x20)
    phentsize, phnum = struct.unpack_from("<HH", d, 0x36)
    out = []
    for i in range(phnum):
        typ, flags, off, vaddr, paddr, filesz, memsz, align = struct.unpack_from(
            "<IIQQQQQQ", d, phoff + i * phentsize)
        if typ == 1:
            out.append((vaddr, off, filesz))
    return out


def offset_of(lds, va):
    for vaddr, off, filesz in lds:
        if vaddr <= va < vaddr + filesz:
            return off + (va - vaddr)
    return None


def patches_of(a, b, text):
    out, i = [], 0
    lo, hi = text["addr"], text["addr"] + text["size"]
    ta, tb = a[text["off"]:text["off"] + text["size"]], b[text["off"]:text["off"] + text["size"]]
    while i + 5 <= len(ta):
        if tb[i] == 0xE9 and ta[i:i + 5] != tb[i:i + 5]:
            rel, = struct.unpack_from("<i", tb, i + 1)
            target = lo + i + 5 + rel
            if not lo <= target < hi:
                j = i + 5
                while j < len(ta) and tb[j] == 0x90 and ta[j] != 0x90:
                    j += 1
                out.append((lo + i, lo + j))
                i = j
                continue
        i += 1
    return out


def one(truant, workdir, path):
    d = bytearray(open(path, "rb").read())
    if d[:4] != b"\x7fELF" or d[4] != 2 or d[5] != 1 or struct.unpack_from("<H", d, 0x12)[0] != 62:
        return None
    if struct.unpack_from("<H", d, 0x10)[0] != 3:
        return None  # only position-independent files have relative relocations
    hdrs = sections(d)
    text = next((h for h in hdrs if h["name"] == ".text"), None)
    if text is None:
        return None
    lds = loads(d)
    named = set()
    for h in hdrs:
        if h["type"] != 4:  # SHT_RELA
            continue
        for i in range(h["size"] // 24):
            at = h["off"] + i * 24
            r_offset, r_info, r_addend = struct.unpack_from("<QQq", d, at)
            if r_info & 0xFFFFFFFF not in (R_RELATIVE, R_IRELATIVE):
                continue
            if r_info & 0xFFFFFFFF == R_RELATIVE:
                where = offset_of(lds, r_offset)
                if where is not None:
                    struct.pack_into("<q", d, where, r_addend)
                struct.pack_into("<Q", d, at + 8, 0)
            if text["addr"] <= r_addend < text["addr"] + text["size"]:
                named.add(r_addend)
    base = os.path.basename(path)
    sim = os.path.join(workdir, base + ".sim")
    out = os.path.join(workdir, base + ".out")
    open(sim, "wb").write(d)
    r = subprocess.run([truant, sim, "-o", out], capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        return "REFUSED %s: %s" % (path, r.stderr.strip().splitlines()[-1][:160] if r.stderr.strip() else "")
    b = open(out, "rb").read()
    patches = patches_of(bytes(d), b, text)
    over = []
    starts = sorted(named)
    import bisect
    for start, end in patches:
        k = bisect.bisect_right(starts, start)
        while k < len(starts) and starts[k] < end:
            over.append((start, end, starts[k]))
            k += 1
    line = "%-40s named=%-6d patches=%-7d over=%d" % (base, len(named), len(patches), len(over))
    for start, end, seed in over[:6]:
        line += "\n    patch 0x%x..0x%x reaches over 0x%x" % (start, end, seed)
    os.unlink(sim)
    os.unlink(out)
    return line


def main():
    truant, workdir = sys.argv[1], sys.argv[2]
    total = 0
    for path in sys.argv[3:]:
        try:
            line = one(truant, workdir, path)
        except Exception as e:  # a file this script cannot read is not a finding
            line = "SCRIPT %s: %r" % (path, e)
        if line:
            print(line, flush=True)


main()
