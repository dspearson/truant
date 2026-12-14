#!/usr/bin/env python3
"""sdt.py TRUANT WORKDIR FILE-OR-DIRECTORY...

Tracing probes (SDT/USDT, the notes of the section .note.stapsdt) against the patches of
a rewrite. A probe is a NOP at an address that the note names; a tracer (perf, bpftrace,
SystemTap) puts a breakpoint over it when somebody traces the program. Every x86-64 ELF
file with such notes is rewritten (never run), and each probe is put in one of three
classes:

  untouched  the NOP is where it was
  start      a patch begins at the NOP: the breakpoint goes over the first byte of the
             jump, which the kernel can step over
  inside     the NOP lies 1..4 bytes behind the start of a patch, i.e. in the address
             part of the jump: a breakpoint written there changes where the jump goes
"""
import os
import struct
import subprocess
import sys


def sections(d):
    shoff, = struct.unpack_from("<Q", d, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", d, 0x3A)
    if shoff == 0 or shoff + shnum * shentsize > len(d):
        return []
    hdrs = []
    for i in range(shnum):
        name, typ, flags, addr, off, size, link, info, align, entsize = struct.unpack_from(
            "<IIQQQQIIQQ", d, shoff + i * shentsize)
        hdrs.append(dict(name=name, type=typ, flags=flags, addr=addr, off=off, size=size))
    if shstrndx < len(hdrs):
        strtab = hdrs[shstrndx]
        for h in hdrs:
            start = strtab["off"] + h["name"]
            end = d.find(b"\0", start)
            h["name"] = d[start:end].decode("latin-1") if end >= 0 else ""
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


def probes(d, hdrs):
    note = next((h for h in hdrs if h["name"] == ".note.stapsdt"), None)
    if note is None:
        return None
    base = next((h["addr"] for h in hdrs if h["name"] == ".stapsdt.base"), None)
    out, at, end = [], note["off"], note["off"] + note["size"]
    while at + 12 <= end:
        namesz, descsz, typ = struct.unpack_from("<III", d, at)
        name = d[at + 12:at + 12 + namesz]
        desc_at = at + 12 + ((namesz + 3) & ~3)
        if typ == 3 and name.startswith(b"stapsdt") and descsz >= 24:
            pc, note_base, semaphore = struct.unpack_from("<QQQ", d, desc_at)
            if base is not None and note_base:
                pc += base - note_base
            strings = d[desc_at + 24:desc_at + descsz].split(b"\0")
            what = b":".join(strings[:2]).decode("latin-1")
            out.append((pc, what))
        at = desc_at + ((descsz + 3) & ~3)
    return out


def is_x86_64_elf(d):
    return (len(d) > 0x40 and d[:4] == b"\x7fELF" and d[4] == 2 and d[5] == 1
            and struct.unpack_from("<H", d, 0x12)[0] == 62)


def one(truant, workdir, path, totals):
    try:
        d = open(path, "rb").read()
    except OSError:
        return
    if not is_x86_64_elf(d):
        return
    hdrs = sections(d)
    found = probes(d, hdrs)
    if not found:
        return
    out = os.path.join(workdir, "sdt.out")
    r = subprocess.run([truant, path, "-o", out], capture_output=True, text=True, timeout=900)
    if r.returncode != 0:
        last = r.stderr.strip().splitlines()[-1][:140] if r.stderr.strip() else ""
        print("REFUSED %s: %s" % (path, last))
        totals["refused"] += 1
        return
    b = open(out, "rb").read()
    lds = loads(d)
    # Where the rewrite put its code: every loadable segment the input does not have.
    before = {(v, o) for v, o, _ in lds}
    added = [(v, v + s) for v, o, s in loads(b) if (v, o) not in before]

    def patch_starts_at(off, va):
        if off + 5 > len(b) or b[off] != 0xE9 or d[off:off + 5] == b[off:off + 5]:
            return False
        rel, = struct.unpack_from("<i", b, off + 1)
        target = va + 5 + rel
        return any(lo <= target < hi for lo, hi in added)

    counts = dict(untouched=0, start=0, inside=0, unmapped=0, notnop=0)
    bad = []
    for pc, what in found:
        off = offset_of(lds, pc)
        if off is None:
            counts["unmapped"] += 1
            continue
        if d[off] != 0x90:
            counts["notnop"] += 1
        if patch_starts_at(off, pc):
            counts["start"] += 1
        elif any(off - k >= 0 and patch_starts_at(off - k, pc - k) for k in (1, 2, 3, 4)):
            counts["inside"] += 1
            bad.append((pc, what))
        else:
            counts["untouched"] += 1
    for k, v in counts.items():
        totals[k] += v
    totals["files"] += 1
    totals["probes"] += len(found)
    line = "%-52s probes=%-5d untouched=%-5d start=%-4d inside=%d" % (
        os.path.basename(path)[:52], len(found), counts["untouched"], counts["start"], counts["inside"])
    if counts["unmapped"] or counts["notnop"]:
        line += "  (unmapped=%d, no NOP there=%d)" % (counts["unmapped"], counts["notnop"])
    for pc, what in bad[:4]:
        line += "\n    0x%x %s" % (pc, what)
    print(line, flush=True)
    os.unlink(out)


def main():
    truant, workdir = sys.argv[1], sys.argv[2]
    totals = dict(files=0, probes=0, untouched=0, start=0, inside=0, unmapped=0, notnop=0, refused=0)
    seen = set()
    for root in sys.argv[3:]:
        if os.path.isfile(root):
            walk = [(os.path.dirname(root), [], [os.path.basename(root)])]
        else:
            walk = os.walk(root)
        for dirpath, _, names in walk:
            for name in sorted(names):
                path = os.path.join(dirpath, name)
                if os.path.islink(path) or not os.path.isfile(path):
                    continue
                st = os.stat(path)
                if (st.st_dev, st.st_ino) in seen:
                    continue
                seen.add((st.st_dev, st.st_ino))
                one(truant, workdir, path, totals)
    print("TOTAL " + " ".join("%s=%d" % kv for kv in totals.items()))


main()
