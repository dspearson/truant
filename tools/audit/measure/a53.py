#!/usr/bin/env python3
"""a53.py FILE...

Counts, in the segment that truant added to each AArch64 FILE (and, for comparison, in the
rest of its executable segments), the instruction sequences that GNU ld treats as erratum
843419 of the Cortex-A53: an ADRP in the last two words of a 4 KiB page, a load or store
behind it, and a load or store with an unsigned offset from the ADRP's register as the
third or fourth instruction. The predicates are those of binutils (elfnn-aarch64.c).
Prints counts only: the sequences at a dangerous page offset, and the same shape anywhere.
"""
import struct
import sys

MARK = 0x0100544E41555254


def mem_op(insn):
    """(is a load or store, is a pair, is a load), as aarch64_mem_op_p."""
    if insn & 0x0A000000 != 0x08000000:
        return (False, False, False)
    bit = lambda n: (insn >> n) & 1
    if insn & 0x3F000000 == 0x08000000:  # exclusive
        return (True, bit(21) == 1, bit(22) == 1)
    if insn & 0x3B800000 in (0x28000000, 0x28800000, 0x29000000, 0x29800000):
        return (True, True, bit(22) == 1)
    pcrel = insn & 0x3B000000 == 0x18000000
    if (pcrel or insn & 0x3B200C00 in (0x38000000, 0x38000400, 0x38000800, 0x38000C00)
            or insn & 0x3B200C00 == 0x38200800 or insn & 0x3B000000 == 0x39000000):
        if pcrel:
            return (True, False, True)
        opc_v = ((insn >> 22) & 3) | (bit(26) << 2)
        return (True, False, opc_v in (1, 2, 3, 5, 7))
    if insn & 0xBFBF0000 == 0x0C000000 or insn & 0xBFA00000 == 0x0C800000:
        return (True, False, bit(22) == 1)
    if insn & 0xBF9F0000 == 0x0D000000 or insn & 0xBF800000 == 0x0D800000:
        return (True, False, bit(22) == 1)
    return (False, False, False)


def sequence(i1, i2, i3):
    is_mem, pair, load = mem_op(i2)
    return (is_mem and (not pair or not load) and i3 & 0x3B000000 == 0x39000000
            and (i3 >> 5) & 31 == i1 & 31)


def scan(code, va):
    at_risk = shape = adrps = 0
    words = struct.unpack_from("<%dI" % (len(code) // 4), code)
    for i, w in enumerate(words):
        if w & 0x9F000000 != 0x90000000:
            continue
        adrps += 1
        hit = (i + 2 < len(words) and sequence(w, words[i + 1], words[i + 2])) or (
            i + 3 < len(words) and sequence(w, words[i + 1], words[i + 3]))
        if hit:
            shape += 1
            if (va + 4 * i) & 0xFFF in (0xFF8, 0xFFC):
                at_risk += 1
    return adrps, shape, at_risk


for path in sys.argv[1:]:
    d = open(path, "rb").read()
    if d[:4] != b"\x7fELF" or struct.unpack_from("<H", d, 0x12)[0] != 183:
        print("%s: not an AArch64 ELF file" % path)
        continue
    phoff, = struct.unpack_from("<Q", d, 0x20)
    phentsize, phnum = struct.unpack_from("<HH", d, 0x36)
    for i in range(phnum):
        typ, flags, off, va, pa, filesz, memsz, align = struct.unpack_from("<IIQQQQQQ", d, phoff + i * phentsize)
        if typ != 1 or not flags & 1:
            continue
        adrps, shape, at_risk = scan(d[off:off + filesz], va)
        print("%-44s %-8s %9d bytes: %7d ADRP, the shape %6d times, at a dangerous offset %d" % (
            path.split("/")[-1][:44], "ADDED" if pa == MARK else "original", filesz, adrps, shape, at_risk))
