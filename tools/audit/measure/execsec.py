#!/usr/bin/env python3
"""usage: execsec.py FILE...   Lists, for each ELF64 file, executable sections other than the usual ones."""
import struct, sys
USUAL = {".text", ".init", ".fini", ".plt", ".plt.got", ".plt.sec", ".iplt"}
def sections(path):
    with open(path, "rb") as f:
        h = f.read(64)
        if len(h) < 64 or h[:4] != b"\x7fELF" or h[4] != 2 or h[5] != 1:
            return None
        shoff, = struct.unpack_from("<Q", h, 0x28)
        shentsize, shnum, shstrndx = struct.unpack_from("<HHH", h, 0x3A)
        if shoff == 0 or shentsize != 64 or shnum == 0 or shstrndx >= shnum:
            return []
        f.seek(shoff); raw = f.read(64 * shnum)
        if len(raw) < 64 * shnum:
            return []
        hdrs = [struct.unpack_from("<IIQQQQIIQQ", raw, 64 * i) for i in range(shnum)]
        so, ss = hdrs[shstrndx][4], hdrs[shstrndx][5]
        f.seek(so); names = f.read(ss)
        out = []
        for name, typ, flags, addr, off, size, *_ in hdrs:
            if flags & 4 and typ == 1 and size:  # SHF_EXECINSTR, SHT_PROGBITS
                end = names.find(b"\0", name)
                out.append((names[name:end].decode(errors="replace"), size))
        return out
total = files = odd = 0
for path in sys.argv[1:]:
    try:
        secs = sections(path)
    except OSError:
        continue
    if secs is None:
        continue
    files += 1
    text = sum(s for n, s in secs if n == ".text")
    other = [(n, s) for n, s in secs if n not in USUAL]
    if other:
        odd += 1
        o = sum(s for _, s in other)
        print(f"{o:>11} of {o + text:>11} bytes ({100 * o // max(1, o + text):>3}%) outside .text  {path}  " + " ".join(f"{n}={s}" for n, s in other[:6]))
print(f"{files} ELF64 files, {odd} with executable sections beyond .text/.init/.fini/.plt*", file=sys.stderr)
