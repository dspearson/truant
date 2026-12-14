import sys, struct
for path in sys.argv[1:]:
    d = open(path, 'rb').read()
    shoff, = struct.unpack_from('<Q', d, 0x28)
    shnum, = struct.unpack_from('<H', d, 0x3C)
    for i in range(shnum):
        e = d[shoff + i*64: shoff + (i+1)*64]
        typ, = struct.unpack_from('<I', e, 4)
        if typ == 6:
            off, size = struct.unpack_from('<QQ', e, 24)
            tags = [struct.unpack_from('<q', d, off + k)[0] for k in range(0, size, 16)]
            first = tags.index(0) if 0 in tags else None
            nulls = sum(1 for t in tags if t == 0)
            print(f"{path.split('/')[-1]:16} entries={len(tags):3} first_null={first} nulls={nulls}")
