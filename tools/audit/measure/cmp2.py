#!/usr/bin/env python3
"""cmp2.py OLD NEW WORKDIR LIMIT DIRECTORY...

Rewrites the first LIMIT ELF files of the directories (sorted by name) with two builds
and says where the outputs are not the same bytes, with what the new build logged about
the things it leaves in place. Outputs go to two fixed names in WORKDIR."""
import os
import subprocess
import sys

old, new, work, limit = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
files = []
for root in sys.argv[5:]:
    for name in sorted(os.listdir(root)):
        p = os.path.join(root, name)
        if os.path.islink(p) or not os.path.isfile(p):
            continue
        with open(p, "rb") as f:
            if f.read(4) == b"\x7fELF":
                files.append(p)
files = files[:limit]
counts = dict(same=0, differs=0, both_refuse=0, exit_differs=0)
for p in files:
    outs, logs, rcs = [], [], []
    for which, tool in (("old", old), ("new", new)):
        out = os.path.join(work, which + ".out")
        r = subprocess.run([tool, p, "-o", out], capture_output=True, text=True, timeout=900)
        rcs.append(r.returncode)
        logs.append(r.stderr)
        outs.append(open(out, "rb").read() if r.returncode == 0 else b"")
    if rcs[0] != rcs[1]:
        counts["exit_differs"] += 1
        print("EXIT-DIFFERS %s/%s %s" % (rcs[0], rcs[1], p))
    elif rcs[0] != 0:
        counts["both_refuse"] += 1
    elif outs[0] == outs[1]:
        counts["same"] += 1
    else:
        counts["differs"] += 1
        why = [l.split("truant::", 1)[-1][:110] for l in logs[1].splitlines()
               if any(k in l for k in ("tracing probe", "cancellable system call", "loader relocates", "restartable sequence"))]
        print("DIFFERS %s | %s" % (p, " ; ".join(why) or "NO REASON LOGGED"))
print("TOTAL files=%d %s" % (len(files), " ".join("%s=%d" % kv for kv in counts.items())))
