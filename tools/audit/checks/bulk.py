#!/usr/bin/env python3
"""Rewrite many system binaries with coverage and compare `--version`/`--help` behaviour.
Usage: bulk.py <truant> [limit]
Environment: BULK_OUT (where the rewritten programs go; default ./bulk-out), BULK_BIN (the
directory whose programs are taken; default /usr/bin).

One line for every program that is not as it should be (REWRITE-FAIL, MISMATCH), and a
line of counts at the end. A program that does not print the same every time is counted
as UNSTABLE and has no line: `groff --version` starts two programs that print at once, and
their lines come in either order. Where a rewritten program prints something else than
the original did, both are run nine times more, and what each prints most of the time is
what is compared."""
import glob, os, subprocess, sys, struct
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

T = os.path.abspath(sys.argv[1])
LIMIT = int(sys.argv[2]) if len(sys.argv) > 2 else 200
OUT = os.environ.get("BULK_OUT", os.path.join(os.getcwd(), "bulk-out"))
BIN = os.environ.get("BULK_BIN", "/usr/bin")
# How often the two are run again when they differ.
AGAIN = 9
os.makedirs(OUT, exist_ok=True)

def is_x64_elf(p):
    try:
        with open(p, "rb") as f:
            h = f.read(20)
        return h[:4] == b"\x7fELF" and h[4] == 2 and struct.unpack("<H", h[18:20])[0] == 62
    except OSError:
        return False

def run(path, args):
    try:
        r = subprocess.run([path] + args, capture_output=True, timeout=10, stdin=subprocess.DEVNULL, env={"LC_ALL": "C", "PATH": os.environ["PATH"]})
        return r.returncode, r.stdout, r.stderr
    except subprocess.TimeoutExpired:
        return "timeout", b"", b""

cands = [p for p in sorted(glob.glob(os.path.join(BIN, "*"))) if os.path.isfile(p) and not os.path.islink(p) and os.access(p, os.X_OK) and is_x64_elf(p)]
seen_sizes, picked = set(), []
for p in cands:
    sz = os.path.getsize(p)
    if sz in seen_sizes or sz > 40_000_000:
        continue
    seen_sizes.add(sz); picked.append(p)
picked = picked[:LIMIT]

def job(p):
    name = os.path.basename(p)
    out = f"{OUT}/{name}"
    for args in (["--version"], ["--help"]):
        want = run(p, args)
        if want[0] == "timeout":
            continue
        break
    else:
        return (name, "SKIP", "original times out")
    r = subprocess.run([T, p, "-o", out, "--no-forkserver"], capture_output=True, timeout=300)
    if r.returncode != 0:
        msg = r.stderr.decode("latin1").replace("\x1b", "").strip().splitlines()
        return (name, "REWRITE-FAIL", " | ".join(msg[-2:])[:150])
    got = run(out, args)
    # argv[0] appears in some usage messages; compare after normalising it
    norm = lambda b, n: b.replace(out.encode(), p.encode()).replace(n.encode(), b"X")
    said = lambda r: (r[0], norm(r[1], name))
    if said(got) == said(want):
        return (name, "OK", "")
    # Not the same: a difference that the rewrite made, or a program that does not print
    # the same every time. What each of the two does most of the time tells.
    usual = Counter(said(run(p, args)) for _ in range(AGAIN)).most_common(1)[0][0]
    rewritten = Counter(said(run(out, args)) for _ in range(AGAIN)).most_common(1)[0][0]
    if usual != rewritten:
        return (name, "MISMATCH", f"rc {usual[0]} -> {rewritten[0]}")
    return (name, "UNSTABLE", "")

with ThreadPoolExecutor(max_workers=6) as ex:
    results = list(ex.map(job, picked))
c = Counter(r[1] for r in results)
for name, kind, info in results:
    if kind not in ("OK", "SKIP", "UNSTABLE"):
        print(f"{kind:13s} {name}: {info}")
print(f"{len(results)} binaries: {dict(c)}")
