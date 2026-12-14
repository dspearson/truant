#!/usr/bin/env python3
"""usage: peak.py command...   Runs the command and prints its peak resident memory, CPU and wall time."""
import resource, subprocess, sys, time
t = time.time()
r = subprocess.run(sys.argv[1:], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
u = resource.getrusage(resource.RUSAGE_CHILDREN)
tail = r.stderr.decode(errors="replace").strip().splitlines()[-1:] or [""]
print(f"exit={r.returncode} peak={u.ru_maxrss // 1024} MiB user={u.ru_utime:.1f}s sys={u.ru_stime:.1f}s wall={time.time() - t:.1f}s | {tail[0][:150]}")
