#!/usr/bin/env python3
"""Hook every executed function of a binary (one at a time) with a no-op pre-hook and
compare behaviour against the original.  Usage: sweep.py <binary> <exec_funcs.txt> <cmdline-args...>
Environment: TRUANT_BIN (the rewriter), HOOK_MODE (pre, post or return), MODES (nocov,cov),
SWEEP_WORK (where the hooked programs go; default ./sweep-runs). Run it inside capped.sh."""
import os, sys, subprocess, hashlib, shutil, tempfile
from concurrent.futures import ThreadPoolExecutor

TRUANT = os.environ["TRUANT_BIN"]
WORK = os.environ.get("SWEEP_WORK", os.path.join(os.getcwd(), "sweep-runs"))
binary = os.path.abspath(sys.argv[1])
funcs = [l.split(None, 1) for l in open(sys.argv[2]).read().splitlines() if l.strip()]
args = sys.argv[3:]
MODES = os.environ.get("MODES", "nocov,cov").split(",")
HOOK_MODE = os.environ.get("HOOK_MODE", "pre")
WORK = WORK + ("" if HOOK_MODE == "pre" else "-" + HOOK_MODE)
os.makedirs(WORK, exist_ok=True)


def run(path, cwd):
    try:
        p = subprocess.run([path] + args, cwd=cwd, capture_output=True, timeout=20, stdin=subprocess.DEVNULL)
        return p.returncode, hashlib.md5(p.stdout + b"|" + p.stderr).hexdigest()
    except subprocess.TimeoutExpired:
        return "timeout", ""


name = os.path.basename(binary)
ref_dir = f"{WORK}/ref"
os.makedirs(ref_dir, exist_ok=True)
shutil.copy(binary, f"{ref_dir}/{name}")
REF = run(f"./{name}", ref_dir)
print("reference:", REF)


def job(item):
    idx, (addr, fname) = item
    results = []
    for mode in MODES:
        d = f"{WORK}/j{idx}_{mode}"
        os.makedirs(d, exist_ok=True)
        toml = f"{d}/h.toml"
        with open(toml, "w") as f:
            f.write(f'[[hook]]\ntarget = "0x{addr}"\nmode = "{HOOK_MODE}"\nshellcode = [0xC3]\n')
        out = f"{d}/{name}"
        flags = ["--no-coverage"] if mode == "nocov" else ["--no-forkserver"]
        p = subprocess.run([TRUANT, binary, "-o", out, "--hooks", toml] + flags, capture_output=True, timeout=120)
        if p.returncode != 0 or not os.path.exists(out):
            err = p.stderr.decode("latin1").replace("\x1b", "")
            last = [l for l in err.splitlines() if "Error" in l or "Caused" in l or l.strip().startswith(("0:", "1:", "2:"))][-2:]
            results.append((mode, "REWRITE-FAIL", " / ".join(x.strip() for x in last)))
        else:
            r = run(f"./{name}", d)
            if r != REF:
                results.append((mode, "MISMATCH", str(r)))
        shutil.rmtree(d, ignore_errors=True)
    return (addr, fname, results)


bad = 0
with ThreadPoolExecutor(max_workers=6) as ex:
    for addr, fname, results in ex.map(job, list(enumerate(funcs))):
        for mode, kind, info in results:
            bad += 1
            print(f"{kind:13s} {mode:5s} 0x{addr} {fname[:70]}  {info[:120]}")
print(f"done: {len(funcs)} functions x {len(MODES)} modes, {bad} problems")
