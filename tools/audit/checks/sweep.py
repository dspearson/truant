#!/usr/bin/env python3
"""Hook every listed function of a binary (one at a time) with a no-op hook and compare
behaviour against the original.  Usage: sweep.py <binary> <funcs.txt> <cmdline-args...>
The binary is an ELF file for x86-64, 32-bit x86 or AArch64: the handler of the hook is
the one instruction that returns on its processor.
Environment: TRUANT_BIN (the rewriter), HOOK_MODE (pre, post or return), MODES (nocov,cov),
SWEEP_WORK (where the hooked programs go; default ./sweep-runs), SWEEP_TIMEOUT (the seconds
one rewrite may take; default 120), SWEEP_RUN_TIMEOUT (the seconds one run of the program
may take; default 20). Run it inside capped.sh.

One line for every hook that is not as it should be: MISMATCH (the hooked program does
something else), REWRITE-FAIL (the rewriter refused the hook and said why: status 1) and
REWRITER-DIED (it ended in another way, or did not end: that is a defect whatever the
hook). The last line begins with `done:`; a sweep whose output ends otherwise did not get
through its functions."""
import os, sys, subprocess, hashlib, shutil, tempfile
from concurrent.futures import ThreadPoolExecutor

TRUANT = os.environ["TRUANT_BIN"]
WORK = os.environ.get("SWEEP_WORK", os.path.join(os.getcwd(), "sweep-runs"))
binary = os.path.abspath(sys.argv[1])
# The handler of the hook is one instruction, a return, for the processor that the
# program is for: the machine of its ELF header (x86-64, 32-bit x86, AArch64).
with open(binary, "rb") as f:
    machine = int.from_bytes(f.read(20)[18:20], "little")
RETURN = {62: "[0xC3]", 3: "[0xC3]", 183: "[0xC0, 0x03, 0x5F, 0xD6]"}.get(machine)
if RETURN is None:
    sys.exit(f"{binary} is no ELF file for x86 or AArch64: there is no handler for its hooks")
funcs = [l.split(None, 1) for l in open(sys.argv[2]).read().splitlines() if l.strip()]
args = sys.argv[3:]
MODES = os.environ.get("MODES", "nocov,cov").split(",")
HOOK_MODE = os.environ.get("HOOK_MODE", "pre")
TIMEOUT = float(os.environ.get("SWEEP_TIMEOUT", "120"))
RUN_TIMEOUT = float(os.environ.get("SWEEP_RUN_TIMEOUT", "20"))
WORK = WORK + ("" if HOOK_MODE == "pre" else "-" + HOOK_MODE)
os.makedirs(WORK, exist_ok=True)


def run(path, cwd):
    try:
        p = subprocess.run([path] + args, cwd=cwd, capture_output=True, timeout=RUN_TIMEOUT, stdin=subprocess.DEVNULL)
        return p.returncode, hashlib.md5(p.stdout + b"|" + p.stderr).hexdigest()
    except subprocess.TimeoutExpired:
        return "timeout", ""


name = os.path.basename(binary)
ref_dir = f"{WORK}/ref"
os.makedirs(ref_dir, exist_ok=True)
shutil.copy(binary, f"{ref_dir}/{name}")
REF = run(f"./{name}", ref_dir)
print("reference:", REF)
if REF[0] == "timeout":
    # Every hooked program would be cut off as well, and would count as the same.
    sys.exit(f"the original did not end in {RUN_TIMEOUT:g} s: there is nothing to compare with")


def job(item):
    idx, (addr, fname) = item
    results = []
    for mode in MODES:
        d = f"{WORK}/j{idx}_{mode}"
        os.makedirs(d, exist_ok=True)
        toml = f"{d}/h.toml"
        with open(toml, "w") as f:
            f.write(f'[[hook]]\ntarget = "0x{addr}"\nmode = "{HOOK_MODE}"\nshellcode = {RETURN}\n')
        out = f"{d}/{name}"
        flags = ["--no-coverage"] if mode == "nocov" else ["--no-forkserver"]
        try:
            p = subprocess.run([TRUANT, binary, "-o", out, "--hooks", toml] + flags, capture_output=True, timeout=TIMEOUT)
        except subprocess.TimeoutExpired:
            results.append((mode, "REWRITER-DIED", f"it did not end in {TIMEOUT:g} s"))
            shutil.rmtree(d, ignore_errors=True)
            continue
        err = p.stderr.decode("latin1").replace("\x1b", "")
        if p.returncode == 1:
            # A refusal: status 1, and a reason.
            last = [l for l in err.splitlines() if "Error" in l or "Caused" in l or l.strip().startswith(("0:", "1:", "2:"))][-2:]
            results.append((mode, "REWRITE-FAIL", " / ".join(x.strip() for x in last)))
        elif p.returncode != 0:
            # Anything else is the rewriter going down: what it said when it did (of a
            # panic the line that names the place, and the one behind it).
            said = [l.strip() for l in err.splitlines() if l.strip()]
            at = next((i for i, l in enumerate(said) if "panicked at" in l), max(len(said) - 1, 0))
            results.append((mode, "REWRITER-DIED", f"status {p.returncode}: " + " / ".join(said[at:at + 2])))
        elif not os.path.exists(out):
            results.append((mode, "REWRITER-DIED", "status 0, and no file is written"))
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
            print(f"{kind:13s} {mode:5s} 0x{addr} {fname[:70]}  {info[:200]}")
print(f"done: {len(funcs)} functions x {len(MODES)} modes, {bad} problems")
