#!/usr/bin/env python3
"""Rewrite programs that are made at random and compare what they do with the originals.

Every seed gives one C program (switches, loops, calls through pointers, computed gotos,
`setjmp`, a signal, threads; unsigned arithmetic only, every loop bounded, so that what it
prints is defined). The program is built several ways (compiler, optimisation, kind of
link, with and without unwind tables, stripped), each build is rewritten with coverage,
and the original and the rewritten program are run: exit status, stdout and stderr have to
be the same. On x86-64, a build that has its symbols is rewritten a second time, with a
hook in front of every function of the program that takes one (a handler that returns at
once), and has to behave the same again.

Usage: differential.py <truant> [first seed] [number of seeds] [builds per seed]
The output directory is $DIFF_OUT (default ./differential-out); what differs is kept there.
Run it in a scope that caps memory and stops crash records (`tools/audit/capped.sh`).

One line for every build that is not as it should be, and one line of counts at the end:
  MISMATCH      the rewritten program does something else than the original
  REWRITE-FAIL  the program was not rewritten
  GENERATOR     the original itself does not end as a program of this kind should
  SKIP          this compiler does not build the program this way here
  OK, OK-HOOKED counted only
The exit status is 1 when there was a MISMATCH, a REWRITE-FAIL or a GENERATOR line."""
import os, platform, random, re, shutil, subprocess, sys
from collections import Counter

T = os.path.abspath(sys.argv[1])
FIRST = int(sys.argv[2]) if len(sys.argv) > 2 else 1
COUNT = int(sys.argv[3]) if len(sys.argv) > 3 else 20
BUILDS = int(sys.argv[4]) if len(sys.argv) > 4 else 4
OUT = os.environ.get("DIFF_OUT", os.path.join(os.getcwd(), "differential-out"))
os.makedirs(OUT, exist_ok=True)
ENV = {"LC_ALL": "C", "PATH": os.environ["PATH"]}
# What one call of a function may cost, in statements run: a program ends in good time.
BUDGET = 3000
# The handler of the hooks is one instruction of this machine.
HOOKS = platform.machine() in ("x86_64", "AMD64")


class Program:
    """One program, written from the numbers that `rng` gives."""

    def __init__(self, seed):
        self.rng = random.Random(seed)
        self.labels = 0
        self.costs = []  # of the functions written so far
        self.threads = self.rng.random() < 0.3
        self.text = []

    def constant(self):
        r = self.rng
        return r.choice([str(r.randrange(1, 16)), str(r.randrange(1, 1 << 16)),
                         hex(r.randrange(1, 1 << 32)) + "u"])

    def expr(self, depth=0):
        r = self.rng
        if depth > 2 or r.random() < 0.3:
            return r.choice(["a", "b", "v0", "v1", "v2", "v3", "salt", self.constant()])
        x, y = self.expr(depth + 1), self.expr(depth + 1)
        kind = r.randrange(9)
        if kind < 5:
            return f"({x} {r.choice(['+', '-', '*', '^', '&', '|'])} {y})"
        if kind == 5:
            return f"({x} {r.choice(['<<', '>>'])} ({y} & 31))"
        if kind == 6:
            return f"({x} {r.choice(['%', '/'])} {r.randrange(3, 1000)}u)"
        if kind == 7:
            return f"(uint32_t)({x} {r.choice(['<', '>', '==', '!='])} {y})"
        return f"(({x} & 1) ? {y} : {self.expr(depth + 1)})"

    def var(self):
        return self.rng.choice(["v0", "v1", "v2", "v3"])

    def block(self, me, depth, budget):
        """Statements, and what running them costs at most."""
        lines, cost = [], 0
        for _ in range(self.rng.randrange(1, 5)):
            text, c = self.statement(me, depth, budget - cost)
            lines.append(text)
            cost += c
        return "\n".join(lines), cost

    def statement(self, me, depth, budget):
        r = self.rng
        kind = r.randrange(12) if depth < 3 and budget > 20 else 0
        if kind <= 2:
            return f"{self.var()} = {self.expr()};", 1
        if kind == 3:
            one, c1 = self.block(me, depth + 1, budget)
            two, c2 = self.block(me, depth + 1, budget)
            return f"if ({self.expr()} & 1) {{\n{one}\n}} else {{\n{two}\n}}", 1 + max(c1, c2)
        if kind == 4:
            times = r.randrange(1, 7)
            body, c = self.block(me, depth + 1, budget // times)
            i = f"i{depth}"
            stop = f"if ({self.var()} == {self.constant()}) break;" if r.random() < 0.3 else ""
            return (f"for (uint32_t {i} = 0; {i} < {times}; {i}++) {{\n{body}\n"
                    f"{self.var()} += {i};\n{stop}\n}}"), 1 + times * (c + 2)
        if kind in (5, 6):
            cases, worst, n = [], 0, r.randrange(5, 13)
            for k in range(n):
                body, c = self.block(me, depth + 1, budget)
                worst = max(worst, c)
                ending = "break;" if r.random() < 0.7 else "/* falls through */"
                cases.append(f"case {k}:\n{body}\n{ending}")
            # (Cases that fall through run one behind the other.)
            return (f"switch ({self.expr()} % {n}u) {{\n" + "\n".join(cases) +
                    f"\ndefault:\n{self.var()} ^= {self.constant()};\nbreak;\n}}"), 1 + worst * 3
        if kind in (7, 8) and me > 0:
            callee = r.randrange(me)
            if self.costs[callee] < budget:
                return f"{self.var()} = f{callee}({self.expr()}, {self.expr()});", 1 + self.costs[callee]
        if kind == 9 and me > 1:
            worst = max(self.costs[:me])
            if worst < budget:
                return (f"{self.var()} = table{me}[{self.expr()} % {me}u]({self.expr()}, {self.expr()});",
                        1 + worst)
        if kind == 10:
            self.labels += 1
            n, tag = r.randrange(3, 6), self.labels
            arms = "\n".join(f"L{tag}_{k}:\n{self.var()} += {self.constant()};\n"
                             + (f"goto D{tag};" if r.random() < 0.7 else "") for k in range(n))
            names = ", ".join(f"&&L{tag}_{k}" for k in range(n))
            return (f"{{\nstatic void *const to{tag}[] = {{{names}}};\n"
                    f"goto *to{tag}[{self.expr()} % {n}u];\n{arms}\nD{tag}:;\n}}"), n + 2
        if kind == 11:
            return f"{self.var()} ^= leap({self.expr()});", 6
        return f"{self.var()} = {self.expr()};", 1

    def source(self):
        r = self.rng
        n = r.randrange(4, 12)
        out = ["#include <setjmp.h>", "#include <signal.h>", "#include <stdint.h>", "#include <stdio.h>"]
        if self.threads:
            out.append("#include <pthread.h>")
        out.append(f"static volatile uint32_t salt = {r.randrange(1, 1 << 32)}u;")
        out.append("static volatile sig_atomic_t signals;")
        out.append("static void on_signal(int number) { (void)number; signals++; }")
        # A way out of a function that is no return: `leap` comes back through `longjmp`
        # for odd numbers. (Each thread has a buffer of its own.)
        out.append("static __thread jmp_buf back;")
        out.append("__attribute__((noinline)) static void fall(uint32_t x) { if (x & 1) longjmp(back, (int)(x & 6) + 1); }")
        out.append("__attribute__((noinline)) static uint32_t leap(uint32_t x) {\n"
                   "volatile uint32_t kept = x * 3u;\nint how = setjmp(back);\n"
                   "if (how == 0) { fall(x); return kept + 1u; }\nreturn kept ^ (uint32_t)how;\n}")
        for me in range(n):
            if me > 1:
                names = ", ".join(f"f{k}" for k in range(me))
                out.append(f"static uint32_t (*const table{me}[])(uint32_t, uint32_t) = {{{names}}};")
            body, cost = self.block(me, 0, BUDGET)
            self.costs.append(cost + 2)
            keep = "__attribute__((noinline)) " if r.random() < 0.5 else ""
            out.append(f"{keep}static uint32_t f{me}(uint32_t a, uint32_t b) {{\n"
                       f"uint32_t v0 = a ^ salt, v1 = b + {self.constant()}, v2 = a * b, v3 = {self.constant()};\n"
                       f"{body}\nreturn v0 ^ (v1 << 7) ^ (v2 >> 3) ^ v3;\n}}")
        top = n - 1
        if self.threads:
            out.append("static uint32_t results[4];")
            out.append(f"static void *worker(void *slot) {{\nuint32_t k = (uint32_t)(uintptr_t)slot;\n"
                       f"uint32_t sum = 0;\nfor (uint32_t i = 0; i < 8; i++) sum = sum * 31u + f{top}(i + k, sum ^ k);\n"
                       "results[k] = sum;\nreturn 0;\n}")
        out.append("int main(void) {\nuint32_t sum = 0;\nsignal(SIGUSR1, on_signal);")
        out.append(f"for (uint32_t i = 0; i < {r.randrange(8, 40)}; i++) {{\n"
                   f"sum = sum * 33u + f{top}(i, sum);\n"
                   "if ((sum & 7) == 3) raise(SIGUSR1);\n"
                   "if ((i & 3) == 0) printf(\"%u %08x\\n\", i, sum);\n}")
        if self.threads:
            out.append("pthread_t ids[4];\n"
                       "for (uintptr_t k = 0; k < 4; k++) pthread_create(&ids[k], 0, worker, (void *)k);\n"
                       "for (int k = 0; k < 4; k++) pthread_join(ids[k], 0);\n"
                       "for (int k = 0; k < 4; k++) sum = sum * 37u + results[k];")
        out.append("fprintf(stderr, \"signals %d\\n\", (int)signals);\n"
                   "printf(\"sum %08x\\n\", sum);\nreturn (int)(sum & 63);\n}")
        return "\n".join(out) + "\n"


def have(tool):
    return shutil.which(tool) is not None


def builds_of(rng, threads):
    """Ways to build a program: a name and the command line without the files."""
    ways = []
    compilers = [c for c in ("gcc", "clang") if have(c)]
    for compiler in compilers:
        for opt in ("-O0", "-O1", "-O2", "-O3", "-Os"):
            for link in ("-pie", "-no-pie", "-static", "-static-pie"):
                ways.append((compiler, [opt, link]))
    extras = [[], ["-fno-asynchronous-unwind-tables", "-fno-unwind-tables"], ["-fcf-protection=none"],
              ["-s"], ["-fno-asynchronous-unwind-tables", "-fno-unwind-tables", "-s"], ["-fomit-frame-pointer"],
              ["-fno-plt"], ["-fPIC"]]
    chosen = []
    for compiler, flags in rng.sample(ways, min(BUILDS, len(ways))):
        flags = flags + rng.choice(extras)
        if compiler == "gcc" and rng.random() < 0.15:
            flags.append("-flto")
        if "-pie" in flags and "-fPIC" not in flags:
            flags.append("-fPIE")
        if threads:
            flags.append("-pthread")
        chosen.append((compiler, flags))
    if have("musl-gcc") and rng.random() < 0.3:
        flags = [rng.choice(["-O1", "-O2", "-Os"]), "-static"] + (["-pthread"] if threads else [])
        chosen.append(("musl-gcc", flags))
    return chosen


def run(path):
    try:
        r = subprocess.run([path], capture_output=True, timeout=20, stdin=subprocess.DEVNULL, env=ENV)
        return r.returncode, r.stdout, r.stderr
    except subprocess.TimeoutExpired:
        return "timeout", b"", b""


def functions_of(exe):
    """The addresses of the functions that the generator wrote, as the symbols have them."""
    names = subprocess.run(["nm", "--defined-only", exe], capture_output=True, text=True, env=ENV).stdout
    found = []
    for line in names.splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[1] in "tT" and re.fullmatch(r"(f\d+|leap|fall|worker|main)(\..*)?", parts[2]):
            found.append(int(parts[0], 16))
    return sorted(set(found))


def hook_file(path, addresses):
    with open(path, "w") as f:
        for va in addresses:
            f.write(f'[[hook]]\ntarget = "{va:#x}"\nmode = "pre"\nshellcode = [0xC3]\n\n')


def with_hooks(exe, d, want):
    """Rewrites `exe` with coverage and a hook in front of every function that takes one,
    and compares. Returns a verdict and a detail, or None where there is nothing to hook."""
    spec, hooked = os.path.join(d, "hooks.toml"), os.path.join(d, "p.hooked")
    lands = []
    for va in functions_of(exe):
        hook_file(spec, [va])
        dry = subprocess.run([T, exe, "-o", hooked, "--dry-run", "--hooks", spec, "--no-forkserver"],
                             capture_output=True, timeout=300)
        if dry.returncode == 0:
            lands.append(va)
    if not lands:
        return None
    hook_file(spec, lands)
    r = subprocess.run([T, exe, "-o", hooked, "--hooks", spec, "--no-forkserver"], capture_output=True, timeout=300)
    if r.returncode != 0:
        last = r.stderr.decode("latin1").replace("\x1b", "").strip().splitlines()[-1:]
        return "REWRITE-FAIL", f"with {len(lands)} hooks: {' '.join(last)[:150]}"
    got = run(hooked)
    if got != want:
        open(os.path.join(d, "got-hooked.txt"), "wb").write(repr(got).encode())
        return "MISMATCH", f"with {len(lands)} hooks: status {want[0]} -> {got[0]}"
    return "OK", f"{len(lands)} hooks"


def one(seed):
    program = Program(seed)
    source = program.source()
    rng = random.Random(seed * 7919 + 1)
    results = []
    for number, (compiler, flags) in enumerate(builds_of(rng, program.threads)):
        name = f"{seed}-{number}"
        what = f"{compiler} {' '.join(flags)}"
        d = os.path.join(OUT, name)
        os.makedirs(d, exist_ok=True)
        c, exe, cov = (os.path.join(d, f) for f in ("p.c", "p", "p.cov"))
        open(c, "w").write(source)
        built = subprocess.run([compiler, "-w", *flags, "-o", exe, c], capture_output=True, env=ENV)
        if built.returncode != 0:
            results.append((name, "SKIP", f"{what}: does not build"))
            shutil.rmtree(d)
            continue
        want = run(exe)
        if want[0] == "timeout" or (isinstance(want[0], int) and want[0] < 0):
            results.append((name, "GENERATOR", f"{what}: the original ends with {want[0]}"))
            continue
        r = subprocess.run([T, exe, "-o", cov, "--no-forkserver"], capture_output=True, timeout=300)
        if r.returncode != 0:
            last = r.stderr.decode("latin1").replace("\x1b", "").strip().splitlines()[-1:]
            results.append((name, "REWRITE-FAIL", f"{what}: {' '.join(last)[:150]}"))
            continue
        got = run(cov)
        if got != want:
            open(os.path.join(d, "want.txt"), "wb").write(repr(want).encode())
            open(os.path.join(d, "got.txt"), "wb").write(repr(got).encode())
            open(os.path.join(d, "how.txt"), "w").write(what + "\n")
            results.append((name, "MISMATCH", f"{what}: status {want[0]} -> {got[0]}"))
            continue
        hooks = None if "-s" in flags or not HOOKS else with_hooks(exe, d, want)
        if hooks and hooks[0] != "OK":
            open(os.path.join(d, "want.txt"), "wb").write(repr(want).encode())
            open(os.path.join(d, "how.txt"), "w").write(what + "\n")
            results.append((name, hooks[0], f"{what}: {hooks[1]}"))
            continue
        results.append((name, "OK", what))
        if hooks:
            results.append((name, "OK-HOOKED", hooks[1]))
        shutil.rmtree(d)
    return results


if __name__ == "__main__":
    counts = Counter()
    for seed in range(FIRST, FIRST + COUNT):
        for name, verdict, detail in one(seed):
            counts[verdict] += 1
            if not verdict.startswith("OK"):
                print(f"{verdict} {name}: {detail}", flush=True)
    print(" ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    sys.exit(1 if counts["MISMATCH"] or counts["REWRITE-FAIL"] or counts["GENERATOR"] else 0)
