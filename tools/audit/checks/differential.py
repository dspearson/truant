#!/usr/bin/env python3
"""Rewrite programs that are made at random and compare what they do with the originals.

Every seed gives one C program (switches, loops, calls through pointers, computed gotos,
`setjmp`, a signal, threads; unsigned arithmetic only, every loop bounded, so that what it
prints is defined). The program is built several ways (compiler, optimisation, kind of
link, with and without unwind tables, stripped), each build is rewritten with coverage,
and the original and the rewritten program are run: exit status, stdout and stderr have to
be the same. A build that has its symbols is rewritten a second time, with a hook in front
of every function of the program that takes one (a handler that returns at once), and has
to behave the same again.

On Linux the programs are ELF files for the processor of the machine, built with gcc and
clang. On macOS they are Mach-O files built with clang, for Apple's processors and for
x86-64 alike where a program for x86-64 runs (Rosetta); a line that begins with NOTE says
when one of the two does not. With DIFF_PE=1 in the environment, and always on Windows,
they are PE files built with the MinGW compilers, for x86-64 and for 32-bit x86, and
where the system is not Windows they are run under Wine (`wine64`); a line NOTE names the
compilers. DIFF_CC names other compilers than the usual ones, separated as the entries
of PATH are; one that is named by its path is run with its directory in front of the PATH.
A program that Wine did not start ("wine client error") is run again.

Usage: differential.py <truant> [first seed] [number of seeds] [builds per seed]
The output directory is $DIFF_OUT (default ./differential-out); what differs is kept there:
the source, the program and its rewrites, how it was built (how.txt), what the original
did (want.txt) and what a rewrite did (got.txt, got-hooked.txt), the hooks (hooks.toml),
and all that a rewrite that failed said (rewrite.txt; the rewriter runs with
RUST_BACKTRACE=1).
Run it in a scope that caps memory and stops crash records (`tools/audit/capped.sh`).

One line for every build that is not as it should be, and one line of counts at the end:
  MISMATCH      the rewritten program does something else than the original
  REWRITE-FAIL  the program was not rewritten (the rewriter failed, did not end in
                $DIFF_TIMEOUT seconds, 300 unless set, or wrote no file), or the rewriter
                went down in the dry run of a hook (a hook that is only refused is left out)
  GENERATOR     the original itself does not end as a program of this kind should
  SKIP          this compiler does not build the program this way here
  NO-ROOM       counted only: the header of this Mach-O file has no room for the load
                commands that a rewrite adds, and the rewrite says so (a known limit); a
                line NOTE at the end says how often each kind of refusal came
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
# The seconds that one rewrite may take.
LIMIT = float(os.environ.get("DIFF_TIMEOUT", "300"))
SYSTEM = platform.system()
ENV = {"LC_ALL": "C", "PATH": os.environ["PATH"]}
# (On macOS the compiler is found through these two when they are set.)
ENV.update({name: os.environ[name] for name in ("DEVELOPER_DIR", "SDKROOT") if name in os.environ})
if SYSTEM == "Windows":
    # (A program of Windows does not start without the variables of the system.)
    ENV = dict(os.environ, LC_ALL="C")
# Programs for Windows: the only kind there, and elsewhere the kind that is asked for.
PE = SYSTEM == "Windows" or os.environ.get("DIFF_PE") == "1"
# Under Wine a program runs without Wine's own messages and without its debugger, which
# would outlive a program that crashes.
WINE_ENV = dict(ENV, WINEDEBUG="-all", WINEDLLOVERRIDES="winedbg.exe=d")
WINE_ENV.update({name: os.environ[name] for name in ("HOME", "USER", "WINEPREFIX", "XDG_RUNTIME_DIR")
                 if name in os.environ})
# What one call of a function may cost, in statements run: a program ends in good time.
BUDGET = 3000
# The processor of this machine, by one name on every system.
MACHINE = {"AMD64": "x86_64", "arm64": "aarch64"}.get(platform.machine(), platform.machine())
# The handler of the hooks is one instruction, a return, for each kind of processor.
RETURNS = {"x86_64": "[0xC3]", "x86": "[0xC3]", "aarch64": "[0xC0, 0x03, 0x5F, 0xD6]"}


class Program:
    """One program, written from the numbers that `rng` gives."""

    def __init__(self, seed, windows=False):
        self.rng = random.Random(seed)
        self.windows = windows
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
        # (Windows has few signals, and puts the default back in the place of a handler
        # before it calls it.)
        self.signal = "SIGTERM" if self.windows else "SIGUSR1"
        again = "signal(number, on_signal);" if self.windows else "(void)number;"
        out.append(f"static void on_signal(int number) {{ {again} signals++; }}")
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
        out.append(f"int main(void) {{\nuint32_t sum = 0;\nsignal({self.signal}, on_signal);")
        out.append(f"for (uint32_t i = 0; i < {r.randrange(8, 40)}; i++) {{\n"
                   f"sum = sum * 33u + f{top}(i, sum);\n"
                   f"if ((sum & 7) == 3) raise({self.signal});\n"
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


def compile_with(compiler, arguments):
    """Runs a compiler. One that is named by its path finds what lies beside it before
    anything else: a compiler of MSYS2 starts programs that need the libraries beside it,
    and two compilers for two processors have libraries of the same names."""
    where = os.path.dirname(compiler)
    env = dict(ENV, PATH=where + os.pathsep + ENV["PATH"]) if where else ENV
    return subprocess.run([compiler, *arguments], capture_output=True, text=True, errors="replace", env=env)


def runs_here(arch):
    """Whether a program that clang builds for `arch` on this Mac also runs on it."""
    probe = os.path.join(OUT, f"probe-{arch}")
    try:
        built = subprocess.run(["clang", "-arch", arch, "-x", "c", "-o", probe, "-"],
                               input=b"int main(void) { return 0; }\n", capture_output=True, env=ENV)
        return built.returncode == 0 and subprocess.run(
            [probe], capture_output=True, timeout=120, stdin=subprocess.DEVNULL, env=ENV).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False
    finally:
        if os.path.exists(probe):
            os.remove(probe)


# The processors for which the programs of a Mac are built, as clang names them.
MAC_PROCESSORS = []
if SYSTEM == "Darwin":
    for arch in ("arm64", "x86_64"):
        if runs_here(arch):
            MAC_PROCESSORS.append(arch)
        else:
            print(f"NOTE a program built for {arch} does not run here: none is made", flush=True)


def mach_o_builds(rng, threads):
    """Ways to build a program on macOS. `STRIP` is no flag of the compiler: the symbols
    are taken out of the program when it is built."""
    ways = []
    for arch in MAC_PROCESSORS:
        for opt in ("-O0", "-O1", "-O2", "-O3", "-Os", "-Oz"):
            ways.append((arch, ["-arch", arch, opt]))
    # What the linker writes besides the code is what a rewrite goes by: the list of the
    # functions, the list of the data in the code (the tables of `switch` statements are
    # in the text on x86-64), the symbols, the room in the header, the kind of fixups.
    extras = [[], ["-Wl,-headerpad_max_install_names"], ["-Wl,-x"], ["-Wl,-dead_strip"], ["STRIP"],
              ["-fno-asynchronous-unwind-tables", "-fno-unwind-tables"], ["-flto"], ["-fomit-frame-pointer"],
              ["-Wl,-no_function_starts"], ["-Wl,-no_data_in_code_info"], ["-Wl,-no_fixup_chains"],
              ["-Wl,-no_function_starts", "STRIP"],
              ["-Wl,-no_function_starts", "-Wl,-no_data_in_code_info", "STRIP"]]
    # An older system as the target: other load commands, lazy binding through stubs; and
    # a program that is loaded where it was linked, which only x86-64 can be.
    old = ["-mmacosx-version-min=10.13"]
    for_one = {"x86_64": [old, old + ["-Wl,-no_pie"], old + ["-Wl,-no_pie", "-mdynamic-no-pic"]]}
    chosen = []
    for arch, flags in rng.sample(ways, min(BUILDS, len(ways))):
        extra = rng.choice(extras + for_one.get(arch, []))
        flags = flags + extra
        # A rewrite for arm64 adds two segments, and the header that the linker leaves
        # has no room for the load commands of both. Half of these programs are built with
        # the room. The others stay as the linker makes them, and so does the build with
        # nothing else asked for: such a program is rewritten with one command where its
        # header has room for that and it has data of its own, and is refused where not.
        if (arch == "arm64" and extra and "-Wl,-headerpad_max_install_names" not in extra
                and rng.random() < 0.5):
            flags.append("-Wl,-headerpad_max_install_names")
        if threads:
            flags.append("-pthread")
        chosen.append(("clang", flags, {"arm64": "aarch64"}.get(arch, arch)))
    return chosen


def pe_compilers():
    """The compilers that make programs for Windows, each with the processor it is for."""
    usual = ["gcc"] if SYSTEM == "Windows" else ["x86_64-w64-mingw32-gcc", "i686-w64-mingw32-gcc"]
    asked = [name for name in os.environ.get("DIFF_CC", "").split(os.pathsep) if name]
    found = []
    for name in asked or usual:
        if not have(name):
            continue
        makes = compile_with(name, ["-dumpmachine"]).stdout.strip()
        if "mingw" in makes or "windows" in makes:
            found.append((name, "x86" if re.match(r"i\d86", makes) else "x86_64"))
    return found


PE_COMPILERS = pe_compilers() if PE else []
if PE:
    print("NOTE programs for Windows, built with: " + (", ".join(c for c, _ in PE_COMPILERS) or "nothing"),
          flush=True)


def pe_builds(rng, threads):
    """Ways to build a program for Windows. Every build is linked with what it needs of
    the compiler's own libraries inside it: only the libraries of the system are loaded."""
    ways = []
    for compiler, processor in PE_COMPILERS:
        for opt in ("-O0", "-O1", "-O2", "-O3", "-Os"):
            ways.append((compiler, processor, [opt, "-static"]))
    # With and without the table that lets the program be loaded elsewhere, without
    # symbols, every function in a section of its own.
    extras = [[], ["-s"], ["-Wl,--dynamicbase"], ["-Wl,--disable-dynamicbase"],
              ["-Wl,--disable-dynamicbase", "-s"], ["-ffunction-sections", "-Wl,--gc-sections"],
              ["-fomit-frame-pointer"], ["-flto"]]
    chosen = []
    for compiler, processor, flags in rng.sample(ways, min(BUILDS, len(ways))):
        flags = flags + rng.choice(extras)
        if threads:
            flags.append("-pthread")
        chosen.append((compiler, flags, processor))
    return chosen


def builds_of(rng, threads):
    """Ways to build a program: the compiler, the command line without the files, and the
    processor that the program is for."""
    if PE:
        return pe_builds(rng, threads)
    if SYSTEM == "Darwin":
        return mach_o_builds(rng, threads)
    ways = []
    compilers = [c for c in ("gcc", "clang") if have(c)]
    for compiler in compilers:
        for opt in ("-O0", "-O1", "-O2", "-O3", "-Os"):
            for link in ("-pie", "-no-pie", "-static", "-static-pie"):
                ways.append((compiler, [opt, link]))
    extras = [[], ["-fno-asynchronous-unwind-tables", "-fno-unwind-tables"], ["-fcf-protection=none"],
              ["-s"], ["-fno-asynchronous-unwind-tables", "-fno-unwind-tables", "-s"], ["-fomit-frame-pointer"],
              ["-fno-plt"], ["-fPIC"]]
    if MACHINE == "aarch64":
        # Landing pads and signed return addresses: the default of some systems, and not
        # of others.
        extras += [["-mbranch-protection=standard"], ["-mbranch-protection=none"]]
    chosen = []
    for compiler, flags in rng.sample(ways, min(BUILDS, len(ways))):
        flags = flags + rng.choice(extras)
        if compiler == "gcc" and rng.random() < 0.15:
            flags.append("-flto")
        if "-pie" in flags and "-fPIC" not in flags:
            flags.append("-fPIE")
        if threads:
            flags.append("-pthread")
        chosen.append((compiler, flags, MACHINE))
    if have("musl-gcc") and rng.random() < 0.3:
        flags = [rng.choice(["-O1", "-O2", "-Os"]), "-static"] + (["-pthread"] if threads else [])
        chosen.append(("musl-gcc", flags, MACHINE))
    return chosen


def build(compiler, flags, source, exe):
    """Builds `source` into `exe`; whether that worked."""
    if compile_with(compiler, ["-w", *[f for f in flags if f != "STRIP"], "-o", exe, source]).returncode != 0:
        return False
    if "STRIP" in flags:
        # (Taking the symbols out changes the file: its signature is made again, since a
        # Mac with Apple's processor runs no program whose signature does not fit.)
        for after in (["strip", exe], ["codesign", "-f", "-s", "-", exe]):
            if subprocess.run(after, capture_output=True, env=ENV).returncode != 0:
                return False
    return True


def run(path):
    under_wine = PE and SYSTEM != "Windows"
    line, env, limit = (["wine64", path], WINE_ENV, 60) if under_wine else ([path], ENV, 20)
    for _ in range(3):
        try:
            r = subprocess.run(line, capture_output=True, timeout=limit, stdin=subprocess.DEVNULL, env=env)
        except subprocess.TimeoutExpired:
            return "timeout", b"", b""
        # (Wine's server ends when nothing has used it for some seconds, and a program that
        # starts in that moment loses it: "wine client error:0: recvmsg: Connection reset
        # by peer". The program has not run then, so it is run again.)
        if b"wine client error" not in r.stderr:
            break
    return r.returncode, r.stdout, r.stderr


def rewrite(arguments):
    """Runs the rewriter: its exit status, and what it said. (A panic says where it came
    from when the environment asks for that.) A rewriter that does not end in its time
    has the status "timeout", and one that ends with status 0 and has written no file the
    status "nothing": neither is a rewrite."""
    writes = "--dry-run" not in arguments
    if writes and os.path.exists(arguments[2]):
        # (What an earlier run of the check left there is no file of this rewrite.)
        os.remove(arguments[2])
    try:
        r = subprocess.run([T, *arguments], capture_output=True, timeout=LIMIT,
                           env=dict(os.environ, RUST_BACKTRACE="1"))
    except subprocess.TimeoutExpired:
        return "timeout", f"the rewriter did not end in {LIMIT:g} s"
    said = r.stderr.decode("latin1").replace("\x1b", "")
    if r.returncode == 0 and writes and not os.path.exists(arguments[2]):
        return "nothing", said + "\nthe rewriter ended with status 0 and wrote no file"
    return r.returncode, said


def reason(said):
    """The line of a rewrite that failed that says why: where a panic came from and what
    it said, or else the last line."""
    lines = said.strip().splitlines()
    for at, line in enumerate(lines):
        if "panicked at " in line:
            return " ".join(lines[at:at + 2])[:300]
    return " ".join(lines[-1:])[:150]


def keep_rewrite(d, arguments, status, said):
    """Keeps all that a rewrite that failed said, beside the program it was given."""
    with open(os.path.join(d, "rewrite.txt"), "w") as f:
        f.write(f"{T} {' '.join(arguments)}\nstatus {status}\n{said}")


def functions_of(exe, compiler):
    """The addresses of the functions that the generator wrote, as the symbols have them."""
    # (A compiler for another system has its own `nm` beside it.)
    name, ending = os.path.splitext(compiler)
    own = name[:-3] + "nm" + ending if name.endswith("gcc") else "nm"
    nm = own if have(own) else "nm"
    names = subprocess.run([nm, "--defined-only", exe], capture_output=True, text=True, env=ENV).stdout
    found = []
    for line in names.splitlines():
        parts = line.split()
        # (A Mach-O file has an underscore in front of every name of C, and so has a PE
        # file for 32-bit x86.)
        if len(parts) == 3 and parts[1] in "tT" and re.fullmatch(r"_?(f\d+|leap|fall|worker|main)(\..*)?", parts[2]):
            found.append(int(parts[0], 16))
    return sorted(set(found))


def hook_file(path, addresses, returns):
    with open(path, "w") as f:
        for va in addresses:
            f.write(f'[[hook]]\ntarget = "{va:#x}"\nmode = "pre"\nshellcode = {returns}\n\n')


def with_hooks(exe, d, want, returns, compiler):
    """Rewrites `exe` with coverage and a hook in front of every function that takes one,
    and compares. Returns a verdict and a detail, or None where there is nothing to hook."""
    spec, hooked = os.path.join(d, "hooks.toml"), os.path.join(d, "p.hooked" + SUFFIX)
    lands = []
    for va in functions_of(exe, compiler):
        hook_file(spec, [va], returns)
        dry = [exe, "-o", hooked, "--dry-run", "--hooks", spec, "--no-forkserver"]
        status, said = rewrite(dry)
        if status == 0:
            lands.append(va)
        elif status != 1:
            # (A hook that is refused ends the dry run with status 1. Any other status is
            # the rewriter going down.)
            keep_rewrite(d, dry, status, said)
            return "REWRITE-FAIL", f"the dry run of a hook at {va:#x}: {reason(said)}"
    if not lands:
        return None
    hook_file(spec, lands, returns)
    real = [exe, "-o", hooked, "--hooks", spec, "--no-forkserver"]
    status, said = rewrite(real)
    if status != 0:
        keep_rewrite(d, real, status, said)
        return "REWRITE-FAIL", f"with {len(lands)} hooks: {reason(said)}"
    got = run(hooked)
    if got != want:
        open(os.path.join(d, "got-hooked.txt"), "wb").write(repr(got).encode())
        return "MISMATCH", f"with {len(lands)} hooks: status {want[0]} -> {got[0]}"
    return "OK", f"{len(lands)} hooks"


# (Windows goes by the name of a file to know a program.)
SUFFIX = ".exe" if PE else ""


def forget(d):
    """Removes the directory of a build that is as it should be."""
    # (Windows may still hold the file of a program that has just ended.)
    shutil.rmtree(d, ignore_errors=SYSTEM == "Windows")


def one(seed):
    program = Program(seed, PE)
    source = program.source()
    rng = random.Random(seed * 7919 + 1)
    results = []
    for number, (compiler, flags, processor) in enumerate(builds_of(rng, program.threads)):
        name = f"{seed}-{number}"
        what = f"{compiler} {' '.join(flags)}"
        d = os.path.join(OUT, name)
        os.makedirs(d, exist_ok=True)
        c, exe, cov = (os.path.join(d, f) for f in ("p.c", "p" + SUFFIX, "p.cov" + SUFFIX))
        open(c, "w").write(source)
        if not build(compiler, flags, c, exe):
            results.append((name, "SKIP", f"{what}: does not build"))
            forget(d)
            continue
        want = run(exe)
        if want[0] == "timeout" or (isinstance(want[0], int) and want[0] < 0):
            results.append((name, "GENERATOR", f"{what}: the original ends with {want[0]}"))
            continue
        status, said = rewrite([exe, "-o", cov, "--no-forkserver"])
        if status != 0:
            room = re.search(r"insufficient load command space: (\d+ bytes available in the header, \d+ needed)", said)
            if room:
                # (What the refusal says of a file that has the room for one command.)
                why = re.search(r", but ([^.\n]*)\.", said)
                results.append((name, "NO-ROOM", room.group(1) + (f", but {why.group(1)}" if why else "")))
                forget(d)
                continue
            keep_rewrite(d, [exe, "-o", cov, "--no-forkserver"], status, said)
            open(os.path.join(d, "how.txt"), "w").write(what + "\n")
            results.append((name, "REWRITE-FAIL", f"{what}: {reason(said)}"))
            continue
        got = run(cov)
        if got != want:
            open(os.path.join(d, "want.txt"), "wb").write(repr(want).encode())
            open(os.path.join(d, "got.txt"), "wb").write(repr(got).encode())
            open(os.path.join(d, "how.txt"), "w").write(what + "\n")
            results.append((name, "MISMATCH", f"{what}: status {want[0]} -> {got[0]}"))
            continue
        returns = RETURNS.get(processor)
        hooks = None if "-s" in flags or not returns else with_hooks(exe, d, want, returns, compiler)
        if hooks and hooks[0] != "OK":
            open(os.path.join(d, "want.txt"), "wb").write(repr(want).encode())
            open(os.path.join(d, "how.txt"), "w").write(what + "\n")
            results.append((name, hooks[0], f"{what}: {hooks[1]}"))
            continue
        results.append((name, "OK", what))
        if hooks:
            results.append((name, "OK-HOOKED", hooks[1]))
        forget(d)
    return results


if __name__ == "__main__":
    counts = Counter()
    rooms = Counter()
    for seed in range(FIRST, FIRST + COUNT):
        for name, verdict, detail in one(seed):
            counts[verdict] += 1
            if verdict == "NO-ROOM":
                rooms[detail] += 1
            elif not verdict.startswith("OK"):
                print(f"{verdict} {name}: {detail}", flush=True)
    for detail, times in sorted(rooms.items()):
        print(f"NOTE no room ({times} times): {detail}", flush=True)
    print(" ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    sys.exit(1 if counts["MISMATCH"] or counts["REWRITE-FAIL"] or counts["GENERATOR"] else 0)
