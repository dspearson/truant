#!/usr/bin/env python3
"""The functions of a program that a hook sweep takes.
Usage: sweep_funcs.py FUNCTIONS MAX SEED BINARY [ARGUMENTS...]   -> lines "hexaddr name"

FUNCTIONS is the list that fde_funcs.py made of BINARY. A program that has no more than
MAX functions gets a hook on every one, and so does every program when MAX is 0. Of a
larger one MAX are taken: first functions that run when BINARY is started with ARGUMENTS,
then others, both picked by the number SEED, so that the same number gives the same
functions again. Which functions run is what callgrind says, where Valgrind is installed:
a hook in a function that never runs shows only that the rest of the program is left
alone, and of a program that is all of the coreutils under many names (Ubuntu from 25.10
on: 23,794 functions, some 500 of which run for one `ls`) little else would be taken.
One line on stderr says what was taken."""
import os, random, re, shutil, subprocess, sys, tempfile

listed, limit, seed, binary = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
arguments = sys.argv[5:]
functions = [line.split(None, 1) for line in open(listed).read().splitlines() if line.strip()]
name = os.path.basename(binary)


def addresses_of(names):
    """The addresses that the symbol tables of the program give for names of functions."""
    found = set()
    for table in ([], ["-D"]):
        symbols = subprocess.run(["nm", "--defined-only"] + table + [binary], capture_output=True, text=True)
        for line in symbols.stdout.splitlines():
            parts = line.split()
            if len(parts) == 3 and parts[1] in "tTwWiI" and parts[2].split("@")[0] in names:
                found.add(int(parts[0], 16))
    return found


def that_run():
    """The addresses, as the file has them, of the functions that callgrind saw run, and
    None with the reason when it did not get through the program."""
    valgrind = shutil.which("valgrind")
    if valgrind is None:
        return None, "Valgrind is not installed"
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "callgrind.out")
        command = [valgrind, "--tool=callgrind", "--callgrind-out-file=" + out, "--dump-instr=no",
                   "--compress-strings=no", "--demangle=no", binary] + arguments
        try:
            subprocess.run(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, timeout=600)
        except subprocess.TimeoutExpired:
            return None, "callgrind did not end in 600 s"
        if not os.path.exists(out):
            return None, "callgrind wrote nothing"
        ran, names, ours = set(), set(), False
        for line in open(out, errors="replace"):
            if line.startswith("ob="):
                mapped = line[3:].strip()
                ours = os.path.exists(mapped) and os.path.samefile(mapped, binary)
            elif ours and line.startswith("fn="):
                # A function without a name is called by its address in the file; a second
                # level of a recursion has the name with `'2` behind it.
                said = line[3:].strip().split("'")[0]
                at = re.fullmatch(r"0x([0-9a-fA-F]+)", said)
                if at:
                    ran.add(int(at.group(1), 16))
                else:
                    names.add(said)
        if names:
            ran |= addresses_of(names)
        return ran, None


rng = random.Random(seed)
if limit <= 0 or len(functions) <= limit:
    chosen = functions
    print(f"{name}: a hook on every one of its {len(functions)} functions", file=sys.stderr)
else:
    ran, why_not = that_run()
    first = [f for f in functions if ran and int(f[0], 16) in ran]
    rest = [f for f in functions if not (ran and int(f[0], 16) in ran)]
    rng.shuffle(first)
    rng.shuffle(rest)
    chosen = sorted((first + rest)[:limit], key=lambda f: int(f[0], 16))
    taken = min(len(first), limit)
    if ran is None:
        how = f"picked by the number {seed} ({why_not}: which of them run is not known)"
    else:
        how = (f"{taken} of the {len(first)} that run for this command and "
               f"{limit - taken} others, picked by the number {seed}")
    print(f"{name}: a hook on {limit} of its {len(functions)} functions: {how}", file=sys.stderr)
for function in chosen:
    print(" ".join(function))
