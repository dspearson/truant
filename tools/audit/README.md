# The working tools of the audit

What the bug hunt and fix campaign of 2026 was done with: the wrappers that keep a desktop
safe while tests crash programs on purpose, the gate, the checks on real programs and the
scripts that measure things in ELF files. They are kept here so that they are not lost and
so that a change to block discovery or patch placement can be checked the same way again.

The scripts keep their work in an audit directory outside the tracked files:
`$TRUANT_AUDIT_DIR`, or `.local/audit` in the main checkout (git-ignored). Work trees are
`rv-NAME` there; build output goes to `target/audit-NAME`, which may be deleted at any time.

## Wrappers

| Script | What it does |
|---|---|
| `capped.sh MEM command...` | Runs a command in a systemd scope of its own with a memory cap, no swap, and a core limit of one byte. With a limit of exactly one byte the kernel does not start the crash helper (systemd-coredump, and a desktop's crash reporter behind it). Everything that crashes programs on purpose, or may use much memory, goes through it. Give scripts as files: systemd-run expands `${VAR}` in its arguments. |
| `ct.sh NAME cargo-arguments...` | Cargo in the work tree `rv-NAME` with the target directory `target/audit-NAME`, through `capped.sh`. |
| `when-calm.sh MAX_LOAD MIN_FREE_GIB MAX_WAIT_MIN command...` | Starts a heavy job only when the machine has room. |
| `gate.sh WORKTREE TARGET_DIR [quick\|full]` | The gate: build, build without default features, clippy twice with warnings as errors, format check, type checks for macOS, Windows and AArch64 Linux, the fuzz targets, and with `full` the whole suite on one thread and the unit tests without default features. |
| `gate-tip.sh [REVISION] [NAME]` | Fast-forwards the gate work tree to a revision, runs the full gate, writes the result with the count of crash records before and after. |
| `mutate.sh` | Sourced by a script: `mutation NAME FILE OLD NEW -- cargo-test-arguments` changes one piece of a fix, runs the tests that have to fail, and puts the file back. A fix whose test passes without it is not tested. |

Two programs undo the core limit for what they run, so their crashes are recorded all the
same: Valgrind (a failing `valgrind_tool_e2e`) and AFL++ (the campaign test that looks for a
planted crash).

## Checks on real programs (`checks/`)

Each compares rewritten programs with the originals and prints a count of problems. Run
them inside `capped.sh`, with a release build of truant.

| Script | What it does |
|---|---|
| `workloads.py TRUANT WORKDIR` | 51 deterministic jobs through 47 rewritten system programs (interpreters running scripts, compressors, git, openssl): status, stdout and stderr must be the bytes of the original. |
| `bulk.py TRUANT [N]` | Rewrites N programs of `/usr/bin` (`BULK_BIN` names another directory) and compares `--version` / `--help`. Where a rewritten program prints something else than the original did, both are run nine times more and what each prints most of the time is compared: a program that does not print the same every time is counted as `UNSTABLE` and is no finding (`groff --version` starts two programs that print at once, and their lines come in either order). Only on a machine where running every program of `/usr/bin` is harmless: on a desktop, programs that abort without a display each raise a crash report unless the core limit is one byte. |
| `run-sweeps.sh TRUANT WORKDIR` | A do-nothing hook in the functions of `ls` and `sort`, one function at a time (`fde_funcs.py` lists them, `sweep_funcs.py` picks, `sweep.py` runs them), in the three hook modes, without and with coverage. A program with no more than `SWEEP_MAX` functions (default 600; 0 for no limit) gets a hook in every one: the `ls` of GNU has some 340. Where `ls` and `sort` are names of one program that is all of the coreutils (Ubuntu from 25.10 on: 23,794 functions, of which some 1,100 run for one `ls`), a sweep of every function takes days, and `SWEEP_MAX` of them are taken: first the functions that run for the command, which callgrind tells where Valgrind is installed, then others, picked by the number `SWEEP_SEED` (default: the number of the day, so others every day; the first two lines of the output say what was taken). `SWEEP_MODES` names the kinds of hook, `SWEEP_BIN` the directory of the two programs. Hooks that are refused with a reason (`REWRITE-FAIL`) are counted and are no failure. The exit status is 1 when a hooked program does something else (`MISMATCH`), when the rewriter went down or did not end (`REWRITER-DIED`), or when a sweep did not run to its end. |
| `differential.py TRUANT [FIRST] [COUNT] [BUILDS]` | No real programs, but programs made at random: every seed gives one C program (switches, loops, calls through tables, computed gotos, `setjmp`, a signal, threads in a third of them; what it prints is defined), which is built BUILDS ways out of gcc and clang, `-O0` to `-O3` and `-Os`, the four kinds of link, with and without unwind tables, stripped, with link-time optimisation, with musl (on AArch64 also with and without branch protection). On macOS the builds are Mach-O files that clang makes for arm64 and for x86-64 (a line `NOTE` says when a program for one of the two does not run on the machine: Rosetta): `-O0` to `-Oz`, with and without the linker's lists of the functions and of the data in the code, without symbols, for an older system, to be loaded where it was linked; half of the builds for arm64 get room in their headers (`-headerpad_max_install_names`) and the others are as the linker makes them (rewritten with one load command where that fits, see the README), and a file that is refused for lack of room is counted as `NO-ROOM` and is no failure; a line `NOTE no room` at the end says how often each kind of refusal came (less room than one command needs; the room for one, and what is wrong with the segment that would have to take the page of data). With `DIFF_PE=1`, and always on Windows, the builds are PE files that the MinGW compilers make for x86-64 and for 32-bit x86 (`DIFF_CC` names other compilers), run under Wine where the system is not Windows. Each build is rewritten with coverage and has to end and print as the original does; one with symbols is rewritten once more with a do-nothing hook in front of every function that takes one (a hook that the dry run refuses is left out; a dry run in which the rewriter goes down is a finding). What differs is kept under `$DIFF_OUT`, with all that a rewrite that failed said (`rewrite.txt`; the rewriter runs with `RUST_BACKTRACE=1`). A rewriter that does not end in 300 seconds (`DIFF_TIMEOUT`) or that ends with status 0 and has written no file has not rewritten the build either, and the check goes on to the next. A program that Wine did not start ("wine client error") is run again, and a compiler that `DIFF_CC` names by its path is run with its directory in front of the `PATH`. During the audit, 860 programs in 3,692 builds showed no difference. |

`nightly.sh TRUANT [WORKDIR]` runs the four of them (the last over 50 programs that are
others every night: the line of the check names the first seed) and, with a fixed script each
(`checks/runtimes/`), the language runtimes that are installed: Node, Ruby and LuaJIT
(the library of each is rewritten), bun, and SBCL (the runtime; the Lisp it runs is in a
core file). It prints one line for every check, `PASS`, `FAIL`, or `SKIP` when what the check
needs is not installed, and ends with status 1 when one failed; the details are in the
work directory. `NIGHTLY_ONLY="node sbcl"` picks checks, `NIGHTLY_BULK=0` leaves the bulk
check out, and the settings of the sweeps go through. `.github/workflows/nightly.yml` runs it
every night and on request, and for a branch when a run of the CI workflow is started by hand
with `-f nightly=true`: six jobs, each with a group of the checks (the system programs, the
sweeps of one kind of hook each, the programs made at random, the runtimes), so that one that
is slow or fails does not keep the others from running. Not in it:
the runtime of .NET, a Java virtual machine, the tools of Valgrind and the browsers. Each
was run by hand during the audit and needs more than one file put in place to run again.

## Measuring scripts (`measure/`)

Each says in its first lines what it reads and prints. They were written to answer one
question each (how many files have a note entry that can be given up, which patches lie
over a tracing probe, how often a rule of the block finder applies on a whole system) and
several were only run at the time. Look at one reported case by hand before believing a
count: a script of this kind was wrong once and reported a finding that was its own.
`census.py` (a dry run of every ELF file of a directory tree, with the reasons of the files
that are not rewritten), `skips.sh` (the blocks that are not instrumented, by reason),
`cmp2.py` (two builds over the same files, byte for byte), `peak.py` (time and peak memory)
and `fence-census.py` are the ones in regular use.
