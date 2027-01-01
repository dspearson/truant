# Truant

Static binary rewriter for arbitrary function hooking across ELF, Mach-O, and PE.

Truant rewrites compiled binaries directly — no source code, no recompilation, no dynamic instrumentation frameworks. Point it at a binary, tell it where to hook, and it produces a new binary with your hooks baked in.

## What it does

- **Hooks functions** in compiled binaries (pre-call, post-call, replace, return)
- **Supports three binary formats**: ELF (Linux), Mach-O (macOS), PE/COFF (Windows) — both 64-bit and 32-bit PE
- **No source required**: works on stripped binaries, system libraries, third-party software
- **Conditional hooks**: fire only when a register matches a predicate (e.g. `rdi >= 65536`)
- **Hook chaining**: multiple hooks on the same function, called in declaration order
- **Runtime toggle**: each hook has a 1-byte enable/disable flag in the data segment
- **Coverage instrumentation**: AFL-compatible shared memory bitmaps, forkserver, persistent mode (for fuzzing)
- **Heap sanitiser**: guard-page allocator catches overflow, use-after-free, double-free via SIGSEGV
- **Sidecar memory sanitiser**: ring-buffer logging of allocator and memory operations

## Installation

```sh
cargo install --path .
```

Or build from source:

```sh
cargo build --release
```

Requires Rust 1.88 or newer (edition 2024; the code uses let-chains, which stabilised in 1.88).

### Optional features

| Feature | Default | Description |
|---------|---------|-------------|
| `aarch64` | Yes | ARM64 support (ELF + Mach-O). Adds `capstone` dependency. |
| `coverage` | Yes | AFL-compatible coverage, forkserver, persistent mode, heap/sidecar sanitisers. Without it, `--sidecar-san` and `--heap-san` (except for a static ELF) are rejected with an error. |

Build without coverage (hooks-only, smaller binary):

```sh
cargo build --release --no-default-features
```

## Quick start

### Inspect a binary

```sh
truant /bin/ls --info
```

### Rewrite with coverage instrumentation

```sh
truant /bin/ls -o ls_instrumented
./ls_instrumented /tmp   # runs normally, coverage data written to SHM if AFL is driving it
```

The output is written under another name and takes its place when it is complete. The libraries
that go with an output (the heap sanitiser, the sidecar sanitiser, the companion of hooks with
handlers from a library) are built before that, each in a directory of its own next to its place,
and take their names behind the output. A rewrite that fails, for want of a C compiler too, leaves
a previous output and the libraries that went with it as they were, and writes no other file next
to them.

### Hook a function by symbol name

Create a hook specification (`hooks.toml`):

```toml
[[hook]]
target = "malloc"
mode = "pre"
shellcode = [0xC3]  # handler does nothing (returns immediately)
```

Apply it:

```sh
truant /usr/bin/target -o target_hooked --hooks hooks.toml --no-coverage
./target_hooked
```

To check a hook file without writing anything, add `--dry-run`: the hooks are resolved and
checked exactly as for a rewrite, and the plan is printed (the address each target resolved
to, the mode, the handler and the instruction bytes the patch displaces). A dry run goes as
far as a rewrite does, short of writing the file: the new image is made and thrown away, so
that what only shows there is reported too (a hook whose first instruction cannot be moved
to where the code of the hook goes, a Mach-O header without room for a load command).

```sh
truant /usr/bin/target --dry-run --hooks hooks.toml
```

### Hook by address

```sh
# Find the address
nm /usr/bin/target | grep ' T interesting_function'
# 0000000000401234 T interesting_function

cat > hooks.toml << 'EOF'
[[hook]]
target = "0x401234"
mode = "replace"
# mov qword [rdi], 42; ret -- rdi points at the saved registers; slot 0 is rax, which becomes
# the return value of the replaced function
shellcode = [0x48, 0xC7, 0x07, 0x2A, 0x00, 0x00, 0x00, 0xC3]
EOF

truant /usr/bin/target -o target_hooked --hooks hooks.toml --no-coverage
```

### Hook with a shared library handler

```toml
[hooks]
library = "./my_hooks.so"

[[hook]]
target = "process_input"
mode = "pre"
handler = "my_pre_handler"

[[hook]]
target = "process_input"
mode = "post"
handler = "my_post_handler"
```

For an ELF or Mach-O target truant also generates a small companion library next to the output
(`<output>.hook_preload.so`) that connects the handlers to the hooks. A PE target loads the handler
library itself. Library handlers need a dynamically linked target: on a static ELF use `shellcode`.

A rewritten ELF file names its companion as a library it needs, so it is run like the original: the
loader brings the companion in whenever it loads the file, which is at program start, when a
program loads a rewritten plug-in with `dlopen`, and again after the plug-in was unloaded. Three
things follow from that:

- The file names the companion by the absolute path it was written to, and the companion names your
  handler library the same way. Both have to stay where they are: without its companion the file is
  not loaded at all, and the loader says which file it misses. Whoever can replace one of the two
  decides what every process that loads the rewritten file runs. A path that contains `$ORIGIN`,
  `$LIB` or `$PLATFORM` is refused for either: the GNU loader puts something else in their place.
- Nothing has to be preloaded, and for a file that a program loads later (a plug-in) nothing may be:
  a companion that is already in the process is not started a second time when the plug-in arrives,
  the handlers stay unconnected, and the first hook calls address 0. (With `LD_PRELOAD` alone, as it
  used to be, this was the fate of every plug-in.) For a program, and for a library the program is
  linked against, preloading the companion as well changes nothing.
- A dynamic section in which the linker left no spare entry (lld leaves none) has no room for the
  name. It is then copied into the new segment, and so is the table of names it refers to; the
  program header and the section headers point at the copies.

The handler library of an ELF target is looked at when the file is rewritten. One that the loader
is certain to refuse (not a shared library, or built for another machine) is an error. A handler
that the library does not define itself, and a library that is not there yet, get a warning and the
file is rewritten: a library that the handler library needs may define the handler, and the library
may be there by the time the file is loaded. If not, the process that loads the file is aborted
with a message that names what was missing.

On macOS the companion is put into the process from outside: truant prints the command line
(`DYLD_INSERT_LIBRARIES=...`).

Your handler receives a pointer to the saved register context (`include/truant_regctx.h` declares
it as a struct for each architecture, with compile-time checks of the layout), and is called with
the stack aligned as the platform's calling convention requires:

```c
// my_hooks.c — compile with: gcc -shared -fPIC -o my_hooks.so my_hooks.c
#include <stdio.h>
#include <stdint.h>

// x86_64 RegContext (144 bytes):
//   +0 rax, +8 rbx, +16 rcx, +24 rdx, +32 rsi, +40 rdi,
//   +48 rbp, +56 rsp, +64 r8..+120 r15, +128 rip, +136 rflags
//
// AArch64 RegContext (272 bytes):
//   +0 x0, +8 x1, ... +232 x29/fp, +240 x30/lr, +248 sp, +256 pc, +264 nzcv

void my_pre_handler(uint64_t *regs) {
    // x86_64: rdi = regs[5], rsi = regs[4]
    // AArch64: x0 = regs[0], x1 = regs[1]
    printf("process_input called with arg0=%lx arg1=%lx\n", regs[5], regs[4]);
}

void my_post_handler(uint64_t *regs) {
    // Return value: rax = regs[0] (x86_64), x0 = regs[0] (AArch64)
    printf("process_input returned %lx\n", regs[0]);
}
```

## Hook modes

| Mode | Description |
|------|-------------|
| `pre` | Call handler before the original function. Handler receives `&RegContext`. |
| `post` | Call handler after the displaced instructions execute. |
| `replace` | Replace the function entirely. Handler receives `(&RegContext, original_func_ptr)`. What the handler leaves in the saved `rax` (x0 on AArch64) is the function's return value; the handler's own return value is ignored. |
| `return` | Call handler when the function returns (the return address is redirected at function entry). |

Notes on `return` hooks: the `condition` is evaluated when the function is entered, where the
arguments are still in their registers. On x86 and x86-64 up to 32 activations of one hook can be
in flight at the same time (recursion depth plus threads); a further activation runs without the
hook. On AArch64 a return hook remembers a single return address, so the function must have
returned before it is entered again: a function that calls itself is refused with an error, but
recursion through another function, or two threads inside the function at the same time, are not
detected and send a return to the wrong place. Because the return address is replaced while the
function runs, a C++ exception or `longjmp` that leaves the function through a return hook cannot
unwind past it. A return hook at the entry point of an ELF file is refused: the entry point is not
called and never returns (hook `main` instead). On x86 and x86-64 the code that runs at the return
gives every register back as the function left it, also the registers that a call may change by
the calling convention: a compiler that sees the function it calls keeps values in them across the
call (GCC at `-O2` does, for a function of the same file).

## Hook specification format

```toml
# Optional: shared library containing handler functions
[hooks]
library = "./my_hooks.so"

# Hook definitions
[[hook]]
target = "function_name"       # Symbol name or "0x..." hex VA
mode = "pre"                   # pre, post, replace, or return
handler = "handler_func"       # Function name in the hook library
# OR
shellcode = [0x90, 0xC3]       # Raw bytes (mutually exclusive with handler)

# Optional fields:
enabled = true                 # Initial toggle state (default: true)
condition = { register = "rdi", op = "gte", value = 65536 }
```

The file is checked strictly: an unknown or misspelt key, a file without any `[[hook]]`, and more
than 1024 hooks are errors. `truant <binary> --dry-run --hooks hooks.toml` checks a file and shows
where every hook lands without writing anything.

A `target` name is looked up in the binary's symbols. The name of an imported function (`malloc`
in the first example) resolves to its PLT stub, so the hook sees the calls this binary makes
through the PLT; a binary built with `-fno-plt` has no stub to hook. A GNU ifunc symbol is refused
(its address is the resolver, not the function), and a name that several local functions share is
an error that lists their addresses: give the address instead. The patch replaces the first five
or more bytes at the target (whole instructions; one instruction on AArch64), so nothing else may
branch into them. For x86 code truant checks this and says which address is in the way.

In a PE file the name of an imported function resolves to the import thunk in the program's own
code, the counterpart of the PLT stub. Calls that go straight through the import address table
never pass a thunk, and the Windows headers declare every API function that way
(`__declspec(dllimport)`): a 32-bit MinGW program then has no thunk at all and the hook is refused
with an explanation, a 64-bit one has a thunk that such calls do not use, so the hook never fires.
Hook the function that makes the call instead. A `replace` hook in a 32-bit image returns the way
the replaced function does (`ret N` for a stdcall function); truant reads that from the function's
code or its symbol name and refuses the hook when neither tells.

### Condition operators

| Operator | Description |
|----------|-------------|
| `eq`, `ne` | Equal, not equal |
| `gt`, `gte`, `lt`, `lte` | Unsigned comparison |
| `bit_set` | `(reg & value) == value` |
| `bit_clear` | `(reg & value) == 0` |

### Hook chaining

Multiple hooks on the same target are called in declaration order within a single save/restore frame:

```toml
[[hook]]
target = "0x401000"
mode = "pre"
shellcode = [0xC3]   # called first

[[hook]]
target = "0x401000"
mode = "pre"
shellcode = [0xC3]   # called second
```

Mixed pre + post chaining is supported. Replace mode is exclusive: a target can have one `replace`
hook and nothing else, and a `return` hook cannot share its target either. Such combinations are
refused when the hooks are resolved.

## Coverage instrumentation

Truant can add AFL-compatible coverage instrumentation for fuzzing:

```sh
# Coverage rewrite (includes forkserver by default)
truant target_binary -o target_instrumented
afl-fuzz -i corpus -o findings -- ./target_instrumented

# Persistent mode (faster -- reuses the process across inputs)
truant target_binary -o target_instrumented \
  --persistent-addr 0x401234 \
  --persistent-count 10000

# Deferred forkserver (fork after init, inherits loaded libraries)
truant target_binary -o target_instrumented \
  --persistent-addr 0x401234
  # (deferred by default when persistent-addr is set)
```

The output carries the strings afl-fuzz searches for (`__AFL_SHM_ID`, and in persistent mode
`##SIG_AFL_PERSISTENT##` and `##SIG_AFL_DEFER_FORKSRV##`), so it is accepted without
`AFL_SKIP_BIN_CHECK=1`. The forkserver of an ELF output tells AFL++ the size of the coverage map
(64 KiB) when it starts; a forkserver that says nothing makes current AFL++ versions work with a
map of 8 MiB, which costs a fast target most of its speed. afl-fuzz still prints "Old fork server
model is used by the target": the greeting is the older of its two protocols, which is enough. `truant --validate` rewrites to a temporary file, runs it once (with no
stdin) and reports the number of edges seen. The run fails if the binary dies from a signal or is
still running after `--validate-timeout` seconds (default 30), in which case it is killed. A
shared library cannot be run, so `--validate` refuses one: look at a rewritten library in a
program that loads it (`AFL_NO_FORKSRV=1 afl-showmap -o map -- <program>` shows the coverage the
library reports, also under a program that was not rewritten).

How persistent mode behaves:

- `--persistent-addr` names the function that is run in a loop, by the address of its first
  instruction (the first five or more bytes are overwritten, so nothing else may branch into them;
  truant checks this). `--persistent-count` (1 to 4294967295, default 1000) is the number of
  executions served by one process. Registers, `xmm0`-`xmm7` and `MXCSR` are restored for every
  iteration, the previous-location state is reset for every iteration, the coverage bitmap is
  cleared when the loop is first entered (as afl-fuzz's own `__AFL_LOOP` does), and after the last
  iteration the process exits and the forkserver starts a new one.
- It only loops while a fuzzer is driving it. Run by hand, under `--validate` or under `afl-showmap`,
  the function runs once and the program carries on as normal.
- `--no-defer` puts the forkserver at the entry point instead of at the persistent address, and
  `--no-forkserver` leaves it out (persistent mode then cannot loop, so the function simply runs once).
  `--persistent-count` and `--no-defer` mean nothing without `--persistent-addr` and are refused
  without it (as `--validate-timeout` is without `--validate`).
- When the fuzzer closes the control pipe the forkserver exits (and kills a child that is parked
  between iterations); it does not run the program itself.
- A shared library (ELF or Mach-O, or a DLL) gets coverage but neither a forkserver nor a
  persistent loop: both run in the program that loads the library, so `--persistent-addr` on a
  library is refused. Rewrite the program as well (its forkserver serves the library's coverage
  too), or let afl-fuzz start an unrewritten program without a forkserver
  (`AFL_NO_FORKSRV=1 AFL_SKIP_BIN_CHECK=1`; it looks for its marker in the program, not in the
  library). Both ways were run with afl-fuzz on an ELF program and its library.
- What an ELF file of the type that programs and libraries share (`ET_DYN`) is, is read from
  what the file says about itself and not from its entry point, which older versions of GNU ld
  gave to every library. A file that its linker marked as a program (`DF_1_PIE`) is one.
  Otherwise a file with a name to be loaded by (`DT_SONAME`) is a library, also one that names
  a loader so that it can be run as well, like the C library; a file that names a loader is a
  program; a file that needs a library is a library; and of what is left, a file whose entry
  point lies in its code is a static program if it has the `DT_DEBUG` entry that linkers give
  to programs or offers no function to others, and a library if not. A library runs its init
  code as `DT_INIT`, a program at its entry point: taken for the other, a file is rewritten
  without a word and records nothing. (Libraries with an entry point were taken for programs:
  the C library, rewritten, reported nothing for the programs that used it. `ls` run with a
  rewritten `libc.so.6` reports 1,370 edges now.)
- A library attaches the coverage map each time it is loaded. An ELF library maps it inside its
  own image: 64 KiB at the end of its new segment are kept free for the map (the file is that
  much bigger), so the loader takes the map away with the library when it is unloaded, and a
  program that loads and unloads a plug-in in a loop has as many mappings after a round as
  before. A rewritten DLL still leaves one view of the map behind at every `FreeLibrary`
  (300 rounds under Wine: 300 views more), which is 64 KiB of address space each time: a 32-bit
  process has room for some tens of thousands. Mach-O libraries were not looked at for this.
- An ELF library learns which map to attach from `/proc/self/environ`, at the moment it is
  loaded. Where it cannot read the variable there, it runs without coverage and says nothing:
  without `/proc` (a chroot, a small container), in a process that is not dumpable
  (`prctl(PR_SET_DUMPABLE, 0)`; the kernel also makes a process that changes its user
  non-dumpable, and its `/proc` files root's), and after the program has overwritten its
  environment, as the usual `setproctitle` replacement does. The first two and the last were
  tried: no coverage in each. Libraries that are loaded when the program starts come before
  all of that; it is a plug-in loaded later (`dlopen`) that is affected.

To instrument part of a program only, name the functions:

```sh
# Only the functions whose symbol name contains "parse" or "decode_"
truant target_binary -o target_instrumented --instrument-modules parse decode_
```

`--instrument-modules` takes one or more strings and keeps the blocks of every function whose
symbol name contains one of them (both the static and the dynamic symbol table of an ELF file are
read, so the exported functions of a stripped library can be named). A function symbol without a
size ends at the next function. An imported function names no code in the file, and a filter that
matches nothing is an error. The filter needs symbols, so it does nothing useful on a stripped
executable; it is refused for PE files.

`--only` and `--exclude` choose the blocks by address instead, in any file format: each takes
one or more ranges, written `0xSTART-0xEND` (the end is not part of the range), `0xSTART+LENGTH`,
or `0xADDRESS` for the one block whose patch begins there. With `--only`, only blocks that begin
in one of its ranges are patched; no block that begins in a range of `--exclude` is. Both go by
the address at which a patch begins, and both are applied to the finished plan: what is safe to
patch is decided for the whole text first. A choice that leaves no block is an error, also when
it is a hook or the persistent function that takes the last of the blocks chosen. Each option
can be given more than once, and the ranges add up. Neither can be given with `--no-coverage`,
which patches no block to choose from. They are for leaving code alone that must not be touched,
and for finding the patch that a program does not survive: halve the ranges until one block is
left.

```
truant target -o target.cov --only 0x401000-0x420000 --exclude 0x40a3f0
```

`--bisect COMMAND` does that halving. COMMAND is a line for the shell (`sh -c`; on Windows
`cmd /S /C`, which reads the line as one that is typed) that says with its exit status whether
the program at the path of `--output` works (0) or does not; the path is in `TRUANT_REWRITTEN`
as well (`%TRUANT_REWRITTEN%` for `cmd`). truant puts the original there first (as a rewrite is
put there: a new file in place of what the name stood for, with the permissions of an output),
which has to pass, then
the rewrite with every block patched, which has to fail, and after that rewrites with ever fewer
blocks patched: it looks for the shortest run of blocks from the first one on with which the
program fails, then for the latest start of a run that ends there. That is two rewrites for
every doubling of the number of blocks, and a handful more: 13 for a program of 28 blocks, 38
for /usr/bin/git with its 132,637 (nine seconds in all, with a test that starts the program
each time).

```
truant prog -o prog.tried --bisect 'timeout 10 "$TRUANT_REWRITTEN" --self-test >/dev/null'
```

What it says at the end is one of these:

- One block: the program fails with this one patch and nothing else. The bytes of the original
  program under the patch and the instructions they are get printed, and the file at `--output`
  is the program with that patch alone.
- Two blocks, or a run of blocks named by its first and its last: the program fails only with
  several patches at once. For a run, the two ends alone were tried and were not enough. Two
  blocks are named only after each of them alone was tried once more and worked.
- With either, whether the program works when every block but the ones found is patched (the
  line gives the `--exclude` for it). If it does not, there is another patch that the program
  does not survive: search again with that `--exclude` added.
- "Whichever of these it is": the program fails with a single block patched, and that for each
  of three blocks far from one another. Then no patch is to blame. What every rewrite does is
  left (the code that runs at start-up, the new segment and its program header entry), or the
  program looks at its own file. This is said of a plan with more than three blocks: when the
  three are all there is, each may as well be a patch the program does not survive, and the
  search goes on.
- That there is nothing to look for (the rewritten program passes, or the original does not),
  or that the test gave two answers for one file: the blocks found are tried a second time
  before they are reported, and a pair whose one block fails alone after all is not reported
  as a pair.

The exit status is 0 when a patch was named and 1 otherwise. The command runs with the limits
and the environment of truant itself. Give it a time limit of its own, since a rewritten program
that hangs would hang the search, and know that a program which crashes in it is a crash like
any other for the system (a core file, a crash handler): `tools/audit/capped.sh` runs a command
where neither happens. What the command prints is shown with `--verbose` only. Every step
rewrites the file from the start, so a step takes as long as a rewrite and a run of the test. A
universal binary is searched one slice at a time (`lipo -thin`), and the search is over coverage
patches: with `--hooks` it treats the hooks as part of what every rewrite does.

Things to know:

- A block is left alone when one of the instructions its patch would move takes the address of
  a place among those very instructions (`lea rax, [rip - 7]`: the address of the `lea`
  itself). Code of the large position-independent model (`-mcmodel=large -fPIC`) finds its GOT
  from such an address at the start of every function, and a function can take its own
  address there. Moved, the instruction would give the address of its copy: the first kind of
  program crashed, the second went on with a pointer into the added code. Such a block is
  skipped (the reason in the log: "instruction that takes the address of a place in the
  displaced region"), and a hook on such a place is refused with a message. An instruction that
  takes the address of code elsewhere is moved as before, and still means that code.
- Run truant on the original binary with every option you want at once. The output of a rewrite
  cannot be rewritten again (the second analysis does not see the code reached from the first one's
  trampolines), and truant refuses it with an error.
- An ELF file is found its way around through its section headers (where the code is, the
  tables, the names), while a loader goes by the program headers alone. A file whose section
  headers do not agree with its program headers is refused: every section that is loaded and has
  contents in the file has to lie in a loadable segment, at the file offset the segment gives its
  address. (Such a file runs, and with a wrong address for `.text` its rewritten copy did not.) No
  file of the 11,114 programs and libraries of the system this was tried on is refused for it; a
  file without section headers has always been refused, because its code cannot be found. A file
  with two `PT_DYNAMIC`, `PT_PHDR` or `PT_INTERP` entries is refused as well: loaders do not
  agree on which of two they read (no linker writes such a file, and none of 11,672 has one).
- The new segment of an ELF file needs a program header entry, and the table of a file has none
  to spare. The entry comes from where it costs the file the least, and the log says from where
  (`the program header entry of the new segment is ...`). In this order:
  1. A note entry that nothing misses: one that describes what `PT_GNU_PROPERTY` describes as
     well, or one without a build ID. The notes of that entry stay in the file, with their
     sections, but are no longer found through the program headers, which is where a running
     program looks for its own (`dl_iterate_phdr`).
  2. A spare entry: `PT_NULL`, or `PT_GNU_PROPERTY` in a file without such a note entry.
  3. Unused bytes behind the table, where the table can grow by an entry: bytes that no header
     describes and that a loader has in memory next to the table. Few files have them. Where
     the table is the last thing in its segment (a program whose first segment is its headers
     and nothing else), the segment is made longer by the entry, so that the table lies in
     it and not just in the page that is mapped with it.
  4. Two loadable segments that lie next to each other get one entry, and the new segment gets
     the entry of the second. Every byte is loaded where it was, and every note is still found.
     The two segments are allowed the same from then on. They are segments that cannot be
     written, at one distance from their file offsets and without zero-filled memory behind
     them: in a file as GNU ld writes it for x86-64, the read-only segment of the headers and
     the code behind it, which become one segment that is read and run (what linkers wrote
     before they kept the code apart).
  5. The note entry of the build ID, when every note entry holds one and no two segments can
     share an entry. `file`, `readelf` and a debugger still show the build ID; a program that
     looks its own build ID up while it runs does not find it, and truant warns. Few programs
     mind. Mesa's Vulkan drivers for Intel and for Nouveau do: they refuse to start without
     their build ID (`Failed to find build-id` is in the drivers; this was not tried, as it
     needs the hardware).
  6. In a file without notes, the table is moved into the new segment, with one entry more.
     Such an output needs Linux 5.18 or later to run (earlier kernels pass the loader a wrong
     address for the table), and GNU `strip` breaks it (see below); truant warns.

  Of the 11,199 programs and libraries for x86-64 and AArch64 on the system this was counted
  on, 4,762 give a note entry that nothing misses, 5,799 have two of their segments share an
  entry (most shared libraries: they have one note entry, the one of the build ID, and gave it
  up before), 4 have room behind their table, 605 give up the note entry of their build ID and
  29 have their table moved. The 605 are what lld links (Chromium, Firefox, the tools of LLVM,
  the runtime of .NET, Electron applications): lld begins every segment on a new page of
  memory and at the next byte of the file, so no two of them lie at one distance from their
  file offsets. A table does not grow out of what Linux starts: one of 73 entries cannot take
  another (up to Linux 6.16 the table of a program has to fit into a page of 4 KiB), nor can
  one of 1170 (no version starts a program whose table is longer than 64 KiB), nor one of
  0xfffe, the most the header of a file can count. Such a file is refused. A table that is
  over one of the first two limits already is the table of a library, and grows.
- The output file gets the permissions that the umask of the user leaves, like the output of
  a linker (755 under the usual umask, 700 under `umask 077`). When the output replaces a
  file, it keeps who may read and write that file, and whoever may read it may run it. Nothing
  else comes from the input or from a replaced file: not the set-user-ID and set-group-ID
  bits, not file capabilities or other extended attributes, not the owner.
- A rewritten ELF file can be stripped afterwards. The new segment has a section header
  (`.truant`), because `strip` and `objcopy` of GNU binutils copy a file section by section and
  leave out what no section describes; `llvm-strip` and `llvm-objcopy` work too. The exception is
  an output whose program header table was moved (the case above): binutils always writes the
  table behind the ELF header, where such a file has no room for it. `strip` then prints
  `section .truant lma ... adjusted`, reports success and leaves a file that does not run. Strip
  such a program before it is rewritten. `eu-strip` works as well. `dwz` refuses a rewritten
  file (`Allocatable section ... after non-allocatable ones`: the new section stands behind
  the debug sections), and UPX refuses a rewritten position-independent program
  (`bad PT_LOAD`); it packs a rewritten program with a fixed address or a static one, and that
  runs. Use these tools before the rewrite.
- Data that was appended to a program file is kept. An AppImage, a self-extracting archive, an
  installer and a script packed with its interpreter are a program with data behind it that no
  header describes, and the program finds that data from the end of its file, behind the end of
  its image (the section header table of an ELF file, the last section of a PE file), or at an
  offset it has stored. The rewrite adds its segment or sections behind the data, which keeps
  its offset, and repeats the data at the very end of the output, so that all three ways still
  lead to it. The output is larger by the size of that data. (None of the 11,662 ELF and 1,559
  PE files of the system this was tried on has appended data.) The certificate table of a
  signed PE file is not repeated; the signature of a rewritten file is no longer valid anyway.
  Mach-O files are not treated: a signed one cannot have appended data.
- Restartable sequences (`rseq(2)`) are left as they are. A program with a cache per CPU
  (tcmalloc, anything built on librseq) updates it in short sequences that the kernel does not
  let finish when it interrupts the thread inside one, and the kernel knows a sequence by its
  addresses: the descriptors in the section `__rseq_cs` of an ELF file. Three things are
  therefore not patched: the sequence, the instruction in front of it (it announces the
  sequence, and the kernel takes the announcement back when it interrupts the thread outside
  it), and the signature in front of the abort handler. The blocks of a sequence have no
  coverage of their own. A hook or a persistent address whose patch would reach into one of
  the three is refused on x86-64. On AArch64 it is not refused and must not be put there.
  (None of the 10,629 ELF files of the system this was tried on has such a section; the test
  program was written for it.)
- The cancellable system call of a C library is left as it is. In musl and in glibc (2.41 and
  later) every cancellable call (`read`, `accept`, `nanosleep`) goes through one small routine
  that looks at the cancellation flag of the thread and then makes the system call, and the
  handler of the cancellation signal asks whether the interrupted thread is in that routine.
  An instruction of it that runs in a trampoline is not in it for the handler: a thread
  cancelled at that moment makes its call and sleeps, for good when nothing else wakes it.
  (A thread that was cancelled at each instruction on its way into `read` in turn was left
  asleep at 15 of them with glibc 2.43 and at 17 with musl, in a rewritten static program; at
  none in the original, and at none now.) The routine is known by the symbols that mark it
  (`__cp_begin`, `__syscall_cancel_arch_start`) and, in a stripped file, by its shape: nine of
  the 11,119 x86-64 ELF files of the system this was tried on have code of that shape, the two
  C libraries and seven statically linked programs. A hook or a persistent address whose
  patch would reach into the routine is refused on x86-64. The AArch64 half follows the
  sources of the two libraries and was not run on hardware.
- The signal return trampoline of a C library keeps its bytes (x86-64). A signal handler
  returns into `mov $15, %rax; syscall`, and a debugger or the unwinder of GCC knows the
  signal frame by exactly those nine bytes when nothing else tells them (a stripped file;
  musl has no unwind information for the routine). With the patch that used to go over them, a
  debugger's backtrace out of a signal handler of a stripped static program went astray.
  The unwind record of such a routine (one under a CIE with `S`) may begin in front of it:
  glibc begins the record of `__restore_rt` one byte early, in the padding, for unwinders that
  look a return address up one byte in front of it. What the record covers is code, and no
  patch reaches over its start, but no function is taken to begin there and the code is not
  followed from there.
- An instruction that the loader relocates stays where it is. Code that is not
  position-independent has addresses in its instructions (`movabs $table, %rdx`). A library or
  a position-independent program made of such code carries the mark `DT_TEXTREL`, and the
  loader puts the real address into each of those instructions when it loads the file. The
  copy of such an instruction in a trampoline would keep the address the file was linked for,
  and the loader would write the real one over the patch (a library built that way crashed
  after the rewrite). Those instructions are left out of the patches, so some blocks of such a
  file have no coverage, and a hook whose patch would cover one is refused on x86-64. None of
  the 11,864 dynamically linked ELF files of the system this was tried on has a relocation in
  its code. On AArch64 the relocated words are literal pools; they are kept out of patches by
  the same rule, which was not run there.
- A table of trampolines that a program maps again at other addresses is left as it is.
  libffi, through which Python's `ctypes`, GObject and many language runtimes are called
  back, has the trampolines of its closures ready in its file: a page of them, every one the
  same few instructions, each reading where it goes to at a fixed distance from itself. When
  the trampolines of a page are used up, libffi maps that page of its file once more at
  another address. A patch in such a page is a branch to the added code, relative to where
  the branch stands, and in the second mapping it leads somewhere else. In the libffi of
  Debian for AArch64, 511 of the 512 trampolines began with such a branch after a rewrite:
  the first callback through a closure would have crashed (seen by decoding; not run on
  hardware). The libffi for x86-64 escaped it, because its trampolines begin with an
  instruction of four bytes; a table whose trampolines begin with a longer one did not (the
  test program died of a bus error). The table is known by its shape: a whole page that one
  piece of code fills by being repeated, where the piece reads at a distance from itself and
  leaves through a register or through memory. Nine of the 11,143 ELF files of the system
  this was tried on have such a page: libffi, Chromium and its driver, and six copies of
  libvips, which all carry libffi inside. Nothing else was taken for one: a Java runtime has
  pages of one and the same forwarding function, which are instrumented as before. The rule
  holds for ELF files and for arm64 Mach-O files, where libffi does the same with `vm_remap`.
  A hook or a persistent address whose patch would reach into the table is refused on x86-64.
  A single piece of code that a program copies to another place at run time has no such
  shape and is not recognised.
- A constant that the code reads out of its own text stays what it is (x86). A compiler
  keeps its constants out of the code; the code generator of V8 does not. A 64-bit constant
  that an earlier instruction of a builtin has as its operand is read from there by the
  later ones (`movabs $constant, %r12` first, and further down a load of the last eight
  bytes of that `movabs`), and the builtins are part of every program with V8 in it.
  Hand-written code keeps tables beside the routine that uses them. Under a patch such a
  read gets the bytes of a jump. The builtins are instrumented when the file names them as
  functions, which the Node of nodejs.org does and the stripped library of a distribution
  does not: with the 2,384 names of the official build put on the builtins of Debian's
  library (they are the same bytes), the rewritten Node died at start-up, and ran with this
  rule. (The builtins of V8 are left alone altogether now, for another reason: see the next
  point.) An instruction that reads from the text, at an address
  relative to itself or at a plain one, marks what it reads as data: no patch covers it, and
  a hook or a persistent address whose patch would is refused. That is so for ELF, PE and
  Mach-O, and in an ELF file also for an instruction in another code section that reads from
  `.text` (a program made for the purpose read the bytes of a jump where its constant had
  been). So does an instruction that reads through a register which was given an address
  of the text just before (`lea table(%rip), %rdx`, then `mov (%rdx,%rax,4), %eax`), and in
  code at a fixed address one that has such an address in its operand with an index and
  no other register (`mov table(,%rax,4), %eax`). Hand-written code keeps its jump tables and
  its constants that way, inside the function that uses them, where an address that code
  takes is otherwise that of a function. Of such a read only where it begins is known:
  nothing is patched from there to the end of the function it lies in (in a PE or Mach-O
  file, to the function that follows), and a hook there is refused. A function with its
  jump table inside it had the first entry of the table patched over, and the rewritten
  program died of a segmentation fault or did not end; one that read a constant from such
  a table printed another number and ended with status 0. On AArch64 a constant that an
  instruction loads from the text was kept out of patches already. On the system this was tried on, 23 of the 11,143 ELF files have code
  that reads its own text, and in 17 of them a patch lay over what is read: Chromium (165
  patches; the renderer of the rewritten browser crashed, and now it renders the page it is
  given as the original does), Qt's WebEngine and an Electron application, which have V8
  inside as well (111 and 161), the runtime of .NET (7), libx265 (6), the library of Firefox
  and of Thunderbird (3 each) and the ten tools of Valgrind (1 each). Not everything that is
  read is a constant: in Valgrind and in libx265 an instruction that is never run reads the
  first bytes of a function, and that function start gets no patch now. The reads of the
  .NET runtime are those of its stub templates, which are dealt with on their own (next).
- The builtins of V8 are left as they are. V8 compiles its builtins when it is built, and
  every program with V8 in it (Node, Chromium, Electron, Qt's WebEngine) carries their code
  in its text. V8 wants the code that it compiles at run time within the reach of a direct
  call from them, and where it cannot have its code range near them it puts the builtins
  into the code range instead: on Linux it opens its own file and maps their pages once
  more there, on macOS it has the kernel map them again, on Windows it copies them. A patch
  in a builtin is a jump to the added code, relative to where the jump stands, and from the
  second mapping it leads somewhere else. The Node of nodejs.org for x86-64 Linux is loaded
  at a fixed low address, where V8 never gets its code range near it: rewritten, Node 22
  and Node 24 died of a segmentation fault every time they were started (and ran when told
  to leave the builtins where they are, `--no-short-builtin-calls`; Node 18, whose V8 does
  not move them, ran). So did the Node 24 for Windows under Wine, where V8 copies them. A
  Node with V8 in a shared library has room near the library as a
  rule and died only when that room was taken (tried with the library of Debian, with
  names put on its builtins so that they were instrumented). On AArch64 a call reaches
  128 MiB, not 2 GiB, which leaves V8 little room for the other way, and in the build of
  Node for macOS on Apple silicon a rewrite put 20,503 patches into the builtins (seen in
  the file; nothing was run there). The builtins are found by what the file says about
  them, with or without symbols: behind the data
  that V8 keeps about them stand the size of their code and the size of that data, the data
  begins with a table of where each builtin lies and how long it is, and in the code there
  is padding behind each builtin where the table says. They were found, at the addresses
  that the symbols give where there are symbols, in the builds of Node 16, 18, 20, 22 and 24
  (V8 9.4 to 13.6: four layouts of the table), in Node 24 for Linux on both machines, for
  macOS and for Windows, in the Node library of Debian, in Chromium, in Qt's WebEngine and
  in an Electron application. Of the 11,682 ELF files for x86-64 and AArch64 on the system
  this was tried on, the rule finds builtins in eight, each a program with V8 in it
  (Chromium, the Node library, Qt's WebEngine, three Electron applications and two copies
  of the Chromium Embedded Framework), and in nothing else. No patch is put
  into them, a hook or a persistent address there is refused on x86-64, and they report no
  coverage: in the Node of nodejs.org that is one block in twenty (88,684 of 1,821,302).
  The five versions of Node for x86-64 Linux give the output of the original after the
  rewrite, and so does the Node for Windows under Wine.
  What the builtins read out of their own code (the point before) is inside them and needs
  no rule of its own any more.
- What a tool of Valgrind keeps for the program under it is left as it is. A tool of
  Valgrind (memcheck and the others) is a program of its own, and it carries a little code
  that it does not run itself: what a signal handler of the program under it returns
  through, and replacements for a few functions of the dynamic loader. The program under
  Valgrind runs that code where it lies and may go nowhere else in the tool, so with a
  patch there it was stopped at once ("Bad permissions for mapped region"): a rewritten
  memcheck could not start a program, because the loader of every program is given the
  replacement for `strlen`. Valgrind fences this code in with a page of invalid
  instructions on either side, and by those it is known in an ELF file: pages of `ud2`
  for x86-64, pages of the word `0xFFFFFFFF` for AArch64. A rewritten memcheck for x86-64
  now runs the test program and reports for it what the installed one reports, and a hook
  into this code is refused there. Of the 11,350 ELF files for x86-64 on the system this
  was tried on, the ten tools of Valgrind are the only ones with a page of `ud2`. The
  AArch64 side was only seen in a file and not run: the memcheck of Debian for arm64 is
  stripped, and a rewrite found nothing to patch in the 40 words of this code even before;
  with the names that a Valgrind built from its source has for these routines, 18 of the
  40 words became branches to the added code. A hook is not checked against this code on
  AArch64, and a Valgrind for macOS was not looked at.
- The runtime of .NET can be rewritten (`libcoreclr.so`, ELF for x86-64). It keeps
  templates of code in its text and copies them to other places when it starts: the write
  barriers of the garbage collector, into which it writes the bounds of the heap over
  64-bit placeholders that it expects to find in the copy, and the stubs through which
  methods are called, a few instructions that take what they need from a page of data at a
  fixed distance. A template with a patch in it is copied with the patch, which leads
  nowhere from the copy, and a placeholder under a patch is gone: every program stopped at
  start-up with a failed assertion (`0xf0f0f0f0f0f0f0f0 ==
  *(UINT64*)m_pRegionToGenTableImmediate`). And like the Go runtime it knows some of its
  code by address: a write barrier that is handed a null reference stores through it, and
  the fault becomes a `NullReferenceException` only if it happened inside the helper; an
  instruction of the helper that ran in a trampoline was not inside it, and the program
  died of the fault. In a file that is the runtime, the functions that hold a placeholder
  or read the text at a distance are left as they are (15 in the runtime this was tried
  with), no instruction that can fault is moved (which costs 8% of the blocks there), and a
  hook into a template is refused. An instruction can fault when it addresses memory through
  a register that may hold anything: the stack pointer never does, and neither does RBP in
  this runtime, which is built with a frame in every function; R14 is a register like the
  others in its code. The runtime is the library that calls itself
  `libcoreclr.so` or defines `coreclr_initialize`, and it is also every "single-file"
  application: there the runtime is linked into the program, which has no name of a library
  and offers no function to a host, and is known by the data that a debugger finds a
  runtime by (`g_dacTable`, `DotNetRuntimeContractDescriptor`, `DotNetRuntimeInfo`). Tried
  with .NET 10.0.15: with `libcoreclr.so`, the compiler `libclrjit.so` and the native parts
  of the class library rewritten, a test program gives the output it gave before (objects,
  interface calls, exceptions, threads, tasks, a collection, and null references found in
  six ways), and the .NET SDK builds a project on that runtime; the same program published
  as a single file of 74 MB gives that output after the rewrite of the file. The runtime of
  8.0.26 as Alpine Linux builds it (linked against musl, and not stripped) stopped with the
  same assertion before and runs the program now, with all its native files rewritten: the
  runtime, the compiler, the host, the collector. Both were also run with the collector for
  servers, and with `DOTNET_EnableWriteXorExecute=0`, where the runtime patches its write
  barrier in place and copies nothing. Other versions were not tried. The runtime for
  AArch64, and the one in a PE or Mach-O file (`coreclr.dll`,
  `libcoreclr.dylib`, a single-file application for Windows or macOS), is refused with the
  reason: its templates are not recognised there, and a rewritten one would not start.
- A .NET program compiled ahead of time ("Native AOT") keeps its faults where they are. Such
  a program is machine code with another, smaller runtime linked in, and that runtime knows
  a fault by its address as well: a reference is stored through a helper, a store through a
  null reference faults inside the helper, and the runtime throws a `NullReferenceException`
  only when the address of the fault is one of the places it knows. With the store displaced
  into a trampoline, the rewritten program died of a segmentation fault where the original
  caught the exception. The program is known by the symbol that a debugger finds its runtime
  by (`DotNetRuntimeDebugHeader`), in ELF, PE and Mach-O files, and no instruction of it that
  can fault is moved, as in a Go program. What a register holds is another matter than there:
  R14 and x28 may hold anything in this code, and so may RBP in a file for Windows, where the
  compiler uses it like any other register in a function that needs no frame pointer. Tried on x86-64 Linux with the compiler of .NET
  10.0.14: the test program gives the output it gave before. For AArch64, Windows and macOS
  the same rule is applied and nothing was run. What was compiled from the program itself
  lies in a section of its own (`__managedcode`) and is not instrumented (see below): the
  coverage of such a program is the coverage of its runtime.
- Tracing probes (SDT, USDT) stay usable. A probe is a NOP in the code and a note in
  `.note.stapsdt` that says where it is; `perf`, bpftrace and SystemTap put a breakpoint over
  the NOP while the program is traced. No coverage patch reaches over a probe: on x86-64 a
  block ends in front of one, and on AArch64 a patch is one instruction. A hook or a
  persistent address whose patch covers a probe is not refused (the
  first five bytes of `pthread_cond_broadcast` of glibc do): the rewrite warns, and that
  probe must not be traced in the rewritten file. (On the system this was tried on, 121 of
  the 1,936 probes in 93 files lay in the address of a patch before, in 87 of the files: four
  of the 77 probes of the C library, and `libstdcxx:catch` in every program that has the C++
  runtime linked in. All 1,936 are the NOP they were now.) The AArch64 half was not run on
  hardware. The DTrace probes of a Mach-O file are not looked at.
- The rewritten ELF file is no longer marked as compatible with the control-flow protections
  that its code can no longer run under: IBT and the shadow stack on x86-64, BTI and GCS on
  AArch64. The loader then leaves them off for the program. (A patched landing pad is a plain
  jump, and a displaced call does not push the return address a shadow stack expects.) The PAC
  mark of an AArch64 file stays; return addresses are still signed and checked.
- The added code must be within reach of the code it patches: 2 GiB on x86-64, and 128 MiB on
  AArch64, where a patch is a single `b` instruction. A program with more `.bss` or data than that
  between its code and the end of the image is refused with an explanation (on AArch64 a program
  whose code is only partly out of reach is rewritten, and the blocks that are too far are skipped).
  A big AArch64 file does this to itself: the code added to a library of 143 MB is 131 MB long,
  and two thirds of its blocks were out of reach of it. The count of skipped blocks is reported,
  and the first twenty are named in warnings (all of them with `--verbose`): a warning for each
  was a million and a half lines, a third of a gigabyte, for one rewrite of Node.
- Only the code in the section called `.text` is instrumented. An ELF file can keep code
  elsewhere: BOLT puts the parts of functions that seldom run into `.text.cold` and `.text.warm`
  and leaves what it did not move in `.bolt.org.text`; a link with `-z keep-text-section-prefix`
  keeps `.text.unlikely`, `.text.hot` and `.text.startup` apart; the compiler that makes
  machine code of a .NET program ahead of time puts all of it into `__managedcode`; a program
  can name a section itself. truant says how much such code a file has and where (as a warning
  when it is a twentieth of `.text` or more). That code reports no coverage. It is read all the
  same: the places where it branches into `.text` and the addresses of `.text` that it takes are
  found, a jump table is read on over its entries for the other sections, and no patch is put
  across any of them. Only what it branches to or calls is code for certain; an address that it
  takes is that of a function or of a table, as in `.text` itself. In the two big libraries of
  the Rust compiler, which BOLT has laid out, three quarters and more of the code are outside
  `.text`.
- A patch does not have to stand at the start of its block. A window is refused when its bytes
  would contain a `call` that is not its last instruction, and, in a function with an indirect
  jump whose targets cannot be worked out, when it covers more than one instruction (it could
  swallow a jump target). The next instructions of the block are then tried, as long as
  everything before them falls through to them: in such a function the patch goes to the first
  instruction of five bytes or more. A block is skipped when no place in it will do, and the
  skipped count is reported.
- The targets of an indirect jump are those of the table the jump is made from (x86 and
  x86-64). From the jump the instructions are followed back to the one that read the entry,
  and from the register it read through to the `lea` that took the address of the table,
  along every way into the place that is known: the instruction in front, the jumps to it,
  and the jumps through tables that are already read (code that jumps through its table
  again at the end of every case is resolved that way). A place whose address the code
  takes, and one that code in another section jumps to, calls or names, is come to with
  values that are not known, like a place that the file says is entered: the way back ends
  there. No other `lea` counts, however near:
  a tail call through a pointer used to count as resolved when a table of some other jump
  stood nearby. A table ends at the first entry that names no instruction, and where another
  table begins. A jump whose table is not found has targets that are not known, and its
  function is patched one instruction at a time, as above. A jump through a pointer that lies
  in the frame of the function (`jmp *0x30(%rsp)`) is such a jump, and no tail call: clang
  looks the target of a `switch` up once, in front of a loop in which the value does not
  change, keeps it in the frame and jumps through that slot inside the loop, and the table is
  not found from there.
  The tables that the Microsoft compiler makes for a `switch` in 64-bit code hold offsets
  from where the image is loaded. A jump is made from such a table by the same rule: the
  entry has to be added to a register that holds that address, on every way to the jump.
  (There the instructions in front of the jump used to decide alone, whatever led from
  them to it. Two such tables that share one jump, as a compiler leaves them that has
  merged the ends of two switches, counted as one table, the one read in front of the
  jump. A case of the other lay two bytes into a block, and the rewritten program died of
  a page fault under Wine.) A table of that kind in the text itself, where that compiler
  puts it, is kept clear of up to the function that follows; what it names are places where
  blocks begin, and its jump has targets that are not known. Such a table is known by
  whatever reads it: an instruction that reads with an index at a displacement which,
  counted from where the image is loaded, is a place in the text where the RVA of an
  instruction stands. (Only a load in the instructions in front of a jump used to count.
  Where two switches share a jump, the load of the second stands elsewhere; a patch was
  written over the first entry of its table, and the rewritten program did not end.)
  Two things are taken on trust there. Every call is taken to come back, and the one that
  reports an error and ends the program does not: the way back through it leads to values
  that never get to the jump. So where the address of a table does reach a jump, whatever
  else is found at a call or behind one is disregarded (the address of another table is
  not). That is right for what compilers write, where the table of a switch is a constant
  of the program. It would be wrong for hand-written code that exchanges a table of offsets
  at run time and has a call on the way to the jump. And the start of the cold part of a
  function (`.cold`) counts as a place that anything may enter: a jump whose way back leads
  through one stays unresolved.
- A function with such a jump is patched one instruction at a time in all of its parts. A
  compiler splits a function into the part that runs and the part that seldom does (`f` and
  `f.cold` with GCC and LLVM; BOLT does it to whole programs), and each part has its own symbol
  and its own entry in the unwind tables: two functions, to whoever reads those. A jump table of
  the function names places in both. The parts are found by their names, where the file has
  names (`f.cold`, `f.cold.N` and `f.warm`, and the `f.__part.N` and `f.eh` of a compiler that
  lays out basic blocks one by one); by a jump from one range into the interior of another, which
  compilers write only between the parts of one function; and by a jump to the start of a range
  that nothing refers to as to a function (nothing calls it, nothing in the data points at it,
  the code does not take its address, the file does not export it). A jump through a table that
  was read is a jump to every place the table names, for these rules: the second part of a
  function can be reached through such a table alone, and have a jump of its own whose targets
  are not known and lie in the first. A range that is no function, and that no function leads
  to in these
  ways, may be a part of any function, reached through a table alone: it is patched one
  instruction at a time whenever the file has a jump whose targets are not known. That two
  such ranges are joined with each other says nothing of whose parts they are (a function in
  three parts has two that only its table leads to), and a range that jumps to the start of
  another is not accounted for by that. What makes a function of a range (a call of its start)
  and what leads to it (a jump, a case of a table) counts only where it is read in code that
  is certain: in what the file names as a function, and in a file that names few functions in
  what its known entries lead to. A code section is decoded from end to end, and a constant
  between two functions that reads as a call of a part made a function of it. A jump joins two
  ranges wherever it is read: that only adds to what is patched one instruction at a time.
  That is so for ELF files on x86-64; in PE and Mach-O files only the jump into the interior
  counts, and no table does.
  The parts need not lie in one section. Where BOLT, or a link with
  `-z keep-text-section-prefix`, has put the part that seldom runs into a section of its own,
  the ranges of that section are joined with those of `.text` by the same rules: its jumps, its
  calls, the addresses it takes and its names count like those of `.text`. A jump through a
  table that stands there has targets that are not known, always: no table is resolved in code
  that is not patched (the tables named in front of such a jump are read, which keeps the
  patches clear of what they name and does not say that the jump goes nowhere else). So a
  function of `.text` with a switch in its other part is patched one instruction at a time.
  That costs one block in a hundred in the library of the Rust compiler that BOLT has laid out
  (1,174,778 to 1,162,407; the functions patched that way go from 76 to 1,297) and two in a
  hundred in its copy of LLVM (624,106 to 612,045), and nothing in a file that has all its
  code in `.text`. Before it, a function whose dispatch stood in the other section, with a
  case two bytes into a block of `.text`, crashed after the rewrite.
  The rule for one section costs between nothing and six blocks in a thousand in the thirteen
  programs it was measured on: 43,307 to 43,049 in tmux, where the ranges that nothing refers to
  are functions that nothing uses; 234,517 to 234,339 in python3; 1,174,805 to 1,174,778 in the
  library of the Rust compiler that BOLT has laid out. Before it, a function in two parts whose
  table named a place in the second crashed after the rewrite, whichever of these ways the parts
  could be told by.
- A place in the code that the data of an ELF file points at is kept whole (x86-64): no patch
  lies across it. A file at a fixed address has such pointers as they are, and every word of
  its data is looked at: also the data that is only read, where it lies in the segment of the
  code (which is where a linker puts it that does not keep the two apart, as none did once and
  as `-z noseparate-code` still asks for; a program linked so, with its table of handlers
  there, crashed after the rewrite). A position-independent file has a relocation for each,
  and both of its tables are read: the
  one with an entry for every pointer (`.rela.dyn`), and the packed one that only says which
  words the loader adds to (`.relr.dyn`, which `-z pack-relative-relocs` makes; the C library
  is linked so, and so is most of Android and of ChromeOS). The packed table was not read at
  first. A program that calls its handlers through a table of pointers, linked that way,
  crashed after the rewrite: a handler began two bytes into a patch. A packed relocation in the
  code itself keeps its instruction where it is, like every relocation there (see "An
  instruction that the loader relocates" above).
- A block that is shorter than the five bytes of a patch gets none and reports no coverage of
  its own (x86 and x86-64; on AArch64 a patch is one instruction). That is between a twentieth
  and a tenth of the blocks of the programs this was measured on: 8% in git, cargo and the
  library of Node, 5% in python3, 10% in the C library. Most of them are two to four bytes
  long. The rewrite says how many there are and how long.
- On AArch64 a patch takes the place of one instruction, whatever the instruction is, and
  every other word of the code stays where it was. So nothing that comes into the code can
  find a patch in its way, known to the rewrite or not: the case of a `switch` (no jump table
  is read on AArch64), a label whose address the program keeps, a return address, the code
  of another section. An `adrp` was the one exception at first: it went to the trampoline
  together with the instruction behind it, which uses its page address, and padding took the
  place of that one. That needed a rule for everything that may stand or arrive behind an
  `adrp` (a word of data, a literal, a trap, a tracing probe, the start of a restartable
  sequence, a branch from another section), and the rules did not know of jump tables. A
  program for macOS (clang `-Oz`, one of a hundred programs that a run of the CI made at
  random) had a `switch` with a case that begins right behind an `adrp`: the compiler had the
  page address in a register on that path already. The case ran the padding where its load
  had been, and the program went to its end with another sum and another exit status,
  without a crash. An `adrp` is displaced alone now, computed again for the place it runs at.
- A block of AArch64 code that begins with an `adr`, or with a load of a general register
  from a literal, gets its patch in a program of any size. Each of the two names a place
  within 1 MiB of itself, and the trampoline of a block lies behind the whole file: in a
  program of more than a megabyte such a block had no trampoline and reported no coverage.
  That was up to five blocks in sixteen of forty programs and libraries of Debian for AArch64
  (every one an `adr`), and a dozen in a Go program (loads from a literal, in the assembly of
  its runtime). In the trampoline the address is made with an `adrp` and an `add` in the
  register that the instruction writes anyway, and a load goes through that register. What
  stays out of reach has no register for the address (a load of a vector register from a
  literal, a prefetch) or is a `b` whose target is further from the trampoline than a branch
  goes: such blocks are skipped and counted, as before.
- An instruction that only traps stays where it is, and what stands behind it is code only as
  far as something is known to lead there (x86 and x86-64, in ELF, PE and Mach-O files).
  `ud2`, `int3`, `hlt` and their like (`ud0`, `ud1`, `int1`, `into`, and a software interrupt
  other than the old system call `int $0x80`) are put into code on purpose: for a state that
  must never be reached, and by some runtimes for an error that the program goes on from. What
  handles the trap is told the address at which it happened. It may look that address up in a
  table, or read a code for the reason that was put behind the instruction, and step over
  both. So no patch takes such an instruction along into a trampoline, where it would trap at
  another address: a block with fewer than five bytes in front of one gets no patch.
  And what stands behind such an instruction is the start of a block only if something names
  it: a jump or a call, a table that was read, a symbol or an unwind table, a landing pad, a
  pointer in the data, an address that the code takes. Nothing runs on into it, and where
  nothing leads to it either it may be data that goes with the trap. Data decodes as
  instructions that it is not: a return among them makes the place behind it look like the
  start of a block, and a `nop` among them makes the place behind it look like one that is
  jumped to, as the first instruction behind padding is. So nothing is patched from behind
  the trap up to the next place that something names. One kind of trap is left out of this:
  an `int3` that nothing gets to (the instruction in front of it does not run on into it, and
  nothing names it). The Microsoft compiler and the linkers of LLVM and of Go fill the space
  between two functions with those, and the function behind them is patched whether anything
  names it or not. The rewrite says how many blocks it left alone for this.
  The patch of a hook, and of the entry of persistent mode, is put where its user says. One
  that would take in such an instruction is refused when the instruction runs once the first
  instruction of the patch does: the `ud2` at the end of a straight line of code is such a
  one, the padding behind a function that is shorter than the patch is not.
  In AArch64 code the words that only trap are `brk`, `hlt` and `udf`, and a patch is one
  instruction there. A block that begins with such a word gets no patch, and a hook or the
  entry of persistent mode on one is refused. What stands behind such a word needs no rule
  there: it begins a block only where a branch or a name says so.
  A test program with five such traps, each with a byte or two behind it that its handler
  reads, printed nothing and ended with status 3 after a rewrite, and with a hook that does
  nothing on one of the five functions as well; it prints its five results and the five
  bytes now, and such a hook is refused.
  What it costs was counted on the files that the other rules were counted on. In the C, C++
  and Rust programs for Linux it is the padding behind a `ud2` (a NOP that had a patch and
  never ran) and code that nothing can reach: one to five blocks in libc, python3, perl, bash,
  sqlite3, tmux, gawk and libcrypto, none in git, ripgrep, zsh and the library of the Rust
  compiler. In the LLVM library it is 12 of 610,532 blocks: code behind a `ud2` in functions
  with a jump whose targets are not known. In a Go program it is 28 to 30 blocks, 27 of them
  in the routines through which a debugger calls a function of the program: they stop at a
  breakpoint after each step. Of twenty-two files of the Microsoft compiler eighteen lose no
  patch. The others lose 2 of 87,972 blocks (`clrjit.dll`), 2 of 334 (a launcher: the blocks
  in front of a `__fastfail`, which are too short without it), 43 of 16,786 (`msquic.dll`: 36
  of them are what follows a failed assertion, which is a call that logs it, `int $0x2c`, and
  the code that a debugger would go on with) and 52 of 89,434
  (`Microsoft.DiaSymReader.Native.amd64.dll`). Of those 52, 43 are places that only the
  unwinder leads to when an exception is thrown (17 where a function goes on behind a `catch`,
  26 small routines that destroy an object on the way), 4 follow such a place, and 5 stand in
  front of a `__fastfail`. The Microsoft compiler names the places of the unwinder in data that
  is not read (see [Known limitations](#known-limitations)), and it puts an `int3` behind a
  call that does not return, such as the one that throws: where such a place stands behind
  that `int3` it reports no coverage. Of the libraries of Wine, none of the fourteen largest
  64-bit ones loses a patch, and six of the fourteen largest 32-bit ones lose one or two; in
  the 32-bit `kernelbase.dll` 104 patches on padding (a `lea` that does nothing in front of an
  `int3`) are gone.
- Only what a file names as a function is instrumented, where the file names its functions. An
  ELF file says where its functions are through its unwind tables (`.eh_frame`, which a stripped
  file keeps) and through its function symbols. When these cover at least half of the text, what
  lies between them is left alone: padding, hand-written assembly that has neither unwind
  information nor a symbol, and data. Assembly sources keep constant tables and strings in the
  text, their bytes decode as instructions, and a rewrite that takes them for code overwrites
  them (in the libcrypto of one distribution that hit SHA-256 and SHA-512 round constants on
  AArch64 and the strings of `RC4_options()` on x86-64). A file that names less than half of its
  text (a stripped program that was built without unwind tables) says too little for that
  rule: see the next point for x86-64. (A stripped Go program names its functions through the
  table of its runtime: see [Go programs](#go-programs).) On AArch64 such a file leaves no
  choice but to go by its bytes, and data in its text that decodes as code can still be
  patched; a word that an instruction loads as a literal is never patched, and in a file that
  names little a block that runs into a word that is no instruction is not either. In an arm64
  Mach-O file the data-in-code table says where the jump tables are. The rule is not applied to
  PE files, which have no table that names every function; data in their text is recognised
  from symbols, relocations and jump tables.
- In an ELF file for x86-64 that names less than half of its text, only what the known entries
  lead to is taken for code. Entered for certain are the entry point, what a symbol or an
  unwind table does name, landing pads, the places that the code of other sections branches to
  or calls, and tracing probes. From them an instruction is reached when the one in front of it
  runs on into it, when a reached instruction branches to it or calls it, and when a reached
  jump goes to it through a table. What nothing leads to is left as it is and reports no
  coverage.
  - An address that the code takes, in the text or in another code section (`lea`, and in a program
    at a fixed address a `mov` or `push` of a number that is an address of the text), or that the
    data of the file holds (a pointer, a relocation, a symbol without a type) is the address of a
    function in most cases: `main`, which the start-up code hands to the C library, a callback, a
    function literal. It can be that of a table in the text as well. It leads on when what it leads
    to passes for code. It does not pass when the code reads memory through the address right away,
    or reads what lies there; when what lies there decodes as something that the code of a program
    does not contain (an instruction for the kernel alone or for ports, a far jump, two zero bytes)
    or runs on into bytes that are no instruction; when it jumps to or calls a place where no
    instruction begins or that is not code of the file; or when it lies across a place that is known
    to be entered. (What another code section takes the address of was entered for certain once,
    like what it branches to: a table in the text that only such code read was taken for code that
    runs, and a patch went over it.)
  - The rewrite says how much of the text it takes for code (`... is taken for code (N of M
    bytes)`), how many such addresses led on and how many did not, and it warns when less than
    half of the text is reached. In `busybox` 99% of the text is reached (24,554 blocks, of
    24,780 when every byte is taken for code), in `bun` 98% (2,040,009 of 2,079,047), in a
    static program with musl that was built without unwind tables 92% (792 of 936 blocks;
    without the addresses that the code takes it would be 108, because nothing calls `main`).
  - The reason: JavaScriptCore keeps the number of every operation of its interpreter in the
    four bytes in front of the routine for it, and reaches the routines through a table that it
    fills when it starts. With every byte of the text taken for code, those numbers were decoded
    as instructions that run on into the routine, and a patch landed in the middle of the
    routine's first instruction: a rewritten `bun` died at its first line of JavaScript.
- The finished plan of patches is looked at a second time (x86 and x86-64, in ELF, PE and Mach-O
  files). The patches go where the linear sweep has the start of a block, and the sweep decodes
  every byte of the text. A byte of data inside a function, which the code jumps over, is
  decoded with the code; what follows it is decoded out of step until the sweep happens to meet
  the real instructions again, and out of step a block can begin in the middle of a real
  instruction. So the code is followed once more from the entries that are certain (what runs
  on, what is jumped to and what is called; nothing else is decoded), and a patch whose first
  or last displaced byte lies inside an instruction found that way, or that lies over a place
  the code jumps to, is withdrawn with a warning (`N patch(es) withdrawn: ...`). The block
  reports no coverage, and the code stays what it was. In a program with one such byte in a
  function, a patch went over the number that a `mov` loads, and the rewritten program
  computed something else. Of the 11,199 programs and libraries of the system this was counted
  on, two have patches withdrawn: one program (1 patch) and a prebuilt image library (211
  patches). In the library they are in the cleanup code of C++ exceptions: one byte of padding
  follows a call that does not return, the sweep decodes from that byte, and a block that it
  planned behind it began inside an instruction of the cleanup code that comes next (191 of the
  211 lie within five bytes of such a byte, the others further on in the same stretches).
- The coverage code runs on the stack of the program: at every block it uses 152 bytes below the
  stack pointer on x86-64 (it steps over the 128 bytes of the red zone first) and 32 bytes on
  AArch64 (96 in a Go program, see below).
- The previous-location value that turns blocks into edges is one variable for the whole process.
  Threads that run at the same time mix their edges, so a program with several busy threads
  gives a coverage map that changes from run to run.

### Go programs

A program built by the Go toolchain is recognised by the header of the build information that
its linker puts into every file (the marker that the header begins with is not enough: a program
that looks for such headers has the marker in its own data, and truant took itself for a Go
program), and gets two things a C program does not need:

- An instruction that can fault on a nil pointer stays where it is. The Go runtime turns such a
  fault into a panic that the program may recover from, and it has to find the faulting
  instruction in the tables of the program to do so. The patch of a block goes to the first place
  in the block where it moves no such instruction, and a block without such a place is not
  instrumented (3 to 7% of the blocks in the programs measured). A block that panics before its
  patch is reached is not counted for that execution. An instruction can fault when it
  addresses memory through a register that may hold anything. The stack pointer never does,
  and neither does the register in which compiled Go code keeps the running goroutine: x28 on
  AArch64, and R14 on x86-64 from Go 1.17 on. truant knows Go 1.18 and later by the form of
  the build information; in an older program R14 counts as a register like the others, which
  costs a program of Go 1.17 patches at the start of its functions and nothing else. The frame
  pointer of x86 code is a register like the others here: a routine written in assembly may
  keep any pointer in it (the block function of MD5 in the Go library keeps its digest
  there), and code for 32-bit x86 has no frame pointer at all. One thing is not told apart: a
  routine written in assembly for x86-64 may use R14 as it likes, and a load through it there
  is taken for one through the goroutine.
- On AArch64 the coverage code steps over 64 bytes below the stack pointer before it saves its
  registers. Go code keeps live data there (the saved frame pointer of every function), which C
  code on Linux never does.

A stripped Go program has no symbols and no unwind tables, and still says where its functions
are: the runtime keeps a table of all of them for its stack traces (`.gopclntab` in an ELF
file), and truant reads it (the layouts of Go 1.2, 1.16, 1.18 and 1.20, which is the current
one). Since Go 1.18 the table holds distances from the start of the Go text. Where that is,
the table itself says up to Go 1.25; later the module data of the runtime says it, which is
found through the address of the table (in the data of the file, or in its relocations when the
file is position independent). A start is believed when the functions lie in the text in order,
at multiples of sixteen, and most of them behind the padding that the Go linker puts between two
functions: four in five in a program for x86-64, where one function in 32 ends exactly where the
next begins, and one in two in a program for AArch64, where one in four does.
Without the table, one jump of the runtime whose targets are not known made every patch of a
stripped program a patch of a single instruction: `gh` has 665,457 instrumented blocks with it
and had 537,533, `fzf` 104,304 and 82,540. The table is read from ELF files only; a stripped Go
program in a PE or Mach-O file is swept as before.

What was run: programs with goroutines, forced garbage collection, growing stacks and recovered
panics, as ELF files on x86-64 and on AArch64 hardware (with symbols, stripped, PIE and
unoptimised), and as Windows programs for amd64 and 386 under Wine. Go programs in Mach-O files
get the same treatment and were not run: they are rewritten (arm64 and amd64), and what comes out
is read again without complaint by truant and by LLVM's tools.

What to expect:

- The Go runtime runs threads of its own from the start, so the coverage map of a Go program is
  not stable (see the note on threads above). With afl-fuzz on a small JSON reader, about 4% of
  the edges of one execution differed in the next with the same input, afl-fuzz reported a
  stability of 1 to 3%, and the queue filled with inputs that differed by such edges only.
  `GOMAXPROCS=1` did not change that. With `--persistent-addr` at `main.main` the stability was
  81% in the one run made: the forkserver then forks after the runtime has started, and the
  child has only the thread that forked. The same is the reason for caution: a Go runtime that
  has lost its other threads is not something Go promises to work, and it was only seen to work
  on that one small program.
- Hooks are not reliable in a Go program, and truant warns when it applies one. The hook code
  runs on the stack of the goroutine before the hooked function has checked that there is room
  on it, and it needs more than Go guarantees at that point. Measured on x86-64 with a handler
  that does nothing: a `pre` or `post` hook on a recursive function ended the program with a
  fatal error of the Go runtime as soon as the stack had to grow, and a `return` hook as soon as
  the runtime walked the stack (the return address it finds there is not in the program's
  tables). Hooks on a function that is only called near the top of a stack worked. On AArch64
  the hook code and the persistent-mode wrapper in addition save their registers right below
  the stack pointer, over the frame pointer the caller keeps there.
- `--heap-san` and `--sidecar-san` have nothing to work on: a Go program does not allocate
  with `malloc`. On a statically linked Go program, which is what the Go toolchain builds
  without cgo, both are refused.
- A Go program in FIPS 140 mode (`GODEBUG=fips140=on`, or built to run that way; Go 1.24 and
  later) checks itself at its start. It makes a sum over the code and the data of its
  cryptographic module, from its memory, compares it with the one that its linker stored, and
  ends with `fips140: verification mismatch` if the two differ. A patch in that code changes
  the sum, and a rewritten program ended there. The Go linker makes the sum when it has
  written the file, from the file. The rewrite is one more step that changes the code, and it
  makes the sum again in the same way when its patches are written, and says so. It does that
  only where it reads the record as the linker wrote it: where the sum of the file as it came,
  made that way, is the one in the record. That was so in every Go program that was looked
  at (eight for Linux, with and without C code, and builds for Windows and macOS for both
  machines). Where it is not, the rewrite warns, and the program ends at its start in that
  mode as before. Mind what this means: the rewritten program passes its own check with code
  that its linker did not make. The check then says that the file is as the last tool left
  it, not that it holds the module that was validated.

### Heap sanitiser

Catches heap buffer overflow, use-after-free, and double-free:

```sh
# ELF: generates a companion .so loaded via LD_PRELOAD
truant target -o target_san --heap-san
LD_PRELOAD=./target_san.heap_san.so ./target_san

# PE: companion DLL injected via IAT (loaded automatically)
truant target.exe -o target_san.exe --heap-san
# target_san.exe.heap_san.dll is generated alongside
```

Every block gets its own mapping with an inaccessible guard page behind it; the bytes between the
end of the block and the guard page hold a canary that is checked on `free` and `realloc`, so an
overflow of a single byte is reported whatever the block size. Freed blocks stay inaccessible in a
quarantine of at most 4096 blocks and 64 MiB (`TRUANT_HEAP_SAN_QUARANTINE_ENTRIES`,
`TRUANT_HEAP_SAN_QUARANTINE_BYTES`, the latter with an optional `K`, `M` or `G`), after which the
oldest are unmapped. Truant prints the command line to run the result with; the paths in it are
absolute.

Not supported, and refused with an explanation:

- `--heap-san` on a statically linked AArch64 ELF, on a shared library, ELF or Mach-O (use it on
  the executable that loads the library: the sanitiser covers every library in the process), and
  on a statically linked program in which `malloc` and `free` are not found. In a static program
  the sanitiser is put around the program's own allocator, which is found by its symbols, and in a
  stripped program by traces that not every C library leaves: rewrite a static program before it
  is stripped.
- `--sidecar-san` on a PE file, on a shared library, and on a statically linked program (the
  sidecar sanitiser is a preload library, and needs a dynamic loader to load it).

## Platform support

| Feature | ELF (Linux) | Mach-O (macOS) | PE64 (Windows) | PE32 (Windows) |
|---------|:-----------:|:--------------:|:--------------:|:--------------:|
| Pre/post/replace hooks | x | x | x | x |
| Return hooks | x | x | x | x |
| Conditional hooks | x | x | x | x |
| Hook chaining | x | x | x | x |
| Runtime toggle | x | x | x | x |
| Library handler hooks | x | x | x | x |
| Coverage instrumentation | x | x | x | x |
| Persistent mode | x | x | (x) | - |
| Heap sanitiser | x | x | x | x |
| Sidecar sanitiser | x | x | - | - |
| Forkserver | x | x | - | - |
| AArch64 | x | x | - | - |

`(x)`: see the first entry under [Known limitations](#known-limitations).

What is rewritten is machine code. A .NET assembly is a PE file by its headers, but its methods
are bytecode that the .NET runtime compiles while the program runs; such a file is refused with
that explanation (it used to be read as x86 code). A program for firmware is a PE file too (the
Linux kernel image with its EFI stub, a boot loader, a firmware driver): it runs without an
operating system, the code that a rewrite adds calls Windows, and it is refused with that reason
(`truant vmlinuz` used to report 8,109 instrumented blocks). A native image (a driver, subsystem
1) is rewritten with a warning: on Windows it cannot import kernel32.dll, under Wine it runs in
an ordinary process. An ELF file can be a program for FreeBSD, NetBSD, OpenBSD or Solaris
(packages ship native modules for every system): the code that a rewrite adds makes the system
calls of Linux, so such a file is refused when its header or the interpreter it names says what
it is for. A statically linked NetBSD or OpenBSD program says neither and is not recognised. A
Mach-O file that is an object file, a core dump, a file of debug symbols or a kernel extension
is refused with what it is: only a program, a library and a bundle run in a process.

## Known limitations

What is known not to work, or has not been run where it would have to run:

- **Persistent mode on Windows.** `--persistent-addr` is refused for a 32-bit PE file, because the
  wrapper that would be generated for it does not work. For a 64-bit PE file the wrapper is
  generated and truant warns: the rewritten program fails when no fuzzer drives it, and the
  function does not get its original arguments in every iteration, so only a function that takes
  no arguments is safe to use.
- **Start-up code on macOS.** The code that is added to a Mach-O file to run before the program
  (it attaches the coverage map, and it is where the forkserver and the persistent-mode loop live)
  has defects that were found by review and are not fixed, on arm64 in particular. What has been
  run on macOS is in the next entry: programs with coverage that no fuzzer drives. The forkserver
  and `--persistent-addr` have not been run there with a fuzzer: treat them as experimental.
  The greeting that tells AFL++ the size of the coverage map (see
  [Coverage instrumentation](#coverage-instrumentation)) was added for ELF only; the Mach-O
  start-up code is as it was.
  Hooks without coverage (`--no-coverage`) add no start-up code; that combination on a file with
  chained fixups is tested for one kind of hook only.
- **Mach-O is run in the CI only.** Elsewhere the Mach-O output is checked by decoding it and
  against synthetic files; nothing was run on a Mac while this was written. The CI job on
  `macos-latest` (Apple's processor) runs rewritten programs: ones made at random, with coverage
  and with hooks, for arm64 and, through Rosetta, for x86-64; the x86-64 slices of nineteen
  programs of the system; a Go program. The first rewritten files for x86-64 that were run there
  (December 2026) did not start, any of them; that is fixed (see "Mach-O details": `LC_UUID`
  stays, and the header keeps room for the command of the signature). Not run: a Mac with an
  Intel processor, a slice for arm64e, a rewritten dylib that a program loads, and AFL++ on macOS.
- **A hook on an AArch64 function that begins with a conditional branch.** The instruction that a
  hook displaces is moved into the hook's code. A `tbz` or `tbnz` reaches 32 KiB and a `cbz`,
  `cbnz` or `b.cond` 1 MiB: where the hook's code lies farther than that from the target of the
  branch, the hook is refused ("TBZ/TBNZ relocation out of range"), and `--dry-run` says so
  beforehand. Compilers begin a function this way when its first statement tests an argument: of
  the builds for AArch64 that the CI makes at random, about four in ten have such a function. The
  coverage patches have no such limit.
- **AArch64 Linux has been run on one machine** (Debian sid, a processor that enforces BTI and has
  pointer authentication, 4 KiB pages). The whole test suite passed there when the AArch64 work
  was done; the tests added since were run there one file at a time, leaving out those that
  crash a program on purpose. Of the system's own programs, 179 were rewritten with coverage and
  compared with the originals, 45 of them doing real work (interpreters running scripts,
  compressors, `git`, `openssl`); rewritten copies of libc, libstdc++, libgcc, libm, libcrypto,
  libz, liblzma and libbz2 ran underneath their programs; AFL++ accepted the output and saw
  stable coverage. Not run: kernels with 16 or 64 KiB pages, a processor with GCS, and the AFL++
  campaign that looks for a planted crash.
- **The runtime of .NET is rewritten for x86-64 Linux only, and was tried with two
  versions** (10.0.15 and 8.0.26). It copies templates of code out of its text when it starts
  (see [Coverage instrumentation](#coverage-instrumentation)); they are recognised in an ELF
  file for x86-64. For AArch64, and as a PE or Mach-O file, the runtime is refused. The
  native libraries that a .NET program calls can be rewritten everywhere. A program compiled
  ahead of time (Native AOT) has another runtime, which needs less: it was tried on x86-64
  Linux with one version of the compiler (10.0.14), and only its runtime is instrumented, not
  the code that was compiled from the program.
- **A backtrace that starts in the added code of an ELF file ends there.** The trampolines
  have no unwind information. A crash at an instruction that was displaced into one (one of
  the first instructions of a block) happens at an address in the added segment, and what
  walks the stack with the unwind tables from there finds no callers: a handler that calls
  `backtrace()` named `store`, `middle`, `outer` and `main` for a null pointer in the original
  program, and none of them after the rewrite. The same goes for a sample that a profiler takes
  there. Exceptions and panics are not affected: they start at a call, and calls return into
  the original code. Look at a crash with the original program and the same input.
- **In a PE file the places that only the unwinder leads to are not read.** Where a function
  goes on behind a `catch` or an `__except`, and the small routines that destroy an object
  while an exception passes, are named in the unwind data of the file (for C++ in the
  compressed tables of `__CxxFrameHandler4`), and that data is not decoded. Such a place is
  the start of a block all the same when it stands behind a jump, a return or a call that
  does not come back, which is where the compiler puts it; nothing keeps a patch from
  reaching over one that stands elsewhere. In three libraries of the .NET runtime for Windows
  the 4,097 places where a function goes on behind a `catch` were decoded for this and
  compared with a rewrite: none lay inside a patch.
  One that stands behind an instruction which only traps gets no patch and reports no coverage
  (see "Things to know").
- **Hooks in Go programs are not reliable**, and the coverage map of a Go program is noisy: see
  [Go programs](#go-programs).
- **A file that names few functions** (no unwind tables, no symbols) is instrumented as far as
  its known entries lead, when it is an ELF file for x86-64 (see "Things to know" under
  [Coverage instrumentation](#coverage-instrumentation)). Code that is entered only through an
  address which the program computes while it runs reports no coverage: the routines of the
  interpreter of JavaScriptCore are an example. A table in the text of such a file is still
  patched as code when the code hands its address on (or the data of the file holds it) and its
  bytes pass for code from there to a return or a jump. In a file of that kind for AArch64, and
  in a PE or Mach-O file, every byte of the text is taken for code as before, and data in it
  that decodes as code can be patched.
- **Return hooks on AArch64 are not reliable.** A return hook supports one activation at a time
  (see [Hook modes](#hook-modes)). On the machine above, a return hook with a handler that does
  nothing ended the program with a fatal signal (SIGILL, in one case SIGSEGV) on 6 of the 322
  functions of `ls` and on 8 of the 239 functions of `sort` (not counting the functions for which
  it is refused with an error). The
  cause has not been investigated. `pre` and `post` hooks went through the same sweep without a
  failure. Truant warns when it applies a return hook to AArch64 code. No return hook can be
  unwound through, on any architecture.
- **One library handler per 32-bit PE file.** In a 32-bit image only the first handler that lives
  in a hook library would be called through the right address, so a second one is refused.
  `shellcode` handlers are not limited, and neither are 64-bit images.
- **Library handlers in a Mach-O library that a program loads later, or in two rewritten Mach-O
  libraries in one process.** The companion of a Mach-O file is inserted when the program starts
  and looks for its image once, by the truant segment that contains its slots. A rewritten library
  that the program loads later is not there yet, so its handlers stay unconnected and its first
  hook calls address 0; and two rewritten libraries have their segments at similar addresses, so
  both companions can take the same one. This is read from the code, not seen happen: ELF files
  had both problems, and the Mach-O companion works the way the ELF one did. An ELF file now names
  its companion, and the companion knows its object by a fingerprint; neither has been done for
  Mach-O, where it could not be run.
- **Vector state around handler calls.** On x86-64 the handler call saves and restores the vector
  registers with `xsave` (SSE, AVX and AVX-512 state, sized from CPUID). The AVX-512 part and the
  fallback for processors without `xsave` have not been run on such a processor.
- **A rewritten PE file can lose ASLR.** With coverage only, an image keeps its base relocations:
  a 64-bit image usually keeps the table it has; a 32-bit image, and a 64-bit one in which a moved
  instruction carries a relocation, gets a new table in `.trcov` (the old `.reloc` section stays,
  unused). With hooks the image is fixed to its preferred base, and so is an image whose
  relocation table cannot be read or carried over exactly, or whose header has room for `.trcov`
  only in place of `.reloc`. The rewrite then prints a warning that names the base and the reason,
  and marks the file as having no relocations. An executable does not mind. A DLL that is fixed to
  an address which is already taken in the process is refused by the loader. The relocated images
  were run under Wine only; a 32-bit program (as opposed to a DLL) was never run at another base.
- **Windows unwind information is partial.** In a 64-bit image that has a function table, the
  coverage trampolines get function table entries of their own (for the displaced instructions,
  for the first block of a function, and for most of the trampoline's own save code), and the
  exception directory points at the extended table. An exception at a displaced instruction is
  then unwound into the callers. Not described: the three instructions that restore the registers,
  the fix-up behind a relocated call, hook trampolines and the persistent-mode wrapper. A fault at
  a displaced instruction is not offered to a `__try` in the same function, only to the handlers
  of its callers. All of this was checked under Wine and against the published unwinding
  algorithm, not on Windows itself. `llvm-readobj` and `objdump` keep showing the original table:
  they look for a section named `.pdata`, the system follows the exception directory.
- **Code outside `.text` reports no coverage** (see "Things to know" under
  [Coverage instrumentation](#coverage-instrumentation)): in an ELF file that BOLT has laid out,
  that is most of the code. In a PE or Mach-O file with more than one section of code the other
  sections are not read either: a part of a function there that jumps back into the middle of
  the text could land in a patch. No such file has been seen.
- **The new segment of an ELF output is writable and executable.** It holds the coverage state
  and the hook slots next to the code that uses them. Where such memory is denied, the kernel
  does not map it: a rewritten program is killed by SIGSEGV at its first instruction, and a
  rewritten library is not loaded (`failed to map segment from shared object`). This was seen
  in a systemd unit with `MemoryDenyWriteExecute=yes` and under `prctl(PR_SET_MDWE)`, which
  children inherit; an SELinux policy without `execmem` is expected to do the same and was not
  tried. Run a rewritten service outside such a sandbox, or with that setting off.
- **A file that lld linked loses the program header entry of its build ID**, and the program
  header table of a file without notes is moved (see "The new segment of an ELF file needs a
  program header entry" above): a program that looks its own build ID up does not find it,
  and an output with a moved table needs Linux 5.18 or later, and GNU `strip` and `objcopy`
  turn it into a file that does not run. truant warns in both cases.
- **Two segments of an ELF file may become one** (the same passage): the headers of such a file,
  which could only be read, can be run like the code behind them.
- **Rewriting twice** is refused, but only the output of this version is recognised: do not feed
  the output of an older truant to a newer one.
- **Code that checks itself.** The sum of a Go program's FIPS 140 self-check is made again when
  the program is rewritten (see [Go programs](#go-programs)). The rewrite knows no other check
  of that kind: a cryptographic module that compares its own code, or its own file, with a sum
  that was made when it was built does not pass that check once it is rewritten, at its start or
  when it is asked for its approved mode. Such modules are the FIPS modules of BoringSSL and
  AWS-LC (a sum over the code of the module, kept in the library), of libgcrypt (a sum of the
  library file), of NSS (the `.chk` files next to its libraries) and the FIPS provider of
  OpenSSL (the sum that `openssl fipsinstall` writes into its configuration). None of them was
  rewritten and run here. Where the sum stands outside the file, the tool that made it can make
  it again for the rewritten file; where it stands in the file, nothing here does.

### ELF binary types tested

- Dynamically-linked PIE
- Dynamically-linked non-PIE
- Statically-linked (glibc)
- Statically-linked (musl)
- Shared objects (.so), also ones with an entry point (as older versions of GNU ld gave every library) and ones that can be run as well

### Mach-O details

- When the header has no room for the new segment's load command, informational load commands are removed to make room (`LC_SOURCE_VERSION`, `LC_DATA_IN_CODE`, `LC_FUNCTION_STARTS`, in that order, and only as many as needed). Commands the loader needs, such as `LC_BUILD_VERSION` and `LC_LOAD_DYLINKER`, are never removed, and neither is `LC_UUID`: the dyld of macOS 15 and later does not start a program that was built for it and has none. Where room is still short after that, `LC_BUILD_VERSION` loses the entries behind its first part that name the tools the file was built with (8 bytes each; the linker lists itself there, and the loader reads the first part only). If there is still no room the rewrite fails with an error
- A rewrite for arm64 adds two segments (code and data apart), and so two load commands of 72 bytes; one for x86-64 adds one, and so does one for arm64 that adds neither coverage nor a hook with data of its own. Sixteen bytes more have to stay free behind them: `codesign` puts the command of the signature there, and where it found no room it was seen to write that command over the first bytes of the code. A program for arm64 that is linked without asking for room has less than these 160 bytes: the builds that the CI makes so have 72 to 120 once everything that can be spared is removed (the list of the tools in `LC_BUILD_VERSION` is 8 of them). Where such a file has 88, and the segment in front of `__LINKEDIT` is one that the program may write to (`__DATA`), the page of data becomes the zero-filled end of that segment, and only the code gets a load command; the addresses are the same as with two commands, and so is the code. (In a run of the CI over 200 programs, 135 of the 210 builds for arm64 that the linker had made without room were rewritten this way and ran as the originals do; that was before the list of the tools was given up for room. Of 24 such builds kept from another run, 13 were rewritten then and 20 are now: the other four have 72 bytes. Since then 5 and 10 of the 400 builds of a run are refused for room, where 36 were.) That is not done for a rewrite with hooks, whose switches are data that does not begin as zeros. A file with less room, or without such a segment, is refused ("insufficient load command space"); where the file has the 88 bytes, the refusal goes on to say what one command would need and has not: which segment lies in front of `__LINKEDIT` and that it is read-only, or that none ends there. A program you build yourself gets the room for every kind of rewrite with `-Wl,-headerpad_max_install_names` (CMake passes it for every program and library it links). The slices for Apple's own processors (arm64e) of the twenty programs of macOS 26 that the CI tries have 88 to 136 bytes once the list of the tools is given up: seventeen are rewritten with one command (and not run: no rewritten slice for arm64e has been), and three that have the 88 bytes are refused for their segments (`true` and `false` have no segment of data at all, `yes` has one that is read-only once it is loaded); their x86-64 slices, taken out with `lipo -thin x86_64`, can all be rewritten, and the nineteen that the CI runs do what the originals do. Seen on the GitHub runner image `macos-26-arm64` in December 2026 (in March 2026, on the image of that time, and when `LC_UUID` was still removed and no room was kept for the signature, all twenty were rewritten whole)
- ARM64 displaced instructions are properly relocated (ADRP, ADR, LDR literal, B, BL, B.cond, CBZ/CBNZ, TBZ/TBNZ)
- Universal (fat) binaries: each slice is instrumented independently and re-packaged
- The output is ad-hoc signed (`codesign -f -s -`) before it is put in place when `codesign` is available; a file that cannot be signed is an error and nothing is written. When rewriting on another system, sign the output on a Mac before use: Apple Silicon does not run unsigned code

## Architecture

```
src/
  lib.rs                    Orchestration: detect format, dispatch to patchers
  main.rs                   CLI (clap)
  detect.rs                 Binary format and architecture detection
  patcher.rs                Shared PatchResult / InstrumentationOptions types
  disasm.rs                 ELF basic block detection, shared FNV block ID hash
  elf_targets.rs            Where ELF code can be entered: unwind tables, pointers, other code sections
  x86_blocks.rs             Basic block discovery shared by ELF, Mach-O and PE (x86 / x86-64)
  ranges.rs                 Sets of address ranges that are looked up once per block
  x86_reloc.rs              Relocation of displaced x86 instructions into a trampoline
  plan.rs                   Reconciliation of everything that overwrites original code
  addr.rs                   Checked arithmetic for rel32 displacements and reach
  hooks.rs                  TOML config parsing, symbol resolution (all formats)
  hook_trampoline.rs        Hook trampoline codegen (x86_64 / PE32 / AArch64 dispatch)
  trampoline.rs             Coverage trampoline + init code (ELF x86_64)

  elf.rs                    ELF parsing (sections, symbols, PLT, allocators)
  elf_impl/
    mod.rs                  Module root
    patcher.rs              ELF patching (PT_NOTE segment, block patching, heap san)
    sections.rs             Section headers for the new segment (what strip and objcopy go by)
    context.rs              ElfBinaryContext wrapper

  macho.rs                  Mach-O parsing (segments, symbols, stubs, LC stripping)
  macho_impl/
    mod.rs                  Module root
    patcher.rs              Mach-O patching (__TR_COV/__TR_DAT, LINKEDIT, LC space reclamation)
    context.rs              MachOBinaryContext wrapper
  macho_disasm.rs           Mach-O basic block detection
  macho_trampoline.rs       Mach-O init code + persistent mode (x86_64 + AArch64)
  fat.rs                    Universal (fat) binary support

  pe.rs                     PE/COFF parsing (sections, imports, exports, IAT, import injection)
  pe_impl/
    mod.rs                  Module root
    patcher.rs              PE patching (.trcov section, PE32/PE64 init, persistent)
    code_builder.rs         CodeBuilder with label/fixup system for PE init codegen
    reloc.rs                Base relocations of the rewritten image (new table in .trcov)
    unwind.rs               Function table and unwind information for the coverage trampolines
    context.rs              PeBinaryContext wrapper
  pe_disasm.rs              PE basic block detection (32-bit + 64-bit)

  error.rs                  Typed error taxonomy (TruantError enum)
  binary_patch.rs           Overlap-checked binary patching (PatchSet)
  preload.rs                Heap sanitiser (LD_PRELOAD / DYLD_INSERT / companion DLL)
  sidecar_preload.rs        Sidecar memory sanitiser (SHM ring buffer)
  hook_preload.rs           Companion library for library-based hooks

  arch/
    mod.rs                  Module root
    x86_64/
      mod.rs                Module root
      disasm.rs             x86_64 basic block detection helpers
      trampoline_gen.rs     x86_64 trampoline generation dispatch
    aarch64/
      mod.rs                Module root
      asm.rs                Shared ARM64 instruction encoding (60 encoders)
      disasm.rs             AArch64 basic block detection
      trampoline_gen.rs     Coverage trampoline + persistent mode (AArch64)
      hook_trampoline.rs    Hook trampoline codegen (AArch64)
      relocation.rs         PC-relative instruction relocation (ADRP, ADR, B, etc.)

  traits/
    mod.rs                  Module root
    patcher.rs              Patcher trait
    binary_context.rs       BinaryContext trait
    trampoline_gen.rs       TrampolineGenerator trait
    disassembler.rs         Disassembler trait
```

## Building and testing

```sh
cargo build              # debug build
cargo test -- --test-threads=1   # everything; ten to fifteen minutes
cargo build --release    # optimised build
```

A release build keeps the checks for arithmetic overflow that a debug build has
(`overflow-checks` in `Cargo.toml`). They cost two to four per cent of the time of a rewrite
(0.39 s to 0.40 s for /usr/bin/git, 10.4 s to 10.7 s for a library of 155 MB). With them a sum
that does not fit stops the program with a message; without them it wraps around, and what is
made of it is wrong without a word. One dependency is built without them, in every build:
iced-x86, the decoder for x86, takes the length of an instruction from the low 32 bits of two
addresses, which with the checks is a panic whenever the code it decodes lies across a multiple
of 4 GiB in memory (two of 100,000 rewrites of one small program ended so, depending on
nothing but where the system had put a buffer; `tests/decoder_across_4g.rs`).

The suite crashes some forty programs on purpose (the sanitiser tests, hooks that go wrong, a
crash a fuzzer has to find). Where the kernel hands a crash to a helper, as it does on a system
with systemd-coredump, every one of them is recorded, and a desktop's crash reporter may show
it. With a core limit of exactly one byte the kernel does not start the helper:

```sh
prlimit --core=1:1 cargo test -- --test-threads=1
```

`ulimit -c 1` does not do the same in bash: it counts in kilobytes.

One test can reach the helper all the same, and only when it fails: `valgrind_tool_e2e`. When
the program under the rewritten memcheck is stopped, Valgrind ends with the signal of that
program, and before that it sets its own core limit to zero, which does not keep a helper
behind a pipe from being started.

### Test suites

| Suite | What it covers |
|-------|----------------|
| Unit tests (`--lib`) | Trampoline codegen, hook resolution, parsing, PC-relative relocation, format detection, PE import injection, binary patching, the block builder and patch-plan logic |
| `feature_parity` | Code generator parity across x86_64/AArch64, ELF/Mach-O |
| `hook_e2e`, `hook_unit` | Live hook verification (pre/post/replace/return/conditional/toggle/chained/library), modes, symbol resolution |
| `corpus_e2e` | 24 binary shapes x 7 hook types (~170 combos), multiple optimisation levels, rewrites of system binaries |
| `unwind_e2e`, `indirect_targets_e2e`, `patch_plan_e2e` | C++ exceptions and Rust panics through instrumented code, jump tables and computed gotos, a function in two parts of which one has a jump of unknown targets (one whose second part only a jump table leads to, one in three parts, and one beside a constant that reads as a call of its part), a jump through a table behind a place whose address the code takes, a table of code pointers whose relocations are packed (`DT_RELR`) or that lies in the segment of the code, hooks combined with coverage and persistent mode, a choice of blocks of which a hook leaves none |
| `other_code_sections_e2e` | A function with a part in another code section (the layout of BOLT and of `-z keep-text-section-prefix`): the part that comes back into the text, the jump table that names both kinds of part, a table and a constant in `.text` that only the other section reads, a function whose jump through a table stands in the other section (reached by a jump, or through a table of the text alone), a jump of the text whose table is another one on the way in from the other section, which jumps to a function there and which to a part (told by what the data points at, what the code calls and what it takes the address of, and by names), and what is said about code that is not instrumented |
| `reach_e2e`, `output_safety_e2e`, `phdr_e2e`, `second_pass_e2e`, `cli_e2e` | Layouts the rewrite must refuse, validated and atomic output with the permissions the umask leaves, companion libraries that cannot be built (the output before, its library and the files next to it stay as they were), damaged dynamic sections and section headers that disagree with the segments, binaries without a `PT_NOTE`, with their note entry or their only spare entry in front of the loadable segments, with a full program header table (full for the header's count, for the 64 KiB that Linux starts and for the page that Linux up to 6.16 starts, with programs made by hand to show what the kernel here does), with a table that ends its segment, or without a spare dynamic entry, a program and a library that look up their own build ID (with several note entries, and with the one that most libraries have: two segments share an entry then, and the table says what it did), rewriting an already rewritten binary, command-line behaviour |
| `appended_data_e2e` | A program that reads data appended to its own file (from the end of the file and behind its image) finds it after the rewrite: ELF natively, PE under Wine |
| `restartable_sequence_e2e` | A restartable sequence (`rseq(2)`) that waits for a signal is aborted by the kernel every time, before and after the rewrite; the sequence, the instruction that announces it and the signature of its abort handler are the bytes they were; a hook that would reach into them is refused |
| `tracing_probe_e2e` | A tracing probe (SDT) is traced by hand, the breakpoint written over it as the kernel does for a tracer: the probe is hit as often after the rewrite as before, and is the NOP it was |
| `cancellation_e2e` | A thread is cancelled at every instruction on its way into a system call (it single-steps itself, x86-64): the request is lost at none, in programs linked statically with glibc and with musl, with and without symbols; the routine that makes cancellable system calls is unchanged in the output |
| `other_systems_e2e` | An ELF file that its header or its interpreter marks as a program for FreeBSD, NetBSD, OpenBSD, Solaris or no operating system is refused with the reason |
| `text_relocations_e2e` | A library and a position-independent program whose code holds addresses that the loader fills in (`DT_TEXTREL`) work after the rewrite; a hook over such an instruction is refused |
| `trampoline_table_e2e` | A program that maps a page of trampolines from its own file at other addresses, as libffi does for its closures, and calls through every one of them: the same result after the rewrite, with symbols and stripped, and the table is the bytes it was; a hook that would reach into the table is refused |
| `v8_builtins_e2e` | A program with a blob laid out as V8 lays out its builtins, which runs them where they are, from a copy and from a second mapping of its file, as V8 does: the same results after the rewrite, with symbols and stripped, the builtins byte for byte what they were and a hook in one refused; the same as a Windows program that copies them, under Wine |
| `v8_builtins_blocks` | Such a blob in a Mach-O file for x86-64 and for arm64 and in an ELF file for AArch64: no block and no patch in the builtins, the code around them instrumented as ever; code whose padding is not where the table says is no blob |
| `valgrind_tool_e2e` | When Valgrind is installed: a program with interrupted system calls, a second thread, a read behind a block and lost blocks prints the same and gets the same report under a rewritten memcheck as under the installed one; the code between the fences is byte for byte what it was, and a hook into it is refused |
| `aarch64_fenced_code` | Code between two pages of the word `0xFFFFFFFF` in an ELF file for AArch64, as a tool of Valgrind has it: not a word of it changes in a rewrite, with names on the routines and stripped; with a fence that is a word short of a page, with one fence alone and with fences far apart the same code is instrumented as ever |
| `tables_in_text_e2e` | A jump table and a table of constants inside the function that reads them through an address it takes, in a program that is loaded anywhere and in one that is not: the same results after the rewrite, and a hook over the table is refused |
| `constants_in_code_e2e` | A function that reads a constant out of one of its own instructions, as the builtins of V8 do, and one with a constant behind its `ret`: the same results after the rewrite, natively and as a Windows program under Wine; a hook over such a constant is refused |
| `dotnet_runtime_e2e` | The runtime of .NET, when one of the version this was tried with and its SDK are installed: a C# program gives the same output on a private copy of the runtime before and after the rewrite of `libcoreclr.so`, `libclrjit.so` and `libSystem.Native.so` (also for null references that are found by a fault inside a helper of the runtime); a hook into a write barrier template is refused; the same program published as a single file with the runtime linked into it, and compiled ahead of time (when the packs for that are in the package cache), gives the same output after the rewrite; a small C program that knows a fault by its address, as those runtimes do, still finds it, also where the reference is in R14, and a read of its frame through RBP holds no patch back |
| `signal_frame_e2e` | The signal return trampoline of a statically linked glibc and musl keeps its bytes and handlers still return through it; a debugger's backtrace out of a signal handler of a stripped static program is the same before and after (when gdb and musl-gcc are installed); a return routine of the program's own, with an unwind record that begins one byte in front of it as the one of glibc does, has its patch and handlers return through it |
| `persistent_e2e`, `forkserver_e2e`, `shared_object_init_e2e`, `afl_compat_e2e` | Persistent mode and the forkserver, driven by a stand-in for afl-fuzz and (when installed) by real AFL++; the init code of a library, wherever the map's variable is in the environment and whichever dynamic section the loader reads; libraries with an entry point (a plug-in as older versions of GNU ld linked it, one that needs nothing, one that offers no function, one that can also be run) are rewritten as libraries, and a static PIE without the marks of a program as a program |
| `shared_object_unload_e2e` | A rewritten library that a program loads and unloads in a loop: the coverage map goes away with it every time, also a map bigger than 64 KiB, also after `strip` |
| `validate_e2e` | `--validate`: the time limit, the shared-memory segment being removed after a normal exit, a crash and a timeout, and a program with a handler from a library |
| `strip_e2e` | Rewritten programs and shared libraries after `strip` and `objcopy`: they run, and report the coverage they reported before |
| `heap_san_inline_e2e` | The inline heap sanitiser of static binaries |
| `pe_e2e` | PE32/PE64 structural validation, headers, entry points, hooks, heap/sidecar sanitiser, auto-strip, DLL .reloc |
| `pe_blocks`, `pe_switch`, `pe_coff_symbols`, `pe_hostile`, `pe_options` | PE block discovery, jump tables (RVA tables, two of them that share one jump, tables inside `.text` wherever they are read, a jump behind a place whose address the code takes), COFF symbols, hostile headers, a .NET assembly, programs for firmware, options that are refused |
| `pe_shm`, `pe_dll`, `pe_hooks`, `pe_import_hooks`, `pe_hook_layout`, `pe_hook_stack_pointer`, `pe_replace_callee_pops`, `pe_sanitiser`, `sanitiser_windows` | Mostly under Wine: coverage reaching the fuzzer's shared memory, DLL entry code, hooks (imports, the stack pointer a handler sees, `ret N`), the heap sanitiser DLL |
| `pe_aslr`, `pe_relocations`, `pe_unwind` | Base relocations of a rewritten image (the new table, a load at another base under Wine, what is said when they are taken away), function table and unwind information for the coverage trampolines |
| `hook_align_e2e`, `hook_chain_e2e`, `hook_condition_e2e`, `hook_config_e2e`, `hook_preload_e2e`, `hook_return_e2e`, `hook_symbols_e2e`, `hook_vector_e2e`, `hook_regctx_header` | Hooks in detail: stack alignment, hooks that share a target, conditions, configuration checks, the companion library, return hooks (recursion, threads, every register as the function left it), symbol resolution, vector state, the C header |
| `sanitiser_heap`, `sanitiser_sidecar`, `sanitiser_cli`, `sanitiser_targets` | The preload heap sanitiser and the sidecar sanitiser on Linux, what the command line prints, and the files a sanitiser option is refused for |
| `macho_*`, `fat_e2e` | Mach-O by decoding and against synthetic files: load commands, linkedit data and chained fixups, block discovery, hooks, hostile headers, forkserver code, universal binaries |
| `aarch64_*` | The AArch64 generators by decoding and in the test interpreter (`tests/aarch64_common/emu.rs`), on any host: calls, data in the text, exclusive and restartable sequences, tracing probes, the cancellable system call of a C library, the trampoline table of libffi, init code, persistent mode, hooks, clang-built programs, the function-name filter, the reach of a branch, what Go code needs, the memory the analysis of a big text takes, code in other sections, the words that only trap, a `switch` whose case begins behind an `adrp` (a patch is one instruction), an `adr` and a literal load out of their reach in a big program |
| `trap_e2e` | A program that traps on purpose in five functions (`ud2`, `int3`, `hlt`), keeps a byte or two behind each trap that its handler reads, and goes on behind them: in one function the code decodes out of step from the byte on, in another the byte decodes as a `nop`. The same results and the same five bytes after the rewrite, linked three ways; a hook whose patch would carry such a trap off is refused, and one on the function that calls them works |
| `data_in_function_e2e` | A function with a byte of data in it that the code jumps over: the patch that the sweep, out of step behind that byte, plans in the middle of an instruction is withdrawn, and the program computes what it computed |
| `bisect_e2e` | `--bisect` on a program that prints a number made from its own code: the one patch that changes the number is found, the file that is left has that patch and no other, and with the block left out the program passes again; two patches that break it only together are both named, with blocks between them; of two patches that each break it one is named with the note that there is another, which a second search with the first left out finds; a program that fails with any patch is not blamed on one; a search with nothing to look for, without a working original, or over its own input says so; the original is put at the output as a new file (a second name of the input keeps the input) with the permissions of an output |
| `differential_e2e` | Programs made at random (`tools/audit/checks/differential.py`: switches, loops, calls through tables, computed gotos, `setjmp`, a signal, threads), built two ways each, behave the same after a rewrite with coverage and after one with a hook in front of every function; and the check notices a rewrite that changes a program, one that changes it only with hooks, one that fails (what the rewriter said is kept) and a rewriter that goes down in the dry run of a hook. The programs are ELF files for the processor of the machine on Linux, and Mach-O files on macOS: for arm64 and, where Rosetta runs them, for x86-64 (needs python3 and gcc, on macOS clang). On Linux the sample also goes through as PE files for x86-64 and 32-bit x86, built with MinGW and run under Wine, where both are installed; there a program that Wine did not start is run again, and a compiler that is named by its path finds what lies beside it |
| `sweeps_e2e`, `nightly_e2e` | The nightly checks, checked themselves (`tools/audit/nightly.sh` and its scripts): which functions a hook sweep takes (every one of a small program; of a large one first those that run for the command, which callgrind tells, then others, picked by a number that gives the same again), what a sweep calls a finding (a hooked program that does something else, a rewriter that goes down, writes nothing or does not end; a hook that is refused with a reason is counted and is none), and that a check does not pass when a sweep did not run to its end or when a runtime does not get through its script as it is installed. Stand-ins take the place of truant, of Valgrind and of a runtime; one sweep runs with the build under test (Linux; needs python3, gcc and binutils, and Valgrind for one test) |
| `dry_run_e2e` | A dry run refuses what the rewrite refuses, in the same words: a hook on an AArch64 function that begins with a test-and-branch which does not reach from where the code of the hook goes, and a Mach-O file whose header has no room for the new load commands; where the rewrite is made, the dry run passes, counts the same blocks and writes nothing |
| `decoder_across_4g` | The decoder for x86 (iced-x86) decodes code that lies across a multiple of 4 GiB in memory: an instruction that ends there, and one that reaches across. With overflow checks the crate panics there, so it is built without them in every profile (`Cargo.toml`); the CI runs the test in a release build as well |
| `data_before_code_e2e` | Programs without a C library, unwind tables and symbols: an interpreter that keeps a number in front of each of its routines and finds the routines through a table it fills when it starts (as JavaScriptCore does); a function that nothing calls and tables in the text, whose addresses the code takes; the same where the code that takes them is in another section |
| `own_address_e2e` | Code that takes the address of its own first instructions: a function that hands itself to another, and a program of the large position-independent model (which finds its GOT that way), built at three optimisation levels, behave as they did |
| `go_e2e`, `data_in_text_e2e` | Programs built by the Go toolchain (natively, and for Windows under Wine; for macOS they are rewritten and read again, not run): goroutines, garbage collection, recovered nil-pointer panics (also one in a routine written in assembly that keeps its pointer in the frame pointer register, for x86-64 and for 32-bit Windows), the self-check of FIPS 140 mode (also with C code, and for Windows; for macOS and for the other machine the sum is made again and nothing is run); a C program with a table and a string between its functions, stripped and not |
| `rewrite_bytes_e2e`, `persistent_addr_checks` | Damaged ELF, PE and Mach-O input and the replay of fuzzer findings; persistent addresses that must be refused |

The suites that compile a program, rewrite it and run it do so on x86-64 and on AArch64 Linux.
The hook suites whose handlers are x86 machine code (`hook_align_e2e`, `hook_condition_e2e`,
`hook_config_e2e`, `hook_return_e2e`, `hook_symbols_e2e`, `hook_vector_e2e`), `patch_plan_e2e`
and the inline heap sanitiser are x86-64 only.

Tests that need a tool that is not installed (g++, musl-gcc, MinGW, Wine, AFL++, a Rust compiler,
the Go toolchain) print `SKIP` and pass. The AFL++ campaign that looks for a planted crash (about a minute) and the
Wine runtime tests are `#[ignore]`d: run them with `cargo test -- --ignored`.

### Fuzzing truant itself

`fuzz/` holds [cargo-fuzz](https://github.com/rust-fuzz/cargo-fuzz) targets: the parsers
(`fuzz_elf_parse`, `fuzz_pe_parse`, `fuzz_macho_parse`, `fuzz_pe_disasm`) and, for each format, the
whole rewrite on arbitrary bytes through `truant::rewrite_bytes` (`fuzz_elf_patch`,
`fuzz_pe_patch`, `fuzz_macho_patch`; the last byte of the input chooses options such as the
forkserver and persistent mode). Whatever the input, the answer must be a result or an error,
never a panic.

```sh
cd fuzz
ASAN_OPTIONS=detect_leaks=0 cargo +nightly fuzz run fuzz_elf_patch corpus/fuzz_elf_patch seeds/elf -- -detect_leaks=0
```

(Leak detection is off because the x86 decoder keeps its lookup tables in a lazily initialised
static that is never freed. `-detect_leaks=0` stops libFuzzer from checking after each input;
without `ASAN_OPTIONS=detect_leaks=0` LeakSanitizer still reports the tables when a time-limited
run ends, the run exits with status 1 and an empty `crash-da39a3ee...` file is written.)

`fuzz/seeds/` is the starting corpus. An input that has crashed a target goes into
`fuzz/regressions/<format>/`, and `cargo test --test rewrite_bytes_e2e` replays every file there.
The same test file also damages ELF, PE and Mach-O files at random for a bounded time
(`TRUANT_SMOKE_ITERATIONS=40000` makes that run much longer). The Mach-O seeds come from the
synthetic builder of the test suite; `cargo test --test rewrite_bytes_e2e
write_the_macho_fuzz_seeds -- --ignored` regenerates them.

### CI matrix

Tests run on 5 CI platform/architecture combinations (plus local macOS Intel verification):

| Platform | Architecture | Runner |
|----------|-------------|--------|
| Linux | x86_64 | `ubuntu-latest` |
| Linux | AArch64 | `ubuntu-24.04-arm` |
| macOS | ARM64 (M-series) | `macos-latest` |
| macOS | x86_64, through Rosetta (the rewritten programs only) | `macos-latest` |
| macOS | x86_64 (Intel) | tested locally |
| Windows | x86_64 | `windows-latest` |

Hook E2E and corpus tests are arch-portable (x86_64 + AArch64 shellcode).
macOS CI also rewrites a corpus of 20 system binaries (/usr/bin/true through /usr/bin/top): the
x86-64 slice of each, which is then run as the slice itself is and compared with it (nineteen of
them: `top` is not run), and each whole file. On the macOS 26 image eight of the twenty whole
files are rewritten and twelve are refused for lack of room in a header (see "Mach-O details"),
which the step counts and does not take for a failure.

The workflow runs on a push to `main`, on a pull request to `main`, and by hand on any
branch (`gh workflow run ci.yml --ref BRANCH`). A branch that is neither of the first two is
tested only on the machine of whoever works on it, so start it by hand before the branch is
merged. A run that is started by hand can be given other programs to make at random than
the fifteen of every run (`-f seeds="FIRST COUNT"`), and can be told to run the job of the
nightly workflow as well (`-f nightly=true`).

What each CI job does:

- `build`: a debug build and the unit tests on every platform, with and without default features.
- `msrv`: the same on the minimum supported Rust version (1.88).
- `linux-tests`: the whole test suite on x86_64 and AArch64, then live checks that rewrite real
  programs and compare what they print and return with the originals (a system `ls`, hooks on
  PIE, static and musl binaries, a shared object that is `dlopen`ed), and fifteen programs made
  at random, four builds of each (`tools/audit/checks/differential.py`).
- `macos-tests`, `windows-tests`: the unit and hook tests, live rewrites, and a hook that changes a
  return value. On macOS a program built by the Go toolchain is rewritten and run as well
  (goroutines, the garbage collector, a recovered nil-pointer panic, FIPS 140 mode), and so are
  fifteen programs made at random, built four ways each for arm64 and for x86-64: the runner
  runs a program for x86-64 through Rosetta, and that is where a rewritten Mach-O file for
  x86-64 is run. On Windows the fifteen programs are built with MinGW for x86-64 and for
  32-bit x86, rewritten and run on the system itself.
- `extended-tests`: everything including the `#[ignore]`d tests (Wine, the AFL++ campaign), with
  Wine, AFL++ and the MinGW compilers for C and C++ installed. It is best effort: a failure there is
  reported but does not fail the workflow.
- `lint`: `cargo clippy -- -D warnings` and `cargo fmt --check`.

A second workflow, `nightly`, runs once a night and on request and is no part of a push: it
builds a release binary and calls `tools/audit/nightly.sh`, the checks on real programs as one
command, in six jobs that take a group of the checks each, so that one that is slow or fails
does not keep the others from running. (The schedule and the request run the workflow as it is
on the default branch; a branch goes through its jobs with a run of the CI workflow that is
started by hand with `-f nightly=true`.) 51 fixed jobs go through 47 rewritten system programs,
250 programs of `/usr/bin` are rewritten and started, the functions of `ls` and of `sort` get a
hook that does nothing, one function at a time (in the three kinds of hook, with and without
coverage), and Node, Ruby, LuaJIT, bun and SBCL each run a fixed script with their library or
themselves rewritten, as far as they are installed.
50 C programs made at random, others every night, are built four ways each, rewritten and
compared with the originals (`tools/audit/checks/differential.py`).
Each check prints one line (`PASS`, `FAIL`, or `SKIP` for what is not installed), and one
failure is an exit status of 1. On the machine the audit was done on, all of them pass (LuaJIT
is skipped there) and the hook sweeps count 88 hooks that the rewrite refuses with a reason.

A hook sweep takes every function of a program that has no more than 600: the `ls` and the
`sort` of GNU have 339 and 255. On the runner of the workflow (Ubuntu 26.04) the two are names
of one program that is all of the coreutils, written in Rust, with 23,794 functions. There a
sweep takes 600 of the functions that run for its command (callgrind tells which: 1,136 for the
`ls`), others every night. Run by hand over that program: 7,200 rewrites, no hooked program does
something else, and 142 hooks are refused with a reason. Run over the `sort` of GNU coreutils
9.10, the sweeps found that a return hook changed a register that the caller had a value in (see
[Hook modes](#hook-modes)). As one job, the workflow was cut off after two hours in a sweep of
every function. As six jobs it passes: each job is done in two to eleven minutes, and the
three sweeps of a night put a hook on 600 of the 1,107 functions that run for the `ls` and on
600 of the 1,130 that run for the `sort`, with no hooked program doing something else and
between 6 and 110 hooks refused with a reason. `tools/audit/README.md` describes the scripts.

### Cross-compiling PE test binaries

PE integration tests require MinGW cross-compilers (the C++ one for the tests of C++ exceptions
in a Windows program):

```sh
sudo apt install gcc-mingw-w64-x86-64 gcc-mingw-w64-i686 g++-mingw-w64-x86-64
```

Tests skip gracefully if cross-compilers are not available.

## When should I use this?

Probably never. I wrote this as part of another project and thought it might be useful on its own, so I ripped it out into a standalone library. There are almost certainly better tools out there that can do this already — [Frida](https://frida.re/), [DynamoRIO](https://dynamorio.org/), [Pin](https://www.intel.com/content/www/us/en/developer/articles/tool/pin-a-dynamic-binary-instrumentation-tool.html), probably others. Those are mature, well-tested, and maintained by people who actually understand this stuff. For me this was a learning exercise to implement what I thought would be a nice addition to something I was working on, being ignorant enough in the areas in which I was operating to not realise I was reinventing the wheel.

That said, truant does have one thing going for it: it's *static*. No runtime overhead, no agent process, no ptrace. The hooks are in the binary. The binary runs normally. If that matters to you for some reason, maybe give it a go.

## Licence

[ISC](LICENCE)
