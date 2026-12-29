//! The runtime of .NET (`libcoreclr.so`), rewritten.
//!
//! The runtime keeps templates of code in its text and copies them to other places when it
//! starts. A write barrier of the garbage collector is made for the heap as it is: one of
//! several templates is copied to where the barrier is called, and the bounds of the heap
//! are written into the copy over 64-bit placeholders that the runtime expects to find
//! there. The stubs through which methods are called are a few instructions that are
//! copied by the page, each taking what it needs from a page of data at a fixed distance.
//!
//! A template with a patch in it is copied with the patch, a jump that leads nowhere from
//! the copy, and a placeholder under a patch is gone: every program stopped at start-up
//! with `Assert failure: 0xf0f0f0f0f0f0f0f0 == *(UINT64*)m_pRegionToGenTableImmediate`.
//!
//! And the runtime knows some of its code by address, as the Go runtime does. A write
//! barrier that is handed a null reference stores through it, and the runtime makes a
//! `NullReferenceException` of the fault if it happened inside one of its helpers. An
//! instruction of a helper that runs in a trampoline is not inside it: the program died
//! of the fault instead.
//!
//! The first test runs a C# program on a private copy of the installed runtime, before and
//! after the rewrite of its native libraries. The second does the same with a program that
//! has the runtime linked into it, the third with a program that was compiled ahead of
//! time, whose runtime is another one. They need the .NET SDK, to compile the program. The
//! last test needs a C compiler only: it is a small program that knows a fault by its
//! address as those runtimes do.

#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

mod common;

use std::path::{Path, PathBuf};
use std::process::Command;

use common::*;

/// The version of the runtime that this was tried with. Another one is not rewritten
/// here: what its templates look like has not been seen.
const TRIED_WITH: &str = "10.";

const PROJECT: &str = r#"<Project Sdk="Microsoft.NET.Sdk">
  <PropertyGroup>
    <OutputType>Exe</OutputType>
    <TargetFramework>net10.0</TargetFramework>
    <Nullable>enable</Nullable>
    <ImplicitUsings>enable</ImplicitUsings>
    <InvariantGlobalization>true</InvariantGlobalization>
    <NoWarn>CS8500;CS0649</NoWarn>
  </PropertyGroup>
</Project>
"#;

/// The first line is ordinary work: objects and stores of references (the write barrier),
/// calls through interfaces (the stubs), exceptions, threads, tasks, a collection of
/// garbage. The second is null references that are found by a fault inside a helper of
/// the runtime.
const PROGRAM: &str = r#"
using System.Collections.Concurrent;
using System.Runtime.CompilerServices;
using System.Text;

interface IShape { double Area(); }
record Circle(double R) : IShape { public double Area() => Math.PI * R * R; }
record Square(double S) : IShape { public double Area() => S * S; }

class Node { public long Pad0, Pad1; public object? Payload; public Pair P; public object?[] Items = new object?[4]; }
struct Pair { public object? A; public object? B; public long N; }

static class Program
{
    static int Depth(int n) => n == 0 ? 0 : 1 + Depth(n - 1);

    static async Task<int> SumAsync(int n)
    {
        int s = 0;
        for (int i = 0; i < n; i++) { await Task.Yield(); s += i; }
        return s;
    }

    [MethodImpl(MethodImplOptions.NoInlining)] static void StoreField(Node? n, object o) { n!.Payload = o; }
    [MethodImpl(MethodImplOptions.NoInlining)] static void StoreStruct(Node? n, Pair p) { n!.P = p; }
    [MethodImpl(MethodImplOptions.NoInlining)] static void StoreByRef(ref object? slot, object o) { slot = o; }
    [MethodImpl(MethodImplOptions.NoInlining)] static void CopyByRef(ref Pair dst, in Pair src) { dst = src; }
    [MethodImpl(MethodImplOptions.NoInlining)] static void StoreElement(object?[]? a, int i, object o) { a![i] = o; }
    [MethodImpl(MethodImplOptions.NoInlining)] static object? LoadField(Node? n) { return n!.Payload; }

    static string Try(Action what)
    {
        try { what(); return "stored"; }
        catch (NullReferenceException) { return "null"; }
        catch (Exception e) { return e.GetType().Name; }
    }

    static void Work()
    {
        var sb = new StringBuilder();
        var shapes = new List<IShape>();
        for (int i = 1; i <= 2000; i++) shapes.Add(i % 2 == 0 ? new Circle(i) : new Square(i));
        sb.Append(Math.Round(shapes.Sum(s => s.Area()))).Append(' ');

        var dict = new Dictionary<string, List<int>>();
        for (int i = 0; i < 50000; i++)
        {
            string key = "k" + (i % 97);
            if (!dict.TryGetValue(key, out var list)) dict[key] = list = new List<int>();
            list.Add(i);
        }
        sb.Append(dict.Count).Append(' ').Append(dict["k5"].Count).Append(' ');

        try { object o = "text"; var n = (int)o; sb.Append(n); }
        catch (InvalidCastException) { sb.Append("cast "); }
        try { int[] a = new int[2]; a[Depth(3)] = 1; }
        catch (IndexOutOfRangeException) { sb.Append("index "); }

        var bag = new ConcurrentBag<int>();
        var threads = Enumerable.Range(0, 4).Select(t => new Thread(() =>
        {
            for (int i = 0; i < 20000; i++) bag.Add(new string('x', i % 7).Length + t);
        })).ToList();
        threads.ForEach(t => t.Start());
        threads.ForEach(t => t.Join());
        sb.Append(bag.Count).Append(' ').Append(bag.Sum()).Append(' ');

        sb.Append(SumAsync(200).GetAwaiter().GetResult()).Append(' ');
        GC.Collect();
        GC.WaitForPendingFinalizers();
        sb.Append(GC.CollectionCount(0) > 0 ? "collected " : "no collection ");
        sb.Append(string.Join(",", new[] { 5, 3, 9, 1 }.OrderBy(x => x)));
        Console.WriteLine(sb.ToString());
    }

    static void NullReferences()
    {
        var sb = new StringBuilder();
        var pair = new Pair { A = "a", B = "b", N = 7 };
        var node = new Node();
        for (int round = 0; round < 3; round++)
        {
            sb.Append(Try(() => StoreField(null, "x"))).Append(' ');
            sb.Append(Try(() => StoreStruct(null, pair))).Append(' ');
            sb.Append(Try(() => StoreByRef(ref Unsafe.NullRef<object?>(), "x"))).Append(' ');
            sb.Append(Try(() => CopyByRef(ref Unsafe.NullRef<Pair>(), in pair))).Append(' ');
            sb.Append(Try(() => StoreElement(null, 1, "x"))).Append(' ');
            sb.Append(Try(() => LoadField(null))).Append(' ');
            sb.Append(Try(() =>
            {
                StoreField(node, "y"); StoreStruct(node, pair); StoreByRef(ref node.Payload, "z");
                CopyByRef(ref node.P, in pair); StoreElement(node.Items, 1, "w");
            })).Append(" | ");
        }
        sb.Append(node.Payload).Append(node.P.A).Append(node.P.B).Append(node.P.N).Append(node.Items[1]);
        Console.WriteLine(sb.ToString());
    }

    static int Main()
    {
        Work();
        NullReferences();
        return 0;
    }
}
"#;

const EXPECTED: &str = "5528408484 97 516 cast index 80000 359988 19900 collected 1,3,5,9\n\
    null null null null null null stored | null null null null null null stored | \
    null null null null null null stored | zab7w\n";

/// `dotnet` with everything it writes kept inside `dir`, and without its build servers,
/// which would stay behind.
fn dotnet(program: &Path, dir: &Path) -> Command {
    let mut command = Command::new(program);
    command
        .env("HOME", dir.join("home"))
        .env("DOTNET_CLI_HOME", dir.join("home"))
        .env("NUGET_PACKAGES", dir.join("nuget"))
        .env("DOTNET_NOLOGO", "1")
        .env("DOTNET_CLI_TELEMETRY_OPTOUT", "1")
        .env("MSBUILDDISABLENODEREUSE", "1")
        .env("DOTNET_DbgEnableMiniDump", "0")
        .env_remove("DOTNET_ROOT");
    command
}

/// The installed runtime of the version this was tried with: its root and its directory
/// (`<root>/shared/Microsoft.NETCore.App/<version>`).
fn installed_runtime() -> Option<(PathBuf, PathBuf)> {
    let listed = Command::new("dotnet")
        .arg("--list-runtimes")
        .output()
        .ok()?;
    String::from_utf8_lossy(&listed.stdout)
        .lines()
        .filter_map(|line| {
            let mut words = line.split_whitespace();
            let (name, version, at) = (words.next()?, words.next()?, words.next()?);
            if name != "Microsoft.NETCore.App" || !version.starts_with(TRIED_WITH) {
                return None;
            }
            let at = Path::new(at.strip_prefix('[')?.strip_suffix(']')?);
            Some((at.parent()?.parent()?.to_path_buf(), at.join(version)))
        })
        .next_back()
}

fn copy_tree(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let target = to.join(entry.file_name());
        if entry.path().is_dir() {
            copy_tree(&entry.path(), &target);
        } else {
            std::fs::copy(entry.path(), &target).unwrap();
        }
    }
}

#[test]
fn the_runtime_of_dotnet_runs_programs_after_the_rewrite() {
    let Some((root, runtime)) = installed_runtime() else {
        eprintln!("SKIP: no .NET runtime of version {TRIED_WITH}x is installed");
        return;
    };
    let dir = test_dir();
    let dir = dir.path();

    // The program, compiled by the installed SDK.
    let app = dir.join("app");
    std::fs::create_dir_all(&app).unwrap();
    std::fs::write(app.join("app.csproj"), PROJECT).unwrap();
    std::fs::write(app.join("Program.cs"), PROGRAM).unwrap();
    let built = dotnet(Path::new("dotnet"), dir)
        .current_dir(&app)
        .args(["build", "-c", "Release", "--disable-build-servers"])
        .args(["-nodeReuse:false", "-p:UseSharedCompilation=false", "-o"])
        .arg(dir.join("out"))
        .output();
    let program = dir.join("out/app.dll");
    match built {
        Ok(built) if built.status.success() && program.exists() => {}
        Ok(built) => {
            eprintln!(
                "SKIP: the .NET SDK did not build the test program:\n{}",
                String::from_utf8_lossy(&built.stdout)
            );
            return;
        }
        Err(e) => {
            eprintln!("SKIP: no .NET SDK: {e}");
            return;
        }
    }

    // A runtime of our own: the host and the files of the runtime, nothing else.
    let own = dir.join("root");
    let own_runtime = own.join(runtime.strip_prefix(&root).unwrap());
    std::fs::create_dir_all(&own).unwrap();
    std::fs::copy(root.join("dotnet"), own.join("dotnet")).unwrap();
    copy_tree(&root.join("host"), &own.join("host"));
    copy_tree(&runtime, &own_runtime);
    let run = || {
        let out = dotnet(&own.join("dotnet"), dir)
            .env("DOTNET_ROOT", &own)
            .arg(&program)
            .output()
            .expect("dotnet");
        (
            out.status.code(),
            String::from_utf8_lossy(&out.stdout).into_owned(),
        )
    };
    assert_eq!(
        run(),
        (Some(0), EXPECTED.to_string()),
        "the original runtime"
    );

    // The runtime itself, its compiler, and one of the libraries of its class library.
    for (library, at_least) in [
        ("libcoreclr.so", 100_000),
        ("libclrjit.so", 100_000),
        ("libSystem.Native.so", 1_000),
    ] {
        let rewritten = dir.join(library);
        let result = truant::rewrite(&coverage_config(&runtime.join(library), &rewritten))
            .unwrap_or_else(|e| panic!("{library}: {e:#}"));
        assert!(
            result.blocks_instrumented > at_least,
            "{library}: {} blocks",
            result.blocks_instrumented
        );
        std::fs::copy(&rewritten, own_runtime.join(library)).unwrap();
    }
    assert_eq!(
        run(),
        (Some(0), EXPECTED.to_string()),
        "the rewritten runtime"
    );

    // A hook is a patch as well: none into a template. A write barrier is found by how it
    // begins: `mov %rsi, (%rdi); nopl (%rax); movabs $0xf0f0f0f0f0f0f0f0, %rax`.
    let core = std::fs::read(runtime.join("libcoreclr.so")).unwrap();
    let elf = goblin::elf::Elf::parse(&core).unwrap();
    let text = elf
        .section_headers
        .iter()
        .find(|s| elf.shdr_strtab.get_at(s.sh_name) == Some(".text"))
        .expect(".text");
    let (offset, size) = (text.sh_offset as usize, text.sh_size as usize);
    let barrier = [
        0x48, 0x89, 0x37, 0x0F, 0x1F, 0x00, 0x48, 0xB8, 0xF0, 0xF0, 0xF0, 0xF0, 0xF0, 0xF0, 0xF0,
        0xF0,
    ];
    let at = core[offset..offset + size]
        .windows(barrier.len())
        .position(|w| w == barrier)
        .expect("a write barrier with a placeholder");
    let target = text.sh_addr + at as u64;
    let hooks = write_hooks(
        dir,
        "barrier",
        &format!("[[hook]]\ntarget = \"0x{target:x}\"\nmode = \"pre\"\nshellcode = [0xC3]\n"),
    );
    let mut config = coverage_config(&runtime.join("libcoreclr.so"), &dir.join("hooked"));
    config.hooks = Some(hooks);
    let refused = truant::rewrite(&config).expect_err("a hook in a write barrier");
    let message = format!("{refused:#}");
    assert!(
        message.contains("template of the .NET runtime"),
        "{message}"
    );
}

/// The package cache of the user, from which the packs for the two tests below come. It is
/// only read. Publishing a program that carries its runtime needs packs that the SDK takes
/// from its package source; the tests do not use the network, and without the packs in the
/// cache they are skipped.
fn package_cache() -> Option<PathBuf> {
    std::env::var_os("NUGET_PACKAGES")
        .map(PathBuf::from)
        .or_else(|| Some(Path::new(&std::env::var_os("HOME")?).join(".nuget/packages")))
        .filter(|cache| cache.is_dir())
}

/// Publish the test program with `project` as its project file and `options` for
/// `dotnet publish`, in `dir`: the program, or nothing (and the reason on standard error)
/// when the SDK cannot do it with what is installed and cached.
fn publish(dir: &Path, cache: &Path, project: &str, options: &[&str]) -> Option<PathBuf> {
    let app = dir.join("app");
    std::fs::create_dir_all(&app).unwrap();
    std::fs::write(app.join("app.csproj"), project).unwrap();
    std::fs::write(app.join("Program.cs"), PROGRAM).unwrap();
    // A package source with nothing in it: what is not in the cache is not to be had.
    let no_source = dir.join("no-source");
    std::fs::create_dir_all(&no_source).unwrap();
    let published = dotnet(Path::new("dotnet"), dir)
        .env("NUGET_FALLBACK_PACKAGES", cache)
        .current_dir(&app)
        .args(["publish", "-c", "Release", "-r", "linux-x64"])
        .args(options)
        .args(["--disable-build-servers", "-nodeReuse:false"])
        .args(["-p:UseSharedCompilation=false", "--source"])
        .arg(&no_source)
        .arg("-o")
        .arg(dir.join("published"))
        .output();
    let program = dir.join("published/app");
    match published {
        Ok(published) if published.status.success() && program.exists() => Some(program),
        Ok(published) => {
            eprintln!(
                "SKIP: the .NET SDK did not publish the test program (are the packs it needs \
                 in {}?):\n{}",
                cache.display(),
                String::from_utf8_lossy(&published.stdout)
            );
            None
        }
        Err(e) => {
            eprintln!("SKIP: no .NET SDK: {e}");
            None
        }
    }
}

/// Run a published program: how it ended and what it printed.
fn run_published(program: &Path, dir: &Path) -> (Option<i32>, String) {
    let out = dotnet(program, dir)
        .output()
        .expect("the published program");
    (
        out.status.code(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
    )
}

/// A "single-file" application: the runtime is not a library beside the program but linked
/// into it (the program is `singlefilehost` with the application appended to it). Such a
/// file has no name of a library and offers no function to a host. It is known by the data
/// that a debugger finds a runtime by. It was not recognised at first, and the rewritten
/// program stopped with the assertion above.
#[test]
fn a_program_with_the_runtime_linked_into_it_runs_after_the_rewrite() {
    if installed_runtime().is_none() {
        eprintln!("SKIP: no .NET runtime of version {TRIED_WITH}x is installed");
        return;
    }
    let Some(cache) = package_cache() else {
        eprintln!("SKIP: no package cache to take the runtime pack from");
        return;
    };
    let dir = test_dir();
    let dir = dir.path();
    let options = [
        "--self-contained",
        "-p:PublishSingleFile=true",
        "-p:EnableSingleFileAnalyzer=false",
    ];
    let Some(program) = publish(dir, &cache, PROJECT, &options) else {
        return;
    };
    // The program is the runtime, and nothing in it says so but the data it offers.
    let bytes = std::fs::read(&program).unwrap();
    let elf = goblin::elf::Elf::parse(&bytes).unwrap();
    let offers = |name: &str| {
        elf.dynsyms
            .iter()
            .any(|s| s.st_shndx != 0 && elf.dynstrtab.get_at(s.st_name) == Some(name))
    };
    assert!(elf.soname.is_none() && !offers("coreclr_initialize"));
    assert!(
        offers("g_dacTable"),
        "the program does not offer g_dacTable"
    );

    assert_eq!(
        run_published(&program, dir),
        (Some(0), EXPECTED.to_string()),
        "the original"
    );
    let rewritten = dir.join("rewritten");
    let result =
        truant::rewrite(&coverage_config(&program, &rewritten)).unwrap_or_else(|e| panic!("{e:#}"));
    assert!(
        result.blocks_instrumented > 100_000,
        "{} blocks",
        result.blocks_instrumented
    );
    assert_eq!(
        run_published(&rewritten, dir),
        (Some(0), EXPECTED.to_string()),
        "the rewritten program"
    );
}

/// The newest version of the ahead-of-time compiler of which the cache has all four packs.
fn cached_ahead_of_time_compiler(cache: &Path) -> Option<String> {
    const PACKS: [&str; 4] = [
        "microsoft.dotnet.ilcompiler",
        "runtime.linux-x64.microsoft.dotnet.ilcompiler",
        "microsoft.net.illink.tasks",
        "microsoft.netcore.app.runtime.nativeaot.linux-x64",
    ];
    let numbers = |version: &str| -> Vec<u32> {
        version
            .split('.')
            .map(|part| part.parse().unwrap_or(0))
            .collect()
    };
    std::fs::read_dir(cache.join(PACKS[0]))
        .ok()?
        .filter_map(|entry| entry.ok()?.file_name().into_string().ok())
        .filter(|version| {
            version.starts_with(TRIED_WITH)
                && PACKS
                    .iter()
                    .all(|pack| cache.join(pack).join(version).is_dir())
        })
        .max_by_key(|version| numbers(version))
}

/// A program compiled ahead of time ("Native AOT") is machine code with a small runtime
/// linked in, and that runtime knows a fault by its address as well. A reference is stored
/// through a helper, and a store through a null reference faults inside the helper: the
/// runtime throws a `NullReferenceException` when the address of the fault is one of the
/// places it knows in its helpers. With the store displaced into a trampoline it was not,
/// and the program died of a segmentation fault where the original caught the exception.
///
/// The code that was compiled from the program lies in a section of its own
/// (`__managedcode`) and is not instrumented; what a rewrite instruments of such a program
/// is its runtime.
#[test]
fn a_program_compiled_ahead_of_time_still_throws_for_a_null_reference() {
    if installed_runtime().is_none() {
        eprintln!("SKIP: no .NET runtime of version {TRIED_WITH}x is installed");
        return;
    }
    let Some((cache, version)) = package_cache().and_then(|cache| {
        let version = cached_ahead_of_time_compiler(&cache)?;
        Some((cache, version))
    }) else {
        eprintln!("SKIP: the packs of the ahead-of-time compiler are not in the package cache");
        return;
    };
    let dir = test_dir();
    let dir = dir.path();
    // The compiler of the version that is in the cache, not the one the SDK would fetch.
    let project = PROJECT.replace(
        "  </PropertyGroup>\n",
        &format!(
            "    <PublishAot>true</PublishAot>\n  </PropertyGroup>\n  <ItemGroup>\n    \
             <KnownILCompilerPack Update=\"Microsoft.DotNet.ILCompiler\" \
             ILCompilerPackVersion=\"{version}\" />\n    \
             <KnownILLinkPack Update=\"Microsoft.NET.ILLink.Tasks\" \
             ILLinkPackVersion=\"{version}\" />\n    \
             <KnownRuntimePack Update=\"Microsoft.NETCore.App\" \
             LatestRuntimeFrameworkVersion=\"{version}\" />\n    \
             <KnownFrameworkReference Update=\"Microsoft.NETCore.App\" \
             LatestRuntimeFrameworkVersion=\"{version}\" />\n  </ItemGroup>\n"
        ),
    );
    assert_ne!(project, PROJECT);
    let Some(program) = publish(dir, &cache, &project, &[]) else {
        return;
    };
    assert!(
        truant::detect::is_dotnet_compiled_ahead(&std::fs::read(&program).unwrap()),
        "the program is not known as one compiled ahead of time"
    );

    assert_eq!(
        run_published(&program, dir),
        (Some(0), EXPECTED.to_string()),
        "the original"
    );
    let rewritten = dir.join("rewritten");
    truant::rewrite(&coverage_config(&program, &rewritten)).unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(
        run_published(&rewritten, dir),
        (Some(0), EXPECTED.to_string()),
        "the rewritten program"
    );
}

/// What the test above shows with the real thing, without it: a program that knows a fault
/// by its address. `store` is the helper through which a reference is stored; a store
/// through a null reference faults at its first instruction, and the handler of the fault
/// takes it for a null reference only at that address. The program says what a program
/// compiled ahead of time from .NET code says of itself, and so no instruction of it that
/// can fault is moved.
///
/// `store_through_r14` is the same helper with the reference in R14. In the code of such a
/// runtime that is a register like the others (in a Go program it holds the running
/// goroutine, and nothing read through it can fault): the store through it stays as well.
/// `reads_its_frame` reads through the frame pointer, which holds a frame in every
/// function of such a runtime as it is built for Linux: that holds no patch back.
const KNOWS_ITS_FAULT: &str = r#"
#define _GNU_SOURCE
#include <signal.h>
#include <stdio.h>
#include <ucontext.h>
#include <unistd.h>

/* What a debugger finds the runtime of such a program by. */
__attribute__((visibility("default"), used))
const void *DotNetRuntimeDebugHeader = &DotNetRuntimeDebugHeader;

long store(long *place, long value);
long store_through_r14(long *place, long value);
long reads_its_frame(void);
extern const char store_fault[], store_through_r14_fault[];
__asm__(
    ".text\n"
    ".globl store, store_fault\n"
    ".type store, @function\n"
    "store:\n"
    "store_fault:\n"
    "    movq %rsi, (%rdi)\n"
    "    movl $1, %eax\n"
    "    ret\n"
    ".size store, . - store\n"
    /* The store is where a jump leads: it begins a block. */
    ".globl store_through_r14, store_through_r14_fault\n"
    ".type store_through_r14, @function\n"
    "store_through_r14:\n"
    "    pushq %r14\n"
    "    movq %rdi, %r14\n"
    "    jmp 1f\n"
    "1:\n"
    "store_through_r14_fault:\n"
    "    movq %rsi, (%r14)\n"
    "    movl $1, %eax\n"
    "    popq %r14\n"
    "    ret\n"
    ".size store_through_r14, . - store_through_r14\n"
    /* It gives back the address that it returns to, which it reads from its frame. */
    ".globl reads_its_frame, reads_its_frame_at\n"
    ".type reads_its_frame, @function\n"
    "reads_its_frame:\n"
    "    pushq %rbp\n"
    "    movq %rsp, %rbp\n"
    "    jmp 2f\n"
    "2:\n"
    "reads_its_frame_at:\n"
    "    movq 8(%rbp), %rax\n"
    "    popq %rbp\n"
    "    ret\n"
    ".size reads_its_frame, . - reads_its_frame\n");

static void on_fault(int sig, siginfo_t *info, void *context)
{
    ucontext_t *uc = context;
    const char *at = (const char *)uc->uc_mcontext.gregs[REG_RIP];
    long *sp = (long *)uc->uc_mcontext.gregs[REG_RSP];
    (void)sig;
    (void)info;
    if (at == store_through_r14_fault) {
        /* That helper has saved the register that it uses. */
        uc->uc_mcontext.gregs[REG_R14] = *sp++;
    } else if (at != store_fault) {
        static const char message[] = "a fault at an address that the runtime does not know\n";
        if (write(2, message, sizeof message - 1)) {}
        _exit(3);
    }
    /* A null reference: the helper returns to its caller and says so. */
    uc->uc_mcontext.gregs[REG_RIP] = sp[0];
    uc->uc_mcontext.gregs[REG_RSP] = (long)(sp + 1);
    uc->uc_mcontext.gregs[REG_RAX] = 0;
}

int main(void)
{
    struct sigaction sa = {0};
    sa.sa_sigaction = on_fault;
    sa.sa_flags = SA_SIGINFO;
    sigaction(SIGSEGV, &sa, 0);
    long cell = 0, other = 0;
    long stored = store(&cell, 7);
    long through_null = store(0, 7);
    printf("stored %ld (the cell holds %ld), through a null reference %ld\n",
           stored, cell, through_null);
    stored = store_through_r14(&other, 9);
    through_null = store_through_r14(0, 9);
    printf("with the reference in r14: stored %ld (the cell holds %ld), "
           "through a null reference %ld\n",
           stored, other, through_null);
    printf("a function reads its frame: %d\n", reads_its_frame() != 0);
    return 0;
}
"#;

#[test]
fn a_runtime_that_knows_a_fault_by_its_address_still_finds_it() {
    if !require_tools(&["gcc", "nm"]) {
        return;
    }
    let dir = test_dir();
    // `-rdynamic`: the program offers its symbols, as the real one offers this one.
    for (name, flags) in [
        ("fixed", &["-rdynamic", "-no-pie"][..]),
        ("pie", &["-rdynamic", "-fPIE", "-pie"][..]),
    ] {
        let original = compile_bin_flags(dir.path(), name, KNOWS_ITS_FAULT, flags);
        assert!(
            truant::detect::is_dotnet_compiled_ahead(&std::fs::read(&original).unwrap()),
            "{name}: the program does not say what it is"
        );
        let want = run_capture(&original, &[]);
        assert_eq!(
            String::from_utf8_lossy(&want.stdout),
            "stored 1 (the cell holds 7), through a null reference 0\n\
             with the reference in r14: stored 1 (the cell holds 9), \
             through a null reference 0\n\
             a function reads its frame: 1\n",
            "{name}: {}",
            want.describe()
        );
        let rewritten = dir.path().join(format!("{name}_rewritten"));
        rewrite_coverage(&original, &rewritten);
        assert_same_behaviour(&original, &rewritten, &[]);

        let before = std::fs::read(&original).unwrap();
        let after = std::fs::read(&rewritten).unwrap();
        let elf = goblin::elf::Elf::parse(&before).unwrap();
        // Whether the bytes of the file are as they were, from `from` up to `to` behind
        // the place that `symbol` names.
        let unchanged = |symbol: &str, from: usize, to: usize| {
            let va = find_symbol_va(&original, symbol)
                .unwrap_or_else(|| panic!("{name}: the symbol {symbol}"));
            let offset = elf
                .program_headers
                .iter()
                .find(|ph| {
                    ph.p_type == goblin::elf::program_header::PT_LOAD
                        && (ph.p_vaddr..ph.p_vaddr + ph.p_filesz).contains(&va)
                })
                .map(|ph| (va - ph.p_vaddr + ph.p_offset) as usize)
                .unwrap_or_else(|| panic!("{name}: {symbol} is in no segment"));
            before[offset + from..offset + to] == after[offset + from..offset + to]
        };
        // Each store is where it was, and the instruction behind it has the patch.
        for store in ["store", "store_through_r14_fault"] {
            assert!(
                unchanged(store, 0, 3),
                "{name}: {store}: the store was moved"
            );
            assert!(
                !unchanged(store, 3, 8),
                "{name}: {store}: the instruction behind the store has no patch"
            );
        }
        // What reads the frame has the patch itself.
        assert!(
            !unchanged("reads_its_frame_at", 0, 5),
            "{name}: the read of the frame holds its patch back"
        );
    }
}
