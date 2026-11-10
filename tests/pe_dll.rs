//! Rewritten DLLs under Wine: the instrumentation must not change what `DllMain` sees, must
//! start once (at process attach), and a DLL that has no entry point at all still has to load.
//!
//! A small host program loads the DLL, uses it from a second thread as well, and prints what
//! the DLL's `DllMain` was told. The rewritten DLL has to produce the same report as the
//! original. The tests skip when Wine or MinGW is missing.

mod common;

use truant::rewrite;

/// A DLL whose DllMain records what it is called with.
const DLL_SRC: &str = r#"
#include <windows.h>
#include <stdio.h>
static volatile LONG attaches, detaches, thread_attaches, thread_detaches;
static HINSTANCE saved_inst;
static LPVOID saved_reserved;
BOOL WINAPI DllMain(HINSTANCE h, DWORD reason, LPVOID reserved) {
    switch (reason) {
    case DLL_PROCESS_ATTACH: attaches++; saved_inst = h; saved_reserved = reserved; break;
    case DLL_PROCESS_DETACH: detaches++; break;
    case DLL_THREAD_ATTACH: thread_attaches++; break;
    case DLL_THREAD_DETACH: thread_detaches++; break;
    }
    return TRUE;
}
__declspec(dllexport) int work(int x) {
    int s = 0;
    for (int i = 0; i < x; i++) s += (i % 3) ? i : -i;
    return s;
}
__declspec(dllexport) void report(char *buf, int n, void *module) {
    snprintf(buf, n, "attach=%ld thread_attach=%ld inst_ok=%d reserved_null=%d",
             (long)attaches, (long)thread_attaches, saved_inst == (HINSTANCE)module,
             saved_reserved == NULL);
}
"#;

/// A DLL without a CRT and without `DllMain`: the linker leaves `AddressOfEntryPoint` at 0.
const NO_ENTRY_DLL_SRC: &str = r#"
__declspec(dllexport) int work(int x) {
    int s = 0;
    for (int i = 0; i < x; i++) s += (i % 3) ? i : -i;
    return s;
}
"#;

/// Loads the DLL named on the command line, uses it from the main thread and from three
/// more, and prints what it can tell. `views` counts the 64 KiB shared mappings of this
/// process: the init code of a rewritten DLL adds one when it attaches to the coverage map.
const HOST_SRC: &str = r#"
#include <windows.h>
#include <stdio.h>
typedef int (*work_t)(int);
typedef void (*report_t)(char *, int, void *);
static int views(void) {
    int n = 0;
    MEMORY_BASIC_INFORMATION mbi;
    char *p = 0;
    while (VirtualQuery(p, &mbi, sizeof mbi) == sizeof mbi) {
        if (mbi.State == MEM_COMMIT && mbi.Type == MEM_MAPPED && mbi.RegionSize == 0x10000 &&
            mbi.Protect == PAGE_READWRITE) n++;
        p = (char *)mbi.BaseAddress + mbi.RegionSize;
        if ((size_t)p == 0) break;
    }
    return n;
}
static work_t work;
static DWORD WINAPI thread_main(LPVOID arg) { (void)arg; return (DWORD)work(7); }
int main(int argc, char **argv) {
    if (argc < 2) return 2;
    int before = views();
    HMODULE m = LoadLibraryA(argv[1]);
    if (!m) { printf("load failed: %lu\n", GetLastError()); return 1; }
    work = (work_t)GetProcAddress(m, "work");
    report_t report = (report_t)GetProcAddress(m, "report");
    if (!work) { printf("work is missing\n"); return 1; }
    int after_load = views();
    printf("work=%d\n", work(20));
    for (int i = 0; i < 3; i++) {
        HANDLE t = CreateThread(NULL, 0, thread_main, NULL, 0, NULL);
        WaitForSingleObject(t, 10000);
        CloseHandle(t);
    }
    int after_threads = views();
    if (report) {
        char buf[200];
        report(buf, sizeof buf, m);
        printf("%s\n", buf);
    } else {
        printf("report=none\n");
    }
    printf("views_added_by_load=%d views_added_by_threads=%d\n", after_load - before,
           after_threads - after_load);
    return 0;
}
"#;

fn lines(text: &str) -> Vec<String> {
    text.lines().map(|l| l.trim_end().to_string()).collect()
}

/// The lines of the host's report that do not depend on the instrumentation.
fn stable(text: &str) -> Vec<String> {
    lines(text)
        .into_iter()
        .filter(|l| !l.starts_with("views_"))
        .collect()
}

fn dll_behaves_like_the_original(bits: u32) {
    if !common::require_wine_pe(bits == 32) {
        return;
    }
    let td = common::test_dir();
    let dll = common::compile_pe_with(td.path(), "dll", DLL_SRC, bits, &["-shared", "-O1"])
        .expect("MinGW compile failed");
    let host = common::compile_pe_with(td.path(), "host", HOST_SRC, bits, &["-O1"])
        .expect("MinGW compile failed");
    let harness = common::compile_shm_harness(td.path()).expect("harness");
    let outdir = td.path().join("out");
    std::fs::create_dir(&outdir).unwrap();
    let rewritten = outdir.join("dll_rw.dll");
    rewrite(&common::coverage_config(&dll, &rewritten)).expect("coverage rewrite of the DLL");

    let original = common::run_under_shm(&harness, &host, &[&common::wine_path(&dll)])
        .expect("harness ran the original");
    let after = common::run_under_shm(&harness, &host, &[&common::wine_path(&rewritten)])
        .expect("harness ran the rewrite");

    // DllMain was told the same things in both runs (reason codes, module handle, reserved).
    assert!(
        original
            .target_stdout
            .contains("attach=1 thread_attach=3 inst_ok=1 reserved_null=1"),
        "the original's report is not what the test expects: {}",
        original.target_stdout
    );
    assert_eq!(
        stable(&after.target_stdout),
        stable(&original.target_stdout)
    );
    assert_eq!(after.target_exit, original.target_exit);

    // Coverage reached the shared memory, and the init code ran once: one new 64 KiB view
    // when the DLL attached, none for the three threads that started afterwards.
    assert_eq!(original.edges, 0);
    assert!(after.edges > 0, "no coverage: {}", after.outcome.describe());
    assert!(
        after
            .target_stdout
            .contains("views_added_by_load=1 views_added_by_threads=0"),
        "the init code ran more than once or not at all: {}",
        after.target_stdout
    );
}

#[test]
fn pe64_dll_gets_the_arguments_of_dllmain_and_inits_once() {
    dll_behaves_like_the_original(64);
}

#[test]
fn pe32_dll_gets_the_arguments_of_dllmain_and_inits_once() {
    dll_behaves_like_the_original(32);
}

fn dll_without_an_entry_point_gets_one(bits: u32) {
    if !common::require_wine_pe(bits == 32) {
        return;
    }
    let td = common::test_dir();
    let flags = ["-shared", "-nostartfiles", "-nodefaultlibs", "-O1", "-s"];
    let dll = common::compile_pe_with(td.path(), "noentry", NO_ENTRY_DLL_SRC, bits, &flags)
        .expect("MinGW compile failed");
    let bytes = std::fs::read(&dll).unwrap();
    let layout = common::pe_layout(&bytes);
    let entry = u32::from_le_bytes(bytes[layout.opt + 16..layout.opt + 20].try_into().unwrap());
    assert_eq!(
        entry, 0,
        "the linker was expected to leave the entry point unset"
    );

    let host = common::compile_pe_with(td.path(), "host", HOST_SRC, bits, &["-O1"])
        .expect("MinGW compile failed");
    let harness = common::compile_shm_harness(td.path()).expect("harness");
    let outdir = td.path().join("out");
    std::fs::create_dir(&outdir).unwrap();
    let rewritten = outdir.join("noentry_rw.dll");
    rewrite(&common::coverage_config(&dll, &rewritten)).expect("coverage rewrite of the DLL");

    let original = common::run_under_shm(&harness, &host, &[&common::wine_path(&dll)])
        .expect("harness ran the original");
    let after = common::run_under_shm(&harness, &host, &[&common::wine_path(&rewritten)])
        .expect("harness ran the rewrite");
    assert!(
        original.target_stdout.contains("work="),
        "the original did not run: {}",
        original.outcome.describe()
    );
    assert_eq!(
        stable(&after.target_stdout),
        stable(&original.target_stdout)
    );
    assert!(after.edges > 0, "no coverage: {}", after.outcome.describe());
}

#[test]
fn pe64_dll_without_an_entry_point_loads_after_the_rewrite() {
    dll_without_an_entry_point_gets_one(64);
}

#[test]
fn pe32_dll_without_an_entry_point_loads_after_the_rewrite() {
    dll_without_an_entry_point_gets_one(32);
}
