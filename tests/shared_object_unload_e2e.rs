//! A rewritten shared object that is unloaded takes its coverage map with it.
//!
//! The init code of a shared object attaches the map every time the object is loaded. The
//! map used to stay where the kernel had put it when the object was unloaded again: a
//! program that loads and unloads a plug-in in a loop had one more mapping after every
//! round, and about 4.4 KiB less memory (200,000 rounds: 888 MB, none of it in the
//! program's own figures; a run that was allowed 4 GB was killed for it after 90 seconds).
//! The map is now mapped inside the object's own image, where the loader's unmapping of
//! the object removes it.

#![cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]

mod common;

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use common::*;

/// A plug-in with state of its own: the constructor runs at every load.
const LIBRARY: &str = r#"
static int loaded;
__attribute__((constructor)) static void up(void) { loaded = 100; }

int work(int x)
{
    int s = loaded++;
    for (int i = 0; i < x; i++) {
        if (i % 3 == 0)
            s += i;
        else
            s -= 1;
    }
    return s;
}
"#;

/// Loads and unloads the library `argv[2]` times, calling it once per round, and reports
/// what the process has mapped: before the first load, while the library is loaded for the
/// first time, and after the last unload. `argv[3]` is the identifier of the coverage map,
/// or -1.
const HOST: &str = r#"
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/shm.h>

/* Counts the mappings of the process. Those of SysV shared memory are counted in *sysv,
 * the size of the last one is left in *sysv_size, and *in_image says whether it starts
 * where a mapping of `file` ends. */
static long mappings(const char *file, long *sysv, unsigned long *sysv_size, int *in_image)
{
    FILE *f = fopen("/proc/self/maps", "r");
    char line[1024];
    long n = 0;
    unsigned long file_end = 0;
    *sysv = 0;
    *sysv_size = 0;
    *in_image = 0;
    while (fgets(line, sizeof line, f)) {
        unsigned long start, end;
        if (sscanf(line, "%lx-%lx", &start, &end) != 2)
            continue;
        n++;
        if (strstr(line, "SYSV")) {
            (*sysv)++;
            *sysv_size = end - start;
            *in_image = start == file_end;
        } else if (file && strstr(line, file)) {
            file_end = end;
        }
    }
    fclose(f);
    return n;
}

static unsigned long attached(int id)
{
    struct shmid_ds ds;
    if (id < 0 || shmctl(id, IPC_STAT, &ds) != 0)
        return 0;
    return (unsigned long)ds.shm_nattch;
}

int main(int argc, char **argv)
{
    if (argc != 4)
        return 2;
    const char *name = strrchr(argv[1], '/') ? strrchr(argv[1], '/') + 1 : argv[1];
    long rounds = atol(argv[2]), sysv, sum = 0;
    int id = atoi(argv[3]), in_image;
    unsigned long size;
    long before = mappings(NULL, &sysv, &size, &in_image);
    for (long i = 0; i < rounds; i++) {
        void *lib = dlopen(argv[1], RTLD_NOW);
        if (!lib) {
            fprintf(stderr, "round %ld: dlopen: %s\n", i, dlerror());
            return 3;
        }
        int (*work)(int) = (int (*)(int))dlsym(lib, "work");
        if (!work)
            return 4;
        sum += work(10);
        if (i == 0) {
            mappings(name, &sysv, &size, &in_image);
            printf("loaded: sysv=%ld size=%lu in_image=%d attached=%lu\n", sysv, size,
                   in_image, attached(id));
        }
        if (dlclose(lib)) {
            fprintf(stderr, "round %ld: dlclose: %s\n", i, dlerror());
            return 5;
        }
    }
    long after = mappings(NULL, &sysv, &size, &in_image);
    printf("unloaded: grown=%ld sysv=%ld attached=%lu sum=%ld\n", after - before, sysv,
           attached(id), sum);
    return 0;
}
"#;

/// The same number of rounds for every run. The edge into `work` is taken once per round,
/// and a counter of the map holds up to 255.
const ROUNDS: usize = 200;

struct Built {
    _dir: tempfile::TempDir,
    host: PathBuf,
    original: PathBuf,
    rewritten: PathBuf,
}

fn build() -> Built {
    let dir = test_dir();
    let original = compile_so(dir.path(), "libplug", LIBRARY);
    let host = compile_bin_flags(dir.path(), "host", HOST, &["-ldl"]);
    let rewritten = dir.path().join("libplug.rewritten.so");
    rewrite_coverage(&original, &rewritten);
    Built {
        _dir: dir,
        host,
        original,
        rewritten,
    }
}

/// The two lines the host prints.
fn report(host: &Path, library: &Path, shm: Option<&Shm>) -> (String, String) {
    let mut cmd = Command::new(host);
    cmd.arg(library).arg(ROUNDS.to_string());
    match shm {
        Some(shm) => {
            cmd.arg(shm.id().to_string())
                .env("__AFL_SHM_ID", shm.id().to_string());
        }
        None => {
            cmd.arg("-1").env_remove("__AFL_SHM_ID");
        }
    }
    let out = run_command_with_limit(cmd, Duration::from_secs(60));
    assert!(!out.timed_out, "hung: {}", out.describe());
    assert_eq!(out.code, Some(0), "{}", out.describe());
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    let mut lines = text.lines().map(str::to_string);
    let loaded = lines.next().expect("the line about the loaded library");
    let unloaded = lines.next().expect("the line about the unloaded library");
    (loaded, unloaded)
}

/// What the original library makes the host print when no map is around: nothing of SysV
/// shared memory, no mapping more after the last unload than before the first load.
fn expected_without_a_map(built: &Built) -> (String, String) {
    let lines = report(&built.host, &built.original, None);
    assert_eq!(lines.0, "loaded: sysv=0 size=0 in_image=0 attached=0");
    assert!(
        lines
            .1
            .starts_with("unloaded: grown=0 sysv=0 attached=0 sum="),
        "{}",
        lines.1
    );
    lines
}

/// The test's own attachment of the map is one; the library's is the second.
fn check_with_a_map(built: &Built, library: &Path, map_size: usize) {
    let (_, without) = expected_without_a_map(built);
    let sum = without.rsplit(' ').next().unwrap();

    let shm = Shm::with_size(map_size);
    let (loaded, unloaded) = report(&built.host, library, Some(&shm));
    // One mapping of shared memory while the library is loaded: as long as the part of the
    // map the coverage code writes to, however big the map is, and inside the library's
    // image, directly behind what is mapped from its file.
    assert_eq!(
        loaded,
        format!("loaded: sysv=1 size={MAP_SIZE} in_image=1 attached=2"),
        "map of {map_size} bytes"
    );
    // Gone with the library, every time, and the program computed what it computes with
    // the original.
    assert_eq!(
        unloaded,
        format!("unloaded: grown=0 sysv=0 attached=1 {sum}"),
        "map of {map_size} bytes"
    );
    // Every round reported its coverage: the library's data is new at every load, so every
    // round takes the same edges, once each.
    let counts = shm.snapshot();
    assert!(
        counts.iter().any(|&c| usize::from(c) == ROUNDS),
        "no edge was counted {ROUNDS} times: {:?}",
        counts.iter().filter(|&&c| c != 0).collect::<Vec<_>>()
    );
}

#[test]
fn an_unloaded_library_leaves_no_mapping_of_the_map_behind() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let built = build();
    check_with_a_map(&built, &built.rewritten, MAP_SIZE);
}

/// afl-fuzz can be given a bigger map than a target fills (AFL_MAP_SIZE), and recent
/// versions allocate one before they know the target. All of it is attached first.
#[test]
fn a_map_bigger_than_the_coverage_code_needs_is_let_go_of_as_well() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let built = build();
    check_with_a_map(&built, &built.rewritten, 4 * MAP_SIZE);
    check_with_a_map(&built, &built.rewritten, 128 * MAP_SIZE);
}

#[test]
fn without_a_map_the_rewritten_library_maps_nothing_more_than_the_original() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let built = build();
    let expected = expected_without_a_map(&built);
    assert_eq!(report(&built.host, &built.rewritten, None), expected);
}

/// The place for the map is part of the file. `strip` rewrites the program headers from
/// the sections: memory behind the end of a segment's last section would be dropped, and
/// the init code would map the coverage map over whatever the loader put there instead.
#[test]
fn a_stripped_library_still_has_room_for_its_map() {
    if !require_tools(&["gcc", "strip"]) {
        return;
    }
    let built = build();
    let stripped = built.rewritten.with_file_name("libplug.stripped.so");
    let status = Command::new("strip")
        .arg("-o")
        .arg(&stripped)
        .arg(&built.rewritten)
        .status()
        .expect("strip runs");
    assert!(status.success(), "strip failed");
    check_with_a_map(&built, &stripped, MAP_SIZE);
}
