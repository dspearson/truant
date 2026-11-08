//! The inline heap sanitiser of static binaries (guard-page wrappers written in machine
//! code) must fail absurd requests cleanly. It used to add the header and round up to whole
//! pages without checking for wrap-around, so a request for an exabyte got a few pages and
//! a pointer outside them, and calloc(2^32, 2^32) multiplied to zero.

#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

mod common;

use common::*;

const PROGRAM: &str = r#"
#include <errno.h>
#include <malloc.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures;

static void expect_null(const char *what, void *p)
{
    if (p) {
        printf("FAIL: %s returned %p\n", what, p);
        failures++;
    }
}

/* memalign() with an alignment that is not a power of two is not defined: glibc rounds it
 * up, a stricter allocator may refuse. Either is fine as long as a block that comes back
 * is a real one. */
static void expect_null_or_usable(void *p)
{
    if (p) {
        memset(p, 1, 100);
        free(p);
    }
}

int main(void)
{
    /* Volatile, so that the compiler cannot fold the calls away. */
    volatile size_t max = SIZE_MAX;
    volatile size_t wraps_with_header = SIZE_MAX - 4000;
    volatile size_t big_count = (size_t)1 << 32;
    volatile size_t odd_count = ((size_t)1 << 33) + 1;
    volatile size_t huge_align = (size_t)1 << 40;

    expect_null("malloc(SIZE_MAX)", malloc(max));
    expect_null("malloc(SIZE_MAX - 8)", malloc(max - 8));
    expect_null("malloc(SIZE_MAX - 4000)", malloc(wraps_with_header));
    expect_null("malloc(2^47)", malloc((size_t)1 << 47));

    expect_null("calloc(SIZE_MAX, 1)", calloc(max, 1));
    expect_null("calloc(2^32, 2^32)", calloc(big_count, big_count));
    expect_null("calloc(2^33 + 1, 2^32)", calloc(odd_count, big_count));
    expect_null("calloc(2, SIZE_MAX / 2 + 1)", calloc(2, max / 2 + 1));

    void *small = malloc(24);
    if (!small) {
        printf("FAIL: malloc(24)\n");
        failures++;
    } else {
        memset(small, 7, 24);
        expect_null("realloc(p, SIZE_MAX)", realloc(small, max));
        /* The block is still there, untouched, after the failed realloc. */
        if (((unsigned char *)small)[23] != 7) {
            printf("FAIL: the block changed after a failed realloc\n");
            failures++;
        }
        free(small);
    }

    expect_null("memalign(64, SIZE_MAX)", memalign(64, max));
    expect_null("memalign(64, SIZE_MAX - 4000)", memalign(64, wraps_with_header));
    expect_null("memalign(2^40, 100)", memalign(huge_align, 100));
    expect_null_or_usable(memalign(0, 100));
    expect_null_or_usable(memalign(3, 100));
    expect_null("aligned_alloc(64, SIZE_MAX)", aligned_alloc(64, max));

    void *out = (void *)0x1234;
    int rc = posix_memalign(&out, 64, max);
    if (rc == 0) {
        printf("FAIL: posix_memalign(64, SIZE_MAX) succeeded\n");
        failures++;
    }
    rc = posix_memalign(&out, 3, 100);
    if (rc != EINVAL) {
        printf("FAIL: posix_memalign(3, 100) returned %d, not EINVAL\n", rc);
        failures++;
    }
    rc = posix_memalign(&out, 4, 100);
    if (rc != EINVAL) {
        printf("FAIL: posix_memalign(4, 100) returned %d, not EINVAL\n", rc);
        failures++;
    }

    /* Ordinary requests, including aligned ones, still work. */
    char *a = malloc(100);
    char *b = calloc(10, 10);
    void *c = memalign(64, 100);
    void *d = NULL;
    rc = posix_memalign(&d, 128, 200);
    if (!a || !b || !c || rc != 0 || !d) {
        printf("FAIL: an ordinary allocation failed\n");
        failures++;
    } else {
        if (((uintptr_t)c & 63) || ((uintptr_t)d & 127)) {
            printf("FAIL: misaligned block\n");
            failures++;
        }
        for (int i = 0; i < 100; i++) {
            if (b[i]) {
                printf("FAIL: calloc memory not zeroed\n");
                failures++;
                break;
            }
        }
        memset(a, 1, 100);
        free(a);
        free(b);
        free(c);
        free(d);
    }

    printf(failures ? "FAILED\n" : "OK\n");
    return failures != 0;
}
"#;

#[test]
fn absurd_sizes_and_alignments_fail_cleanly() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let dir = test_dir();
    let input = compile_bin_flags(dir.path(), "prog", PROGRAM, &["-static", "-O0"]);
    let output = dir.path().join("prog.heap_san");
    let mut config = coverage_config(&input, &output);
    config.heap_san = true;
    let result = truant::rewrite(&config).expect("heap-san rewrite failed");
    assert!(
        result.preload_lib_path.is_none() && result.heap_san_intercepted >= 5,
        "a static binary is patched inline: {result:?}"
    );

    let original = run_capture(&input, &[]);
    assert_eq!(
        original.code,
        Some(0),
        "the program itself: {}",
        original.describe()
    );
    let got = run_capture(&output, &[]);
    assert_eq!(got.code, Some(0), "{}", got.describe());
    assert_eq!(
        String::from_utf8_lossy(&got.stdout),
        "OK\n",
        "{}",
        got.describe()
    );
}
