/* Allocator entry points the guard-page allocator has to cover, and blocks it did not make.
 *
 * glibc has more allocation functions than malloc, calloc, realloc and the aligned ones.
 * Those the preload library does not replace run glibc's own code: valloc and pvalloc return
 * unguarded memory, reallocarray hands a guard-page block to glibc's realloc (which aborts or
 * corrupts the heap), and malloc_usable_size reads a header that is not there. And a pointer
 * that the library did not allocate at all (one from before it took effect, from another
 * allocator, from a function it does not replace) used to lose its contents in realloc,
 * because the old size was unknown and nothing was copied.
 *
 * usage: sanitiser_interposers                      run the checks, print OK or FAIL lines
 *        sanitiser_interposers <function> <size>    allocate <size> bytes with valloc,
 *            pvalloc or reallocarray, write one byte past the end, free: must fault
 * A fault is caught here and turned into exit code 139 (see sanitiser_canary.c).
 *
 * NO_PVALLOC, NO_REALLOCARRAY and NO_USABLE_SIZE leave out what a variant does not have. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#ifndef NO_PVALLOC
#include <malloc.h>
#endif

#ifdef NO_USABLE_SIZE
#define HAVE_USABLE 0
#else
#define HAVE_USABLE 1
size_t malloc_usable_size(void *);
#endif

static int failures;

static void fail(const char *what)
{
    printf("FAIL: %s\n", what);
    failures++;
}

#define CHECK(cond, what)                                                                      \
    do {                                                                                       \
        if (!(cond))                                                                           \
            fail(what);                                                                        \
    } while (0)

static int all_bytes(const unsigned char *p, size_t n, unsigned char v)
{
    for (size_t i = 0; i < n; i++)
        if (p[i] != v)
            return 0;
    return 1;
}

static void on_segv(int sig)
{
    (void)sig;
    static const char msg[] = "SIGSEGV\n";
    ssize_t n = write(2, msg, sizeof msg - 1);
    (void)n;
    _exit(139);
}

static void catch_segv(void)
{
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = on_segv;
    sigaction(SIGSEGV, &sa, NULL);
}

/* Allocate with `fn`, write one byte past the end of the request, free the block. */
static int overflow_case(const char *fn, size_t size)
{
    unsigned char *p = NULL;
    size_t asked = size;
    if (strcmp(fn, "valloc") == 0) {
        p = valloc(size);
    }
#ifndef NO_PVALLOC
    else if (strcmp(fn, "pvalloc") == 0) {
        p = pvalloc(size);
        long page = sysconf(_SC_PAGESIZE);
        asked = (size + (size_t)page - 1) / (size_t)page * (size_t)page; /* rounded up */
        if (asked == 0)
            asked = (size_t)page;
    }
#endif
#ifndef NO_REALLOCARRAY
    else if (strcmp(fn, "reallocarray") == 0) {
        unsigned char *q = malloc(8);
        p = reallocarray(q, size / 4, 4);
    }
#endif
    else {
        fprintf(stderr, "unknown function %s\n", fn);
        return 2;
    }
    if (!p) {
        printf("allocation failed\n");
        return 3;
    }
    catch_segv();
    volatile unsigned char *end = p + asked;
    *end = 'X';
    free(p);
    printf("SURVIVED\n");
    return 0;
}

static void check_usable_size(void)
{
#if HAVE_USABLE
    size_t sizes[] = {1, 15, 16, 17, 100, 4096, 5000};
    for (size_t i = 0; i < sizeof sizes / sizeof sizes[0]; i++) {
        unsigned char *p = malloc(sizes[i]);
        CHECK(p != NULL, "malloc");
        if (!p)
            continue;
        size_t n = malloc_usable_size(p);
        CHECK(n >= sizes[i], "malloc_usable_size is smaller than the request");
        /* Using all of what is reported must be fine. */
        if (n >= sizes[i] && n < sizes[i] + 4096)
            memset(p, 0xAB, n);
        free(p);
    }
    unsigned char *c = calloc(3, 7);
    CHECK(c && malloc_usable_size(c) >= 21, "malloc_usable_size of a calloc block");
    c = realloc(c, 100);
    CHECK(c && malloc_usable_size(c) >= 100, "malloc_usable_size of a realloc block");
    free(c);
    CHECK(malloc_usable_size(NULL) == 0, "malloc_usable_size(NULL)");
#endif
}

static void check_reallocarray(void)
{
#ifndef NO_REALLOCARRAY
    unsigned char *p = reallocarray(NULL, 10, 10);
    CHECK(p != NULL, "reallocarray(NULL, 10, 10)");
    if (!p)
        return;
    memset(p, 'R', 100);
    unsigned char *q = reallocarray(p, 20, 10);
    CHECK(q != NULL && all_bytes(q, 100, 'R'), "reallocarray lost the data when growing");
    if (!q)
        return;
    memset(q, 'S', 200);
    unsigned char *s = reallocarray(q, 5, 10);
    CHECK(s != NULL && all_bytes(s, 50, 'S'), "reallocarray lost the data when shrinking");
    if (!s)
        return;

    /* A product that overflows fails with ENOMEM and leaves the block alone. */
    volatile size_t half = SIZE_MAX / 2;
    errno = 0;
    void *r = reallocarray(s, half, 4);
    CHECK(r == NULL && errno == ENOMEM, "reallocarray(p, SIZE_MAX / 2, 4) did not fail with ENOMEM");
    CHECK(all_bytes(s, 50, 'S'), "the block changed after a failed reallocarray");
    free(s);
#endif
}

static void check_valloc(void)
{
    long page = sysconf(_SC_PAGESIZE);
    unsigned char *p = valloc(100);
    CHECK(p != NULL, "valloc(100)");
    if (p) {
        CHECK(((uintptr_t)p & (uintptr_t)(page - 1)) == 0, "valloc block is not page aligned");
        memset(p, 1, 100);
        free(p);
    }
    p = valloc((size_t)page * 3);
    CHECK(p != NULL && ((uintptr_t)p & (uintptr_t)(page - 1)) == 0, "valloc(3 pages)");
    if (p) {
        memset(p, 2, (size_t)page * 3);
        free(p);
    }
    volatile size_t max = SIZE_MAX;
    errno = 0;
    CHECK(valloc(max) == NULL && errno == ENOMEM, "valloc(SIZE_MAX) did not fail with ENOMEM");

#ifndef NO_PVALLOC
    p = pvalloc(100);
    CHECK(p != NULL, "pvalloc(100)");
    if (p) {
        CHECK(((uintptr_t)p & (uintptr_t)(page - 1)) == 0, "pvalloc block is not page aligned");
        /* pvalloc rounds the size up to a whole page, and all of it can be used. */
        memset(p, 3, (size_t)page);
#if HAVE_USABLE
        CHECK(malloc_usable_size(p) >= (size_t)page, "pvalloc(100) holds less than a page");
#endif
        free(p);
    }
    p = pvalloc(0);
    CHECK(p != NULL, "pvalloc(0)");
    if (p) {
        memset(p, 4, (size_t)page);
        free(p);
    }
    errno = 0;
    CHECK(pvalloc(max) == NULL && errno == ENOMEM, "pvalloc(SIZE_MAX) did not fail with ENOMEM");
    errno = 0;
    CHECK(pvalloc(max - 100) == NULL && errno == ENOMEM,
          "pvalloc(SIZE_MAX - 100) (the rounding wraps) did not fail with ENOMEM");
#endif
}

/* A block from the real allocator, not from the preload library, passed to the library. */
static void check_foreign(void)
{
    void *libc = dlopen("libc.so.6", RTLD_NOW);
    void *(*real_malloc)(size_t) = libc ? (void *(*)(size_t))dlsym(libc, "malloc") : NULL;
    if (!real_malloc) {
        printf("foreign skipped\n");
        return;
    }

    unsigned char *p = real_malloc(100);
    CHECK(p != NULL, "the real malloc");
    if (!p)
        return;
    memset(p, 'F', 100);
#if HAVE_USABLE
    CHECK(malloc_usable_size(p) >= 100, "malloc_usable_size of a foreign block");
#endif
    unsigned char *q = realloc(p, 5000);
    CHECK(q != NULL, "realloc of a foreign block returned NULL");
    if (q) {
        CHECK(all_bytes(q, 100, 'F'), "realloc of a foreign block lost its data");
        memset(q, 'G', 5000);
        free(q);
    }

    /* Shrinking keeps what fits. */
    p = real_malloc(200);
    if (p) {
        memset(p, 'H', 200);
        q = realloc(p, 20);
        CHECK(q != NULL && all_bytes(q, 20, 'H'), "shrinking a foreign block lost its data");
        free(q);
    }

    /* A foreign block can be freed through the library, and realloc(p, 0) frees it. */
    p = real_malloc(64);
    CHECK(p != NULL, "the real malloc");
    free(p);
    p = real_malloc(64);
    CHECK(p != NULL, "the real malloc");
    CHECK(realloc(p, 0) == NULL, "realloc(foreign, 0) did not return NULL");

    /* A big block of the real allocator is a mapping of its own, and the 32 bytes in front of
     * the pointer, where the library looks for its header, are normally on an unmapped page.
     * The library must not fault on that. */
    p = real_malloc(1 << 20);
    CHECK(p != NULL, "the real malloc of 1 MiB");
    if (p) {
        memset(p, 'L', 4096);
        q = realloc(p, 2 << 20);
        CHECK(q != NULL && all_bytes(q, 4096, 'L'), "realloc of a large foreign block");
        free(q);
    }
    p = real_malloc(1 << 20);
    CHECK(p != NULL, "the real malloc of 1 MiB");
    free(p);
    printf("foreign ok\n");
}

int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    if (argc >= 3)
        return overflow_case(argv[1], (size_t)strtoul(argv[2], NULL, 10));

    check_usable_size();
    check_reallocarray();
    check_valloc();
    check_foreign();
    printf(failures ? "FAILED\n" : "OK\n");
    return failures != 0;
}
