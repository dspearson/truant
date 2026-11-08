/* posix_memalign, aligned_alloc and memalign: what they accept, what they return, and the
 * alignment of what comes back.
 *
 * The guard-page allocator masks the address of a block with alignment - 1. For an alignment
 * that is not a power of two that puts the pointer, and the header in front of it, outside
 * the mapping (the library then corrupted whatever lay there). posix_memalign also returned
 * ENOMEM for every failure, and set errno besides, though it reports errors through its
 * return value.
 *
 * usage: sanitiser_aligned                              run the checks, print OK or FAIL lines
 *        sanitiser_aligned <function> <alignment> <size> [<extra>]
 *            allocate with posix_memalign, aligned_alloc, memalign or valloc, write <extra>
 *            bytes (default 1) past the end of the block, free it: with <extra> 1 this must
 *            fault, with 0 it must print SURVIVED
 * A fault is caught here and turned into exit code 139 (see sanitiser_canary.c).
 *
 * NO_MEMALIGN and NO_ALIGNED_ALLOC leave out the calls a variant does not have.
 * FAKE_PAGE_SIZE=<n> makes sysconf(_SC_PAGESIZE) report <n>, to see that the library follows
 * the page size it is told (the program must be linked with -rdynamic to put its sysconf in
 * front of libc's). The kernel's pages are still the real ones, which the library meets when
 * it looks at memory next to a block that is "one page" away, so with a pretended page size
 * only the alignment of valloc blocks is checked, and those blocks are not freed. */
#define _GNU_SOURCE
#include <errno.h>
#include <signal.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#ifndef NO_MEMALIGN
#include <malloc.h>
#endif
#ifdef FAKE_PAGE_SIZE
#include <dlfcn.h>
#ifndef RTLD_NEXT
#define RTLD_NEXT ((void *)-1l)
#endif

long sysconf(int name)
{
    static long (*real)(int);
    if (name == _SC_PAGESIZE)
        return FAKE_PAGE_SIZE;
    if (!real)
        real = (long (*)(int))dlsym(RTLD_NEXT, "sysconf");
    return real(name);
}
#endif

static int failures;

static void fail(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    printf("FAIL: ");
    vprintf(fmt, ap);
    printf("\n");
    va_end(ap);
    failures++;
}

#define SENTINEL ((void *)0x1234)
#define ERRNO_MARK 4321

static int aligned_to(const void *p, size_t a)
{
    return ((uintptr_t)p & (a - 1)) == 0;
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

/* Allocate with `fn`, write `extra` bytes past the end of the request, free the block. */
static int overflow_case(const char *fn, size_t alignment, size_t size, size_t extra)
{
    void *p = NULL;
    if (strcmp(fn, "posix_memalign") == 0) {
        if (posix_memalign(&p, alignment, size) != 0)
            p = NULL;
    }
#ifndef NO_ALIGNED_ALLOC
    else if (strcmp(fn, "aligned_alloc") == 0) {
        p = aligned_alloc(alignment, size);
    }
#endif
#ifndef NO_MEMALIGN
    else if (strcmp(fn, "memalign") == 0) {
        p = memalign(alignment, size);
    }
#endif
    else if (strcmp(fn, "valloc") == 0) {
        p = valloc(size);
    } else {
        fprintf(stderr, "unknown function %s\n", fn);
        return 2;
    }
    if (!p) {
        printf("allocation failed\n");
        return 3;
    }
    if (!aligned_to(p, strcmp(fn, "valloc") == 0 ? (size_t)sysconf(_SC_PAGESIZE) : alignment)) {
        printf("misaligned\n");
        return 4;
    }
    memset(p, 0x5A, size);
    catch_segv();
    for (size_t i = 0; i < extra; i++)
        ((volatile unsigned char *)p)[size + i] = 'X';
    free(p);
    printf("SURVIVED\n");
    return 0;
}

static void check_posix_memalign(void)
{
    /* Not a power of two, or smaller than a pointer: EINVAL, nothing allocated, *memptr and
     * errno untouched. */
    const size_t bad[] = {0,
                          1,
                          sizeof(void *) / 2,
                          3,
                          sizeof(void *) + 1,
                          3 * sizeof(void *),
                          24,
                          100,
                          4097,
                          ((size_t)1 << 20) + 16,
                          SIZE_MAX,
                          ((size_t)1 << 63) + 8};
    for (size_t i = 0; i < sizeof bad / sizeof bad[0]; i++) {
        volatile size_t a = bad[i];
        void *out = SENTINEL;
        errno = ERRNO_MARK;
        int rc = posix_memalign(&out, a, 100);
        if (rc != EINVAL)
            fail("posix_memalign(alignment %zu) returned %d, wanted EINVAL", (size_t)a, rc);
        if (out != SENTINEL) {
            fail("posix_memalign(alignment %zu) changed *memptr", (size_t)a);
            if (out)
                free(out);
        }
        if (errno != ERRNO_MARK)
            fail("posix_memalign(alignment %zu) changed errno to %d", (size_t)a, errno);
    }

    /* Powers of two from a pointer's size up: fine, aligned, usable, errno untouched, also
     * when the size is zero. */
    const size_t good[] = {sizeof(void *), 16, 32, 64, 128, 4096, 8192, 65536, (size_t)1 << 20};
    const size_t sizes[] = {0, 1, 100, 5000};
    for (size_t i = 0; i < sizeof good / sizeof good[0]; i++) {
        for (size_t j = 0; j < sizeof sizes / sizeof sizes[0]; j++) {
            volatile size_t a = good[i];
            void *out = SENTINEL;
            errno = ERRNO_MARK;
            int rc = posix_memalign(&out, a, sizes[j]);
            if (rc != 0 || out == NULL || out == SENTINEL) {
                fail("posix_memalign(alignment %zu, size %zu) returned %d with %p", (size_t)a,
                     sizes[j], rc, out);
                continue;
            }
            if (!aligned_to(out, a))
                fail("posix_memalign(alignment %zu, size %zu) returned %p, not aligned", (size_t)a,
                     sizes[j], out);
            if (errno != ERRNO_MARK)
                fail("posix_memalign(alignment %zu, size %zu) changed errno to %d", (size_t)a,
                     sizes[j], errno);
            memset(out, 0x5A, sizes[j]);
            free(out);
        }
    }

    /* Two blocks of size 0 are two blocks. */
    void *p1 = SENTINEL, *p2 = SENTINEL;
    if (posix_memalign(&p1, 64, 0) != 0 || posix_memalign(&p2, 64, 0) != 0 || p1 == p2)
        fail("posix_memalign(64, 0) did not return two distinct pointers");
    else {
        free(p1);
        free(p2);
    }

    /* Valid but impossible: ENOMEM through the return value, errno and *memptr untouched. */
    volatile size_t max = SIZE_MAX;
    volatile size_t huge_align = (size_t)1 << 40, absurd_align = (size_t)1 << 62;
    const size_t impossible[][2] = {{64, max}, {huge_align, 100}, {absurd_align, 100}};
    for (size_t i = 0; i < sizeof impossible / sizeof impossible[0]; i++) {
        void *out = SENTINEL;
        errno = ERRNO_MARK;
        int rc = posix_memalign(&out, impossible[i][0], impossible[i][1]);
        if (rc != ENOMEM)
            fail("posix_memalign(alignment %zu, size %zu) returned %d, wanted ENOMEM",
                 impossible[i][0], impossible[i][1], rc);
        if (out != SENTINEL)
            fail("a failed posix_memalign changed *memptr");
        if (errno != ERRNO_MARK)
            fail("a failed posix_memalign changed errno to %d", errno);
    }
}

#ifndef NO_ALIGNED_ALLOC
static void check_aligned_alloc(void)
{
    const size_t bad[] = {0, 3, 24, 100, 4097, SIZE_MAX};
    for (size_t i = 0; i < sizeof bad / sizeof bad[0]; i++) {
        volatile size_t a = bad[i];
        errno = 0;
        void *p = aligned_alloc(a, 64);
        if (p != NULL || errno != EINVAL) {
            fail("aligned_alloc(alignment %zu) returned %p with errno %d, wanted NULL and EINVAL",
                 (size_t)a, p, errno);
            free(p);
        }
    }

    /* A size that is not a multiple of the alignment is accepted (as by glibc). */
    const size_t good[] = {1, 2, 8, 16, 64, 4096, 65536};
    for (size_t i = 0; i < sizeof good / sizeof good[0]; i++) {
        const size_t a = good[i];
        const size_t sizes[] = {0, 1, 100, a, 2 * a};
        for (size_t j = 0; j < sizeof sizes / sizeof sizes[0]; j++) {
            volatile size_t va = a;
            unsigned char *p = aligned_alloc(va, sizes[j]);
            if (p == NULL) {
                fail("aligned_alloc(alignment %zu, size %zu) failed", a, sizes[j]);
                continue;
            }
            if (!aligned_to(p, a))
                fail("aligned_alloc(alignment %zu, size %zu) returned %p, not aligned", a, sizes[j],
                     (void *)p);
            memset(p, 0x5A, sizes[j]);
            free(p);
        }
    }

    volatile size_t huge_align = (size_t)1 << 40;
    errno = 0;
    void *p = aligned_alloc(huge_align, 100);
    if (p != NULL || errno != ENOMEM)
        fail("aligned_alloc(2^40, 100) returned %p with errno %d, wanted NULL and ENOMEM", p,
             errno);
}
#endif

#ifndef NO_MEMALIGN
static void check_memalign(void)
{
    /* memalign takes any alignment, as in glibc: zero and non-powers of two are rounded up. */
    const size_t asked[] = {0, 1, 3, 24, 100, 4096, 5000};
    const size_t got[] = {16, 16, 16, 32, 128, 4096, 8192};
    for (size_t i = 0; i < sizeof asked / sizeof asked[0]; i++) {
        volatile size_t a = asked[i];
        unsigned char *p = memalign(a, 10);
        if (p == NULL) {
            fail("memalign(alignment %zu, 10) failed", (size_t)a);
            continue;
        }
        if (!aligned_to(p, got[i]))
            fail("memalign(alignment %zu, 10) returned %p, not aligned to %zu", (size_t)a, (void *)p,
                 got[i]);
        memset(p, 0x5A, 10);
        free(p);
    }
    volatile size_t huge_align = (size_t)1 << 31;
    errno = 0;
    void *p = memalign(huge_align, 10);
    if (p != NULL || errno != ENOMEM)
        fail("memalign(2^31, 10) returned %p with errno %d, wanted NULL and ENOMEM", p, errno);
}
#endif

static void check_valloc(void)
{
    size_t page = (size_t)sysconf(_SC_PAGESIZE);
    const size_t sizes[] = {0, 1, 100, 5000};
    for (size_t i = 0; i < sizeof sizes / sizeof sizes[0]; i++) {
        unsigned char *p = valloc(sizes[i]);
        if (p == NULL) {
            fail("valloc(%zu) failed", sizes[i]);
            continue;
        }
        if (!aligned_to(p, page))
            fail("valloc(%zu) returned %p, not aligned to the page size %zu", sizes[i], (void *)p,
                 page);
        memset(p, 0x5A, sizes[i]);
#ifndef FAKE_PAGE_SIZE
        free(p);
#endif
    }
}

int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    if (argc >= 4)
        return overflow_case(argv[1], (size_t)strtoull(argv[2], NULL, 10),
                             (size_t)strtoull(argv[3], NULL, 10),
                             argc > 4 ? (size_t)strtoull(argv[4], NULL, 10) : 1);

#ifndef FAKE_PAGE_SIZE
    check_posix_memalign();
#ifndef NO_ALIGNED_ALLOC
    check_aligned_alloc();
#endif
#ifndef NO_MEMALIGN
    check_memalign();
#endif
#endif
    check_valloc();
    printf(failures ? "FAILED\n" : "OK\n");
    return failures != 0;
}
