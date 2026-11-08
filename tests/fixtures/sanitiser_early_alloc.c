/* Allocations made before the sanitiser has looked up the real allocator.
 *
 * The dynamic loader (and dlsym itself) call calloc before the sidecar sanitiser's
 * constructor has run, when the real calloc is not known yet. The sanitiser serves those
 * requests from a static pool, and the blocks have to keep working: they can be zero-filled,
 * aligned, freed, and grown with realloc (grep does exactly that). The pool used to be
 * handed to glibc's realloc, which aborted with "realloc(): invalid pointer".
 *
 * The constructor below has priority 101, so it runs before any unprioritised constructor in
 * the same object. As a shared library preloaded AFTER the sanitiser it also runs before the
 * sanitiser's constructor (the loader initialises LD_PRELOAD=a:b as b, then a). It prints
 * "early alloc ok" when everything worked and exits with 1 when something did not. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void say(const char *s)
{
    ssize_t n = write(1, s, strlen(s));
    (void)n;
}

static int failures;

static void check(int ok, const char *what)
{
    if (!ok) {
        say("early alloc FAIL: ");
        say(what);
        say("\n");
        failures++;
    }
}

static int disjoint(const unsigned char *x, size_t xn, const unsigned char *y, size_t yn)
{
    return x + xn <= y || y + yn <= x;
}

__attribute__((constructor(101))) static void early_alloc_probe(void)
{
    volatile size_t huge = SIZE_MAX;

    /* Zeroed, 16-byte aligned, one after the other. */
    unsigned char *a = calloc(1, 5);
    unsigned char *b = calloc(1, 8);
    unsigned char *c = calloc(3, 24);
    check(a && b && c, "calloc returned NULL");
    if (a && b && c) {
        check(((uintptr_t)a & 15) == 0 && ((uintptr_t)b & 15) == 0 && ((uintptr_t)c & 15) == 0,
              "a block is not 16-byte aligned");
        int zero = 1;
        for (int i = 0; i < 5; i++)
            zero &= a[i] == 0;
        for (int i = 0; i < 8; i++)
            zero &= b[i] == 0;
        for (int i = 0; i < 72; i++)
            zero &= c[i] == 0;
        check(zero, "calloc memory is not zeroed");
        check(disjoint(a, 5, b, 8) && disjoint(b, 8, c, 72) && disjoint(a, 5, c, 72),
              "blocks overlap");
    }

    /* A block that is grown keeps its data. */
    unsigned char *p = calloc(1, 100);
    check(p != NULL, "calloc(1, 100) returned NULL");
    if (p) {
        memset(p, 'A', 100);
        unsigned char *q = realloc(p, 5000);
        check(q != NULL, "realloc(pool block, 5000) returned NULL");
        if (q) {
            int same = 1;
            for (int i = 0; i < 100; i++)
                same &= q[i] == 'A';
            check(same, "realloc lost the data of a pool block");
            memset(q, 'B', 5000);
            free(q);
        }
    }

    /* A block that is shrunk keeps the part that still fits. */
    unsigned char *s = calloc(1, 64);
    if (s) {
        memset(s, 'C', 64);
        unsigned char *t = realloc(s, 10);
        check(t != NULL, "realloc(pool block, 10) returned NULL");
        if (t) {
            int same = 1;
            for (int i = 0; i < 10; i++)
                same &= t[i] == 'C';
            check(same, "shrinking realloc lost the data of a pool block");
            free(t);
        }
    }

    /* Freeing a pool block is harmless. */
    free(calloc(1, 10));
    free(calloc(2, 2));

    /* An impossible request fails; it must not hand out memory past the pool. */
    check(calloc(huge, 2) == NULL, "calloc(SIZE_MAX, 2) did not fail");
    check(calloc(huge / 2 + 1, 2) == NULL, "calloc(2^63 + 1, 2) did not fail");

    if (failures)
        _exit(1);
    say("early alloc ok\n");
}
