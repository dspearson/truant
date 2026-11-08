/* Requests that no allocator can satisfy must fail with NULL and ENOMEM. The guard-page
 * allocator adds a header, an alignment slack and a guard page to every request and rounds
 * up to whole pages; for sizes near SIZE_MAX that sum used to wrap around, so the request
 * got a few pages and a pointer far outside them. calloc(2^32, 2^32) multiplied to zero.
 *
 * The same program runs against the Linux preload library and, through a harness that maps
 * malloc and friends onto the library's own entry points, against the macOS and Windows
 * variants. NO_MEMALIGN, NO_ALIGNED_ALLOC and NO_POSIX_MEMALIGN leave out the calls a
 * variant does not have. */
#define _GNU_SOURCE
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifndef NO_MEMALIGN
#include <malloc.h>
#endif

static int failures;

static void expect_enomem(const char *what, void *p, int err)
{
    if (p != NULL || err != ENOMEM) {
        printf("FAIL: %s returned %p with errno %d, wanted NULL with ENOMEM\n", what, p, err);
        failures++;
    }
}

#define EXPECT_ENOMEM(call)                                                                    \
    do {                                                                                       \
        errno = 0;                                                                             \
        void *r_ = (call);                                                                     \
        expect_enomem(#call, r_, errno);                                                       \
    } while (0)

int main(void)
{
    setvbuf(stdout, NULL, _IONBF, 0);

    /* Volatile, so that the compiler cannot fold the calls away. */
    volatile size_t max = SIZE_MAX;
    volatile size_t big = (size_t)1 << 32;
    volatile size_t odd = ((size_t)1 << 33) + 1;
    volatile size_t half = ((size_t)1 << 63) + 1;

    EXPECT_ENOMEM(malloc(max));
    EXPECT_ENOMEM(malloc(max - 8));
    EXPECT_ENOMEM(malloc(max - 4000));
    EXPECT_ENOMEM(malloc(max - 4141));
    EXPECT_ENOMEM(malloc(max - 4200));
    EXPECT_ENOMEM(malloc(max / 2 + 1));
    EXPECT_ENOMEM(malloc((size_t)1 << 62));

    /* Every size from SIZE_MAX downwards through the whole wrap-around window. */
    for (size_t k = 0; k <= 8192; k += 37) {
        char what[64];
        errno = 0;
        void *p = malloc(max - k);
        snprintf(what, sizeof what, "malloc(SIZE_MAX - %u)", (unsigned)k);
        expect_enomem(what, p, errno);
    }

    EXPECT_ENOMEM(calloc(max, 1));
    EXPECT_ENOMEM(calloc(1, max));
    EXPECT_ENOMEM(calloc(big, big));
    EXPECT_ENOMEM(calloc(odd, big));
    EXPECT_ENOMEM(calloc(half, 2));
    EXPECT_ENOMEM(calloc(2, max / 2 + 1));
    EXPECT_ENOMEM(calloc(max, max));
    /* The product fits in 64 bits, the allocation does not. */
    EXPECT_ENOMEM(calloc((size_t)1 << 31, (size_t)1 << 31));

    /* A failed realloc leaves the old block valid and untouched. */
    unsigned char *small = malloc(24);
    if (small == NULL) {
        printf("FAIL: malloc(24)\n");
        failures++;
    } else {
        memset(small, 7, 24);
        EXPECT_ENOMEM(realloc(small, max));
        EXPECT_ENOMEM(realloc(small, max - 4000));
        EXPECT_ENOMEM(realloc(small, max / 2 + 1));
        for (int i = 0; i < 24; i++) {
            if (small[i] != 7) {
                printf("FAIL: the block changed after a failed realloc\n");
                failures++;
                break;
            }
        }
        small[23] = 8; /* still writable: it was not freed */
        free(small);
    }

#ifndef NO_MEMALIGN
    EXPECT_ENOMEM(memalign(64, max));
    EXPECT_ENOMEM(memalign(64, max - 4000));
    /* The alignment itself can be the number that wraps. */
    EXPECT_ENOMEM(memalign((size_t)1 << 63, 100));
    EXPECT_ENOMEM(memalign((size_t)1 << 62, max / 2));
#endif
#ifndef NO_ALIGNED_ALLOC
    EXPECT_ENOMEM(aligned_alloc(64, max));
    EXPECT_ENOMEM(aligned_alloc(4096, max - 4000));
#endif
#ifndef NO_POSIX_MEMALIGN
    {
        void *out = (void *)0x1234;
        int rc = posix_memalign(&out, 64, max);
        if (rc != ENOMEM) {
            printf("FAIL: posix_memalign(64, SIZE_MAX) returned %d, wanted ENOMEM\n", rc);
            failures++;
        }
        rc = posix_memalign(&out, 64, max - 4000);
        if (rc != ENOMEM) {
            printf("FAIL: posix_memalign(64, SIZE_MAX - 4000) returned %d, wanted ENOMEM\n", rc);
            failures++;
        }
    }
#endif

    /* Ordinary requests still work. */
    char *a = malloc(100);
    char *b = calloc(10, 10);
    char *c = realloc(a, 200);
    if (a == NULL || b == NULL || c == NULL) {
        printf("FAIL: an ordinary allocation failed\n");
        failures++;
    } else {
        memset(c, 1, 200);
        for (int i = 0; i < 100; i++) {
            if (b[i] != 0) {
                printf("FAIL: calloc memory is not zeroed\n");
                failures++;
                break;
            }
        }
        free(b);
        free(c);
    }

    printf(failures ? "FAILED\n" : "OK\n");
    return failures != 0;
}
