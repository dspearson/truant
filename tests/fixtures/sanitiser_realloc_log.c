/* What the sidecar library logs for realloc.
 *
 * A record (FUNC_REALLOC, old, new size, new) says: the block at `old` is gone and the block
 * at `new` has taken its place. That is only true when realloc succeeded. When it fails
 * (returns NULL for a non-zero size) the old block is still there, untouched, and logging the
 * call as a move to NULL made the validator believe the block was freed: every later use of
 * the block was then reported as a use after free.
 *
 * The program makes these calls and prints the pointers it got, for the test to compare with
 * what it finds in the ring:
 *   P  = malloc(64)
 *   Q  = realloc(P, 4096)         succeeds: record (P, 4096, Q)
 *      = realloc(Q, HUGE)         fails, Q stays valid: no record
 *      = realloc(Q, 0)            frees Q and returns NULL: record (Q, 0, 0)
 *   S  = realloc(NULL, 32)        a malloc: record (0, 32, S)
 * and free(S).
 *
 * usage: sanitiser_realloc_log
 * Prints "P <p>", "Q <q>", "S <s>", "HUGE <size>" and then "DONE". */
#define _GNU_SOURCE
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(void)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    volatile size_t huge = SIZE_MAX / 2;

    void *p = malloc(64);
    if (!p)
        return 2;
    memset(p, 'a', 64);
    printf("P %lu\n", (unsigned long)(uintptr_t)p);

    void *q = realloc(p, 4096);
    if (!q)
        return 3;
    printf("Q %lu\n", (unsigned long)(uintptr_t)q);

    errno = 0;
    void *failed = realloc(q, huge);
    if (failed != NULL || errno != ENOMEM)
        return 4;
    /* The block is still ours and still holds what it held. */
    for (int i = 0; i < 64; i++)
        if (((unsigned char *)q)[i] != 'a')
            return 5;
    printf("HUGE %lu\n", (unsigned long)huge);

    if (realloc(q, 0) != NULL)
        return 6;

    /* Through a volatile pointer: the compiler turns realloc(NULL, n) into malloc(n). */
    void *volatile none = NULL;
    void *s = realloc(none, 32);
    if (!s)
        return 7;
    printf("S %lu\n", (unsigned long)(uintptr_t)s);
    free(s);

    printf("DONE\n");
    return 0;
}
