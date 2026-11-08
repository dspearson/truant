/* Many threads logging to the sidecar ring at once.
 *
 * Every thread calls memcpy(&buf[i], &buf[i + 1], 1) for i = 0, 1, 2, ... on a buffer of its
 * own. The sidecar library logs each call as a record (FUNC_MEMCPY, destination, source, 1), so
 * a record tells which thread made it (the buffer its addresses are in) and which call it was
 * (the offset into the buffer). The test, reading the ring from the other side, checks that
 * every record arrives, complete, and in the order its thread made it.
 *
 * usage: sanitiser_ring_producer <threads> <calls per thread>
 * Prints "BUF <thread> <address>" for every thread before any of them starts, then "DONE". */
#define _GNU_SOURCE
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_THREADS 32

static unsigned char *bufs[MAX_THREADS];
static long calls;
static volatile int go;

/* Called through a volatile pointer so that the compiler cannot expand the one-byte copy
 * inline; the call has to reach the library's memcpy. */
static void *(*volatile copy)(void *, const void *, size_t) = memcpy;

static void *worker(void *arg)
{
    unsigned char *b = bufs[(intptr_t)arg];
    while (!go) {
    }
    for (long i = 0; i < calls; i++)
        copy(b + i, b + i + 1, 1);
    return NULL;
}

int main(int argc, char **argv)
{
    int threads = argc > 1 ? atoi(argv[1]) : 8;
    calls = argc > 2 ? atol(argv[2]) : 100000;
    if (threads < 1 || threads > MAX_THREADS || calls < 1)
        return 2;

    pthread_t tids[MAX_THREADS];
    for (int t = 0; t < threads; t++) {
        bufs[t] = calloc((size_t)calls + 2, 1);
        if (!bufs[t])
            return 3;
        printf("BUF %d %lu\n", t, (unsigned long)(uintptr_t)bufs[t]);
    }
    fflush(stdout);

    for (int t = 0; t < threads; t++)
        if (pthread_create(&tids[t], NULL, worker, (void *)(intptr_t)t) != 0)
            return 4;
    go = 1;
    for (int t = 0; t < threads; t++)
        pthread_join(tids[t], NULL);

    printf("DONE\n");
    return 0;
}
