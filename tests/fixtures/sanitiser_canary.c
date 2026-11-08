/* An overflow of the last bytes of a block must be reported at every size.
 *
 * The guard-page allocator rounds the user region up to the 16-byte malloc alignment and
 * puts the guard page after the rounded region, so an overflow of 1 to 15 bytes lands in
 * the padding, not on the guard page, unless the size is a multiple of 16. The allocator
 * fills the padding with a canary and checks it when the block is freed or reallocated.
 *
 * usage: sanitiser_canary <size> <mode> [extra]
 *   <size>   bytes to allocate
 *   <mode>   free           write <extra> bytes past the end, then free the block
 *            realloc        write <extra> bytes past the end, then grow the block
 *            clean-free     write exactly <size> bytes, then free the block
 *            clean-realloc  write exactly <size> bytes, then grow the block
 *   [extra]  how many bytes to write past the end (default 1)
 * Prints SURVIVED when it gets to the end. A sanitiser that notices the overflow faults
 * before that. A fault is caught here and turned into exit code 139, so that the many runs
 * of a test do not each take a kernel crash dump; with CANARY_NO_HANDLER set in the
 * environment the signal is left alone and kills the process. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifndef _WIN32
#include <signal.h>
#include <unistd.h>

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
    if (getenv("CANARY_NO_HANDLER") != NULL)
        return;
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = on_segv;
    sigaction(SIGSEGV, &sa, NULL);
}
#else
/* On Windows the harness prelude installs an unhandled-exception filter. */
static void catch_segv(void) {}
#endif

int main(int argc, char **argv)
{
    if (argc < 3) {
        fprintf(stderr, "usage: %s <size> <mode> [extra]\n", argv[0]);
        return 2;
    }
    size_t size = (size_t)strtoul(argv[1], NULL, 10);
    const char *mode = argv[2];
    size_t extra = argc > 3 ? (size_t)strtoul(argv[3], NULL, 10) : 1;
    catch_segv();

    unsigned char *p = malloc(size);
    if (p == NULL) {
        printf("malloc failed\n");
        return 3;
    }
    memset(p, 'A', size);

    if (strncmp(mode, "clean", 5) != 0) {
        /* Volatile, so that the stores really happen at the end of the block. */
        volatile unsigned char *end = p + size;
        for (size_t i = 0; i < extra; i++)
            end[i] = 'X';
    }

    if (strcmp(mode, "free") == 0 || strcmp(mode, "clean-free") == 0) {
        free(p);
    } else if (strcmp(mode, "realloc") == 0 || strcmp(mode, "clean-realloc") == 0) {
        unsigned char *q = realloc(p, size * 2 + 16);
        if (q == NULL) {
            printf("realloc failed\n");
            return 4;
        }
        for (size_t i = 0; i < size; i++) {
            if (q[i] != 'A') {
                printf("data lost at %u\n", (unsigned)i);
                return 5;
            }
        }
        free(q);
    } else {
        fprintf(stderr, "unknown mode %s\n", mode);
        return 2;
    }
    printf("SURVIVED\n");
    return 0;
}
