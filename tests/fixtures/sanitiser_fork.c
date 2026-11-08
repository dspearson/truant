/* A forked child shares the ring buffer with its parent.
 *
 * The shared-memory mapping is inherited across fork, but the child has an address space of
 * its own: what it allocates and copies is logged next to the parent's records, with addresses
 * that mean something else, and the validator takes them for the parent's (it sees blocks the
 * parent never made, and the same address allocated twice). The child must stop logging.
 *
 * The parent copies one byte 50 times inside its own buffer before the fork and 50 times after
 * it; the child does the same inside a buffer of its own and allocates and frees as well. The
 * sidecar library logs each copy as (memcpy, destination, source, 1). The test reads the
 * ring: it wants the parent's 100 copies, in order, and none of the child's.
 *
 * usage: sanitiser_fork
 * Prints "PARENT <address>" and "CHILD <address>" for the two buffers, then "DONE". */
#define _GNU_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

#define COPIES 50

static unsigned char parent_buf[COPIES + 2];
static unsigned char child_buf[COPIES + 2];

/* Called through a volatile pointer so that the compiler cannot expand the one-byte copy
 * inline; the call has to reach the library's memcpy. */
static void *(*volatile copy)(void *, const void *, size_t) = memcpy;

static void copies(unsigned char *buf)
{
    for (int i = 0; i < COPIES; i++)
        copy(buf + i, buf + i + 1, 1);
}

int main(void)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    printf("PARENT %lu\n", (unsigned long)(uintptr_t)parent_buf);
    printf("CHILD %lu\n", (unsigned long)(uintptr_t)child_buf);

    copies(parent_buf);
    pid_t pid = fork();
    if (pid < 0)
        return 2;
    if (pid == 0) {
        copies(child_buf);
        for (int i = 0; i < 20; i++)
            free(malloc(100 + (size_t)i));
        copies(child_buf);
        _exit(0);
    }
    int status = 0;
    if (waitpid(pid, &status, 0) != pid || !WIFEXITED(status) || WEXITSTATUS(status) != 0)
        return 3;
    copies(parent_buf);

    printf("DONE\n");
    return 0;
}
