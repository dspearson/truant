/* What the sanitiser does when the guard page of a new block cannot be protected.
 *
 * mprotect fails when the process has run out of memory mappings (every block is two of them,
 * and splitting the new mapping needs one more). The library used to ignore the result and
 * go on: that block, and every later one, had no guard page, so overflows went unnoticed with
 * no sign that anything was wrong. It has to say so and abort.
 *
 * The program allocates one block while everything works, then installs a seccomp filter
 * that makes mprotect fail with ENOMEM (a system call filter cannot be bypassed by the way
 * the library makes its calls, raw syscall or libc) and allocates again.
 *
 * Exit status 77 means this system does not let the program install the filter. */
#include <errno.h>
#include <linux/filter.h>
#include <linux/seccomp.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <unistd.h>

static void make_mprotect_fail(void)
{
    struct sock_filter filter[] = {
        BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, nr)),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_mprotect, 0, 1),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | ENOMEM),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW),
    };
    struct sock_fprog prog = {
        .len = (unsigned short)(sizeof filter / sizeof filter[0]),
        .filter = filter,
    };
    if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0 ||
        prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &prog) != 0) {
        perror("cannot install the seccomp filter");
        exit(77);
    }
}

int main(void)
{
    setvbuf(stdout, NULL, _IONBF, 0);

    /* While mprotect works, blocks are guarded and everything is fine. */
    char *ok = malloc(100);
    if (!ok)
        return 2;
    memset(ok, 1, 100);
    free(ok);
    printf("before\n");

    make_mprotect_fail();

    char *p = malloc(100);
    /* Not reached with the library fixed: it aborts in malloc. */
    printf("SURVIVED %p\n", (void *)p);
    return 0;
}
