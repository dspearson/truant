#include <stdio.h>
#include <string.h>
/* ~3 GiB of zero-initialised data: lands in .lbss with -mcmodel=medium.
 * -DHUGE_BYTES=n gives another size. */
#ifndef HUGE_BYTES
#define HUGE_BYTES (3ULL << 30)
#endif
static char huge[HUGE_BYTES];
static int classify(int x) { if (x < 0) return -1; if (x == 0) return 0; if (x < 10) return 1; return 2; }
int main(int argc, char **argv) {
    huge[argc] = (char)argc;
    huge[HUGE_BYTES - 1] = 7;
    int s = 0;
    for (int i = -3; i < 20; i++) s += classify(i);
    printf("sum=%d first=%d last=%d\n", s, huge[argc], huge[HUGE_BYTES - 1]);
    return s == 26 ? 0 : 3;
}
