#include <stdio.h>
#include <string.h>
/* ~3 GiB of zero-initialised data: lands in .lbss with -mcmodel=medium */
static char huge[3ULL << 30];
static int classify(int x) { if (x < 0) return -1; if (x == 0) return 0; if (x < 10) return 1; return 2; }
int main(int argc, char **argv) {
    huge[argc] = (char)argc;
    huge[(3ULL << 30) - 1] = 7;
    int s = 0;
    for (int i = -3; i < 20; i++) s += classify(i);
    printf("sum=%d first=%d last=%d\n", s, huge[argc], huge[(3ULL << 30) - 1]);
    return s == 36 ? 0 : 3;
}
