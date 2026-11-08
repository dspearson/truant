/* Target for the persistent-mode tests. fuzz_one() is the persistent function.
 *
 * - It takes a double, so xmm0 carries state that has to be put back for every iteration.
 * - It reads the input from stdin with read(2), so each iteration sees the input the
 *   fuzzer rewound to.
 * - Its coverage depends on the input.
 * - It writes with dprintf(1, ...), not stdio, so nothing is buffered across iterations.
 * - "BOOM" crashes it.
 */
#include <stdio.h>
#include <string.h>
#include <unistd.h>

__attribute__((noinline)) double fuzz_one(double scale)
{
    char buf[64];
    ssize_t n = read(0, buf, sizeof buf - 1);
    if (n < 0)
        n = 0;
    buf[n] = 0;

    int paths = 0;
    if (n > 0 && buf[0] == 'a')
        paths += 1;
    else if (n > 0 && buf[0] == 'b')
        paths += 2;
    else
        paths += 3;
    if (n > 1 && buf[1] == 'x')
        paths += 10;
    if (n >= 4 && memcmp(buf, "BOOM", 4) == 0)
        *(volatile int *)0 = 0;

    dprintf(1, "scale=%.2f paths=%d\n", scale, paths);
    return scale * 2 + paths;
}

int main(int argc, char **argv)
{
    (void)argv;
    double r = fuzz_one(2.5);
    printf("done %.2f %d\n", r, argc);
    return 0;
}
