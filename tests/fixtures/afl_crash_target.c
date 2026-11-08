/* A persistent-mode target with a crash behind a four-byte guard, for the AFL++ campaign.
 *
 * The guard is a chain of separate branches (build this at -O0 so the compiler keeps
 * them): every correct byte reaches new code, so the fuzzer can find the next one. A
 * single memcmp or a merged 32-bit compare would give it nothing to follow.
 */
#include <unistd.h>

__attribute__((noinline)) int fuzz_one(void)
{
    char buf[16] = {0};
    ssize_t n = read(0, buf, sizeof buf);
    if (n < 4)
        return 0;
    if (buf[0] == 'B') {
        if (buf[1] == 'O') {
            if (buf[2] == 'O') {
                if (buf[3] == 'M')
                    *(volatile int *)0 = 1;
                return 4;
            }
            return 3;
        }
        return 2;
    }
    return 1;
}

int main(void)
{
    return fuzz_one() == 99;
}
