/* A dense switch inside a loop, built with -O2 so the compiler turns it into a jump table.
 *
 * Many cases fall through into the next label, so a case label sits in the middle of
 * straight-line code, not after a jump or a return. A coverage patch that overwrote the
 * five bytes at the start of one case would then cut through the label of the next case.
 * The program prints a checksum that depends on every case having run correctly.
 *
 * `step` is exported so that a test can find it in a stripped image.
 */
#include <stdio.h>

static volatile int sink;

__attribute__((noinline)) __declspec(dllexport) int step(int state, int x) {
    switch (x & 15) {
    case 0:
        state += 1;
        /* fall through */
    case 1:
        state *= 3;
        /* fall through */
    case 2:
        state ^= 0x55;
        break;
    case 3:
        state -= 7;
        /* fall through */
    case 4:
        state <<= 1;
        /* fall through */
    case 5:
        state += x;
        break;
    case 6:
        state ^= (x << 4);
        /* fall through */
    case 7:
        state = state * 5 + 1;
        break;
    case 8:
        state = (state >> 1) + 9;
        /* fall through */
    case 9:
        state -= x;
        /* fall through */
    case 10:
        state |= 0x100;
        break;
    case 11:
        state &= 0xFFFF7;
        /* fall through */
    case 12:
        state += 12;
        /* fall through */
    case 13:
        state *= 7;
        break;
    case 14:
        state = ~state;
        /* fall through */
    case 15:
        state += 15;
        break;
    }
    return state;
}

int main(int argc, char **argv) {
    (void)argv;
    int state = argc;
    for (int i = 0; i < 4000; i++) {
        state = step(state, i * 7 + (i >> 3));
        sink = state;
    }
    printf("checksum=%d\n", state);
    return state & 0x7f;
}
