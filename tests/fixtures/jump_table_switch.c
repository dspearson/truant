#include <stdio.h>
#include <stdlib.h>
/* switch inside a loop: table base lea is hoisted out of the loop; bodies fall through */
__attribute__((noinline)) long run(const unsigned char *code, int n) {
    long acc = 1;
    for (int pc = 0; pc < n; pc++) {
        unsigned long t = (unsigned long)pc;
        t = t * 3 + (t >> 1); asm volatile("" : "+r"(t));
        t = t * 5 + (t >> 2); asm volatile("" : "+r"(t));
        t = t * 7 + (t >> 3); asm volatile("" : "+r"(t));
        t = t * 9 + (t >> 4); asm volatile("" : "+r"(t));
        t = t * 11 + (t >> 5); asm volatile("" : "+r"(t));
        t = t * 13 + (t >> 6); asm volatile("" : "+r"(t));
        t = t * 15 + (t >> 7); asm volatile("" : "+r"(t));
        t = t * 17 + (t >> 1); asm volatile("" : "+r"(t));
        t = t * 19 + (t >> 2); asm volatile("" : "+r"(t));
        t = t * 21 + (t >> 3); asm volatile("" : "+r"(t));
        t = t * 23 + (t >> 4); asm volatile("" : "+r"(t));
        t = t * 25 + (t >> 5); asm volatile("" : "+r"(t));
        acc += (long)(t & 1);
        switch (code[pc]) {
        case 0: asm volatile("add $3, %0" : "+r"(acc));  /* fallthrough */
        case 1: asm volatile("add %0, %0" : "+r"(acc));  /* fallthrough */
        case 2: asm volatile("neg %0" : "+r"(acc));      /* fallthrough */
        case 3: asm volatile("add $1, %0" : "+r"(acc)); break;
        case 4: asm volatile("xor $5, %0" : "+r"(acc));  /* fallthrough */
        case 5: asm volatile("not %0" : "+r"(acc));      /* fallthrough */
        case 6: asm volatile("inc %0" : "+r"(acc)); break;
        case 7: asm volatile("sub $9, %0" : "+r"(acc));  /* fallthrough */
        case 8: asm volatile("shl $1, %0" : "+r"(acc));  /* fallthrough */
        case 9: asm volatile("dec %0" : "+r"(acc)); break;
        default: break;
        }
    }
    return acc;
}
int main(int argc, char **argv) {
    unsigned char prog[200]; for (int i = 0; i < 200; i++) prog[i] = (unsigned char)((i * 7 + argc) % 11);
    printf("%ld\n", run(prog, 200));
    return 0;
}
