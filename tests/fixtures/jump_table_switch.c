#include <stdio.h>
#include <stdlib.h>
/* One tiny instruction per case, so that the labels sit as close together as the machine
 * allows (a single instruction apart on AArch64, two or three bytes on x86-64). */
#if defined(__aarch64__)
#define OP_ADD3(x) asm volatile("add %0, %0, #3" : "+r"(x))
#define OP_DBL(x)  asm volatile("add %0, %0, %0" : "+r"(x))
#define OP_NEG(x)  asm volatile("neg %0, %0" : "+r"(x))
#define OP_ADD1(x) asm volatile("add %0, %0, #1" : "+r"(x))
#define OP_XOR5(x) asm volatile("eor %0, %0, #6" : "+r"(x)) /* 5 is no bitmask immediate */
#define OP_NOT(x)  asm volatile("mvn %0, %0" : "+r"(x))
#define OP_INC(x)  asm volatile("add %0, %0, #1" : "+r"(x))
#define OP_SUB9(x) asm volatile("sub %0, %0, #9" : "+r"(x))
#define OP_SHL1(x) asm volatile("lsl %0, %0, #1" : "+r"(x))
#define OP_DEC(x)  asm volatile("sub %0, %0, #1" : "+r"(x))
#else
#define OP_ADD3(x) asm volatile("add $3, %0" : "+r"(x))
#define OP_DBL(x)  asm volatile("add %0, %0" : "+r"(x))
#define OP_NEG(x)  asm volatile("neg %0" : "+r"(x))
#define OP_ADD1(x) asm volatile("add $1, %0" : "+r"(x))
#define OP_XOR5(x) asm volatile("xor $5, %0" : "+r"(x))
#define OP_NOT(x)  asm volatile("not %0" : "+r"(x))
#define OP_INC(x)  asm volatile("inc %0" : "+r"(x))
#define OP_SUB9(x) asm volatile("sub $9, %0" : "+r"(x))
#define OP_SHL1(x) asm volatile("shl $1, %0" : "+r"(x))
#define OP_DEC(x)  asm volatile("dec %0" : "+r"(x))
#endif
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
        case 0: OP_ADD3(acc);  /* fallthrough */
        case 1: OP_DBL(acc);  /* fallthrough */
        case 2: OP_NEG(acc);      /* fallthrough */
        case 3: OP_ADD1(acc); break;
        case 4: OP_XOR5(acc);  /* fallthrough */
        case 5: OP_NOT(acc);      /* fallthrough */
        case 6: OP_INC(acc); break;
        case 7: OP_SUB9(acc);  /* fallthrough */
        case 8: OP_SHL1(acc);  /* fallthrough */
        case 9: OP_DEC(acc); break;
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
