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
/* computed-goto interpreter: classic labels-as-values dispatch (CPython/Ruby/Lua style) */
int run(const unsigned char *code, int n) {
    static const void *tbl[] = { &&L_INC, &&L_DBL, &&L_NEG, &&L_HALT };
    long acc = 1; int pc = 0;
#define NEXT goto *tbl[code[pc++]]
    NEXT;
L_INC:  OP_ADD3(acc); NEXT;
L_DBL:  OP_DBL(acc); 
L_NEG:  OP_NEG(acc); OP_ADD1(acc); NEXT;
L_HALT: return (int)acc;
}
int main(int argc, char **argv) {
    unsigned char prog[] = { 0, 1, 2, 0, 3 };
    printf("%d\n", run(prog, sizeof prog));
    return 0;
}
