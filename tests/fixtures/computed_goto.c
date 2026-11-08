#include <stdio.h>
#include <stdlib.h>
/* computed-goto interpreter: classic labels-as-values dispatch (CPython/Ruby/Lua style) */
int run(const unsigned char *code, int n) {
    static const void *tbl[] = { &&OP_INC, &&OP_DBL, &&OP_NEG, &&OP_HALT };
    long acc = 1; int pc = 0;
#define NEXT goto *tbl[code[pc++]]
    NEXT;
OP_INC:  asm volatile("add $3, %0" : "+r"(acc)); NEXT;
OP_DBL:  asm volatile("add %0, %0" : "+r"(acc)); 
OP_NEG:  asm volatile("neg %0" : "+r"(acc)); asm volatile("add $1, %0" : "+r"(acc)); NEXT;
OP_HALT: return (int)acc;
}
int main(int argc, char **argv) {
    unsigned char prog[] = { 0, 1, 2, 0, 3 };
    printf("%d\n", run(prog, sizeof prog));
    return 0;
}
