/* A table of constants in the text, inside the function that reads it through its address:
 * hand-written code keeps its tables beside the routine that uses them.
 *
 * The function has no indirect jump, so a patch may take in several instructions. The
 * first constant is 0x0000000a000000b8: its bytes decode as `mov $0xa000000, %eax` and
 * more, and what a patch is written over there is read as a number afterwards.
 */
#include <stdio.h>

unsigned long constant(long i);

__asm__(
    "    .text\n"
    "    .p2align 4\n"
    "    .globl constant\n"
    "    .type constant, @function\n"
    "constant:\n"
    "    lea  .Lvalues(%rip), %rdx\n"
    "    mov  (%rdx,%rdi,8), %rax\n"
    "    ret\n"
    ".Lvalues:\n"
    "    .quad 0x0000000a000000b8\n"
    "    .quad 0x1122334455667788\n"
    "    .size constant, .-constant\n");

int main(void) {
    printf("%lx %lx\n", constant(0), constant(1));
    return 0;
}
