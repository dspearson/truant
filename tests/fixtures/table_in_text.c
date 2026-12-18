/* A jump table in the text, inside the function that jumps through it: hand-written code
 * keeps its tables beside the routine that uses them.
 *
 * The address of such a table is not taken for that of a table (an address of the text
 * that code takes is a function as a rule), so the jump has no known targets. The table is
 * data all the same. It lies where its first entry is -0x48: it begins with `B8 FF FF FF`
 * and a fifth byte, which decode as one instruction of five bytes.
 */
#include <stdio.h>

long route(long i);

/* route(i), i < 2: 10, 20. */
__asm__(
    "    .text\n"
    "    .p2align 4\n"
    "    .globl route\n"
    "    .type route, @function\n"
    "route:\n"
    "    lea  .Ltable(%rip), %rdx\n"
    "    movslq (%rdx,%rdi,4), %rax\n"
    "    add  %rdx, %rax\n"
    "    jmp  *%rax\n"
    ".La0:\n"
    "    mov  $10, %eax\n"
    "    ret\n"
    ".La1:\n"
    "    mov  $20, %eax\n"
    "    ret\n"
    "    .org .La0 + 0x48, 0x90\n"
    ".Ltable:\n"
    "    .long .La0 - .Ltable\n"
    "    .long .La1 - .Ltable\n"
    "    .size route, .-route\n");

int main(void) {
    printf("%ld %ld\n", route(0), route(1));
    return 0;
}
