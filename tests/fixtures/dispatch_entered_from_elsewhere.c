/* A jump through a table whose table is not the same on every way to it, where one of the
 * ways comes from another code section.
 *
 * `route(i, j)` takes the address of a table and jumps through it. With a `j` that is not
 * zero it goes by way of a second code section first, which puts the address of another
 * table into the same register and comes back to the instructions that read the entry and
 * jump. Whoever follows the instructions of `.text` back from the jump finds the first
 * table alone: the way in from the other section is no jump of `.text`.
 *
 * The second table names a place two bytes into a basic block, which is a case of the
 * first table.
 */
#include <stdio.h>

long route(long i, long j);

/* route(i, 0), i < 2: 10, 99. route(i, 1), i < 2: 30, 99. */
__asm__(
    "    .text\n"
    "    .globl route\n"
    "    .type route, @function\n"
    "route:\n"
    "    .cfi_startproc\n"
    "    lea  table_a(%rip), %rdx\n"
    "    xor  %eax, %eax\n"
    "    test %rsi, %rsi\n"
    "    jne  .Lother\n"
    ".Ldispatch:\n"                 /* the other section comes back here */
    "    movslq (%rdx,%rdi,4), %rcx\n"
    "    add  %rdx, %rcx\n"
    "    jmp  *%rcx\n"
    ".La0:\n"
    "    mov  $10, %eax\n"
    "    ret\n"
    ".La1:\n"
    "    xor  %edx, %edx\n"         /* a basic block starts here, two bytes long ... */
    ".Lhidden:\n"
    "    add  $99, %eax\n"          /* ... and the second table names this */
    "    ret\n"
    ".Lb0:\n"
    "    mov  $30, %eax\n"
    "    ret\n"
    "    .cfi_endproc\n"
    "    .size route, .-route\n"
    "\n"
    "    .section cold_parts,\"ax\",@progbits\n"
    ".Lother:\n"
    "    lea  table_b(%rip), %rdx\n"
    "    jmp  .Ldispatch\n"
    "    .text\n"
    "\n"
    "    .section .rodata\n"
    "    .balign 4\n"
    "table_a:\n"
    "    .long .La0 - table_a\n"
    "    .long .La1 - table_a\n"
    "    .balign 16\n"
    "table_b:\n"
    "    .long .Lb0 - table_b\n"
    "    .long .Lhidden - table_b\n"
    "    .text\n");

/* Code with unwind information, so that the file names most of its text as functions when
 * it has no symbols either. */
__attribute__((noinline)) static void lines(long n) {
    for (long i = 0; i < n; i++) {
        printf("%ld: %ld %ld %ld\n", i, route(0, 0) + i, route(1, 0) * i, route(0, 1) - i);
        printf("%ld; %ld %ld %ld\n", i, route(1, 0) + i, route(0, 0) * i, route(0, 1) - i);
        printf("%ld, %ld %ld %ld\n", i, route(0, 0) ^ i, route(1, 0) | i, route(0, 1) & i);
        printf("%ld. %ld %ld %ld\n", i, route(1, 0) ^ i, route(0, 0) | i, route(0, 1) & i);
    }
}

int main(void) {
    lines(2);
    printf("%ld %ld %ld %ld\n", route(0, 0), route(1, 0), route(0, 1), route(1, 1));
    return 0;
}
