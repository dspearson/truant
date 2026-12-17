/* A function in three parts, each with a start of its own, of which two are reached
 * through its jump table alone.
 *
 * BOLT and a compiler that is given the layout of the basic blocks (`clang
 * -fbasic-block-sections`) split a function into more than two parts. Here the jump of the
 * first part goes through a table that a rewriter does not find (its entries count from
 * the function, not from the table). One entry names the start of the second part, which
 * goes on in the third: at its start, or with INTO_THE_MIDDLE two instructions into it.
 * Another entry names a place in the third part that lies two bytes into a basic block.
 *
 * Nothing but the table leads from the first part to the others. The second and the
 * third are joined with each other, and that says nothing about whose parts they are.
 */
#include <stdio.h>

long pick3(long i);

#ifdef INTO_THE_MIDDLE
#define ON "    jmp  .Lthird_inside\n"
#else
#define ON "    jmp  pick3.cold.1\n"
#endif

/* pick3(i), i < 3: 10; 47 (5 with INTO_THE_MIDDLE), through the second part and the
 * third; 99, in the third. */
__asm__(
    "    .text\n"
    "    .globl pick3\n"
    "    .type pick3, @function\n"
    "pick3:\n"
    "    .cfi_startproc\n"
    "    lea  pick3_table(%rip), %rdx\n"
    "    movslq (%rdx,%rdi,4), %rcx\n"
    "    lea  pick3(%rip), %rax\n"  /* the entries count from the function, not the table */
    "    add  %rax, %rcx\n"
    "    xor  %eax, %eax\n"
    "    jmp  *%rcx\n"
    ".Lpick3_0:\n"
    "    mov  $10, %eax\n"
    "    ret\n"
    "    .cfi_endproc\n"
    "    .size pick3, .-pick3\n"
    "\n"
    "    .type pick3.cold, @function\n"
    "pick3.cold:\n"
    "    .cfi_startproc\n"
    "    mov  $5, %edx\n"
    ON
    "    .cfi_endproc\n"
    "    .size pick3.cold, .-pick3.cold\n"
    "\n"
    "    .type pick3.cold.1, @function\n"
    "pick3.cold.1:\n"
    "    .cfi_startproc\n"
    "    mov  $42, %eax\n"
    ".Lthird_inside:\n"
    "    add  %edx, %eax\n"
    "    ret\n"
    "    xor  %edx, %edx\n"         /* a basic block starts here, two bytes long ... */
    ".Lpick3_2:\n"
    "    add  $99, %eax\n"          /* ... and the table names this */
    "    ret\n"
    "    .cfi_endproc\n"
    "    .size pick3.cold.1, .-pick3.cold.1\n"
    "\n"
    "    .section .rodata\n"
    "    .balign 4\n"
    "pick3_table:\n"
    "    .long .Lpick3_0 - pick3\n"
    "    .long pick3.cold - pick3\n"
    "    .long .Lpick3_2 - pick3\n"
    "    .text\n");

/* Code with unwind information, so that the file names most of its text as functions when
 * it has no symbols either. */
__attribute__((noinline)) static void lines(long n) {
    for (long i = 0; i < n; i++) {
        printf("%ld: %ld %ld %ld\n", i, pick3(0) + i, pick3(2) * i, pick3(0) - i);
        printf("%ld; %ld %ld %ld\n", i, pick3(2) + i, pick3(0) * i, pick3(2) - i);
        printf("%ld, %ld %ld %ld\n", i, pick3(0) ^ i, pick3(2) | i, pick3(0) & i);
        printf("%ld. %ld %ld %ld\n", i, pick3(2) ^ i, pick3(0) | i, pick3(2) & i);
    }
}

int main(void) {
    lines(2);
    printf("%ld %ld %ld\n", pick3(0), pick3(1), pick3(2));
    return 0;
}
