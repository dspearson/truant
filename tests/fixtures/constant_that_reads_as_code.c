/* A constant in a code section that reads as an instruction.
 *
 * A code section is decoded from end to end, and what lies between its functions decodes
 * as instructions like everything does. Here five bytes that never run read as a call of
 * the second part of a function (LOOKS_LIKE_A_CALL), as a jump into its middle
 * (LOOKS_LIKE_A_JUMP) or as a jump to its start (LOOKS_LIKE_A_JUMP_TO_THE_START). They
 * lie behind the function `quiet`: in `.text`, or with ELSEWHERE in a second code section
 * that holds the two.
 *
 * The function is `pick`, in two parts. Its jump goes through a table that a rewriter
 * does not find (the entries count from the function, not from the table), and nothing
 * but the table leads to the second part, which begins with a basic block of two
 * instructions: the table names the second of them. A call would make a function of that
 * part, and a jump from `quiet` a part of `quiet`. A constant says neither.
 */
#include <stdio.h>

long pick(long i);
long quiet(void);

#if defined(LOOKS_LIKE_A_CALL)
#define BYTES "    .byte 0xe8\n    .long pick.cold - . - 4\n"
#elif defined(LOOKS_LIKE_A_JUMP)
#define BYTES "    .byte 0xe9\n    .long pick.cold + 5 - . - 4\n"
#elif defined(LOOKS_LIKE_A_JUMP_TO_THE_START)
#define BYTES "    .byte 0xe9\n    .long pick.cold - . - 4\n"
#else
#define BYTES ""
#endif
#ifdef ELSEWHERE
#define SECTION "    .section cold_parts,\"ax\",@progbits\n"
#else
#define SECTION ""
#endif

/* pick(i), i < 3: 10, 99 (in the second part), 7. quiet(): 7. */
__asm__(
    "    .text\n"
    "    .globl pick\n"
    "    .type pick, @function\n"
    "pick:\n"
    "    .cfi_startproc\n"
    "    lea  pick_table(%rip), %rdx\n"
    "    movslq (%rdx,%rdi,4), %rcx\n"
    "    lea  pick(%rip), %rax\n"   /* the entries count from the function, not the table */
    "    add  %rax, %rcx\n"
    "    xor  %eax, %eax\n"
    "    jmp  *%rcx\n"
    ".Lpick_0:\n"
    "    mov  $10, %eax\n"
    "    ret\n"
    ".Lpick_2:\n"
    "    mov  $7, %eax\n"
    "    ret\n"
    "    .cfi_endproc\n"
    "    .size pick, .-pick\n"
    "\n"
    "    .type pick.cold, @function\n"
    "pick.cold:\n"
    "    .cfi_startproc\n"
    "    xor  %edx, %edx\n"         /* a basic block starts here, two bytes long ... */
    ".Lpick_1:\n"
    "    add  $99, %eax\n"          /* ... and the table names this */
    "    ret\n"
    "    .cfi_endproc\n"
    "    .size pick.cold, .-pick.cold\n"
    "\n"
    SECTION
    "    .globl quiet\n"
    "    .type quiet, @function\n"
    "quiet:\n"
    "    .cfi_startproc\n"
    "    xor  %eax, %eax\n"
    "    add  $7, %eax\n"
    "    ret\n"
    "    .cfi_endproc\n"
    "    .size quiet, .-quiet\n"
    BYTES
    "    .text\n"
    "\n"
    "    .section .rodata\n"
    "    .balign 4\n"
    "pick_table:\n"
    "    .long .Lpick_0 - pick\n"
    "    .long .Lpick_1 - pick\n"
    "    .long .Lpick_2 - pick\n"
    "    .text\n");

/* Code for the file to consist of: with unwind information it is most of what the file
 * names as functions, and without (`-fno-asynchronous-unwind-tables`) it is why the file
 * names too little of its text for that to say where its code is. */
__attribute__((noinline)) static void lines(long n) {
    for (long i = 0; i < n; i++) {
        printf("%ld: %ld %ld %ld\n", i, pick(0) + i, pick(2) * i, pick(0) - i);
        printf("%ld; %ld %ld %ld\n", i, pick(2) + i, pick(0) * i, pick(2) - i);
        printf("%ld, %ld %ld %ld\n", i, pick(0) ^ i, pick(2) | i, pick(0) & i);
        printf("%ld. %ld %ld %ld\n", i, pick(2) ^ i, pick(0) | i, pick(2) & i);
    }
}

int main(void) {
    lines(2);
    printf("%ld %ld %ld %ld\n", pick(0), pick(1), pick(2), quiet());
    return 0;
}
