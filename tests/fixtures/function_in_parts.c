/* A function in two parts, each with a start of its own.
 *
 * GCC and LLVM split a function into the part that runs and the part that seldom does
 * (`f` and `f.cold`), and each part has its own symbol and its own entry in the unwind
 * tables: to whoever reads those, they are two functions. A jump table of the function
 * names places in both.
 *
 * Here the jump of the first part goes through a table that a rewriter does not find
 * (its entries count from the function, not from the table), and the table names a place
 * in the second part that lies two bytes into a basic block. The rule for a function
 * with such a jump has to hold for both parts.
 */
#include <stdio.h>

long pick(long i);

/* How the first part gets to the second besides through the table, and how the second
 * ends: with a return, or with a jump back into the first. */
#ifdef JUMPS_TO_THE_START
#define ENTER "    test %rdi, %rdi\n    js   pick.cold\n"
#else
#define ENTER ""
#endif
#ifdef JUMPS_BACK
#define LEAVE "    jmp  .Lpick_out\n"
#else
#define LEAVE "    ret\n"
#endif
/* With ADDRESS_TAKEN something takes the address of the second part, as of a function:
 * then nothing but its name says that it is a part. */
#ifdef ADDRESS_TAKEN
#define TAKE "    lea  pick.cold(%rip), %rax\n"
#else
#define TAKE "    xor  %eax, %eax\n"
#endif
void *where(void);

/* pick(i), i < 3: 10, 99 (in the second part), 7; with JUMPS_TO_THE_START a negative i: 42. */
__asm__(
    "    .text\n"
    "    .globl pick\n"
    "    .type pick, @function\n"
    "pick:\n"
    "    .cfi_startproc\n"
    ENTER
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
    ".Lpick_out:\n"
    "    ret\n"
    "    .cfi_endproc\n"
    "    .size pick, .-pick\n"
    "\n"
    "    .type pick.cold, @function\n"
    "pick.cold:\n"
    "    .cfi_startproc\n"
    "    mov  $42, %eax\n"
    "    ret\n"
    "    xor  %edx, %edx\n"         /* a basic block starts here, two bytes long ... */
    ".Lpick_1:\n"
    "    add  $99, %eax\n"          /* ... and the table names this */
    LEAVE
    "    .cfi_endproc\n"
    "    .size pick.cold, .-pick.cold\n"
    "\n"
    "    .globl where\n"
    "    .type where, @function\n"
    "where:\n"
    "    .cfi_startproc\n"
    TAKE
    "    ret\n"
    "    .cfi_endproc\n"
    "    .size where, .-where\n"
    "\n"
    "    .section .rodata\n"
    "    .balign 4\n"
    "pick_table:\n"
    "    .long .Lpick_0 - pick\n"
    "    .long .Lpick_1 - pick\n"
    "    .long .Lpick_2 - pick\n"
    "    .text\n");

/* Code with unwind information, so that the file names most of its text as functions when
 * it has no symbols either. */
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
#ifdef ADDRESS_TAKEN
    printf("%d\n", where() != 0);
#endif
    printf("%ld %ld %ld\n", pick(0), pick(1), pick(2));
#ifdef JUMPS_TO_THE_START
    printf("%ld\n", pick(-1));
#endif
    return 0;
}
