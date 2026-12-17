/* A function in two parts, where the way from the first part to the second is a jump
 * table that a rewriter reads, and the second part has a jump of its own whose table it
 * does not find.
 *
 * `route(i, j)` jumps through a table of the usual kind. One case of it is the second
 * part, which has a start of its own (`route.cold`, with its entry in the unwind tables),
 * or with ELSEWHERE lies in another code section. There a second jump goes through a
 * table whose entries count from the function, not from the table: its targets are not
 * known, and they lie in the first part, one of them two bytes into a basic block.
 *
 * No jump that names its target leads from one part to the other. What says that they
 * are parts of one function is the table that was read.
 */
#include <stdio.h>

long route(long i, long j);

#ifdef ELSEWHERE
#define PART                                         \
    "    .section cold_parts,\"ax\",@progbits\n"     \
    ".Lroute_part:\n"
#define PART_END "    .text\n"
#else
#define PART                                         \
    "    .type route.cold, @function\n"              \
    "route.cold:\n"                                  \
    ".Lroute_part:\n"                                \
    "    .cfi_startproc\n"
#define PART_END                                     \
    "    .cfi_endproc\n"                             \
    "    .size route.cold, .-route.cold\n"
#endif

/* route(0, j): 10. route(1, 0): 20. route(1, 1): 99. */
__asm__(
    "    .text\n"
    "    .globl route\n"
    "    .type route, @function\n"
    "route:\n"
    "    .cfi_startproc\n"
    "    lea  route_table(%rip), %rdx\n"
    "    movslq (%rdx,%rdi,4), %rax\n"
    "    add  %rdx, %rax\n"
    "    jmp  *%rax\n"
    ".Lroute_0:\n"
    "    mov  $10, %eax\n"
    "    ret\n"
    "    xor  %edx, %edx\n"         /* a basic block starts here, two bytes long ... */
    ".Lroute_hidden:\n"
    "    add  $99, %eax\n"          /* ... and the second table names this */
    "    ret\n"
    ".Lroute_shown:\n"
    "    mov  $20, %eax\n"
    "    ret\n"
    "    .cfi_endproc\n"
    "    .size route, .-route\n"
    "\n"
    PART
    "    lea  second_table(%rip), %rdx\n"
    "    movslq (%rdx,%rsi,4), %rcx\n"
    "    lea  route(%rip), %rax\n"  /* the entries count from the function, not the table */
    "    add  %rax, %rcx\n"
    "    xor  %eax, %eax\n"
    "    jmp  *%rcx\n"
    PART_END
    "\n"
    "    .section .rodata\n"
    "    .balign 4\n"
    "second_table:\n"
    "    .long .Lroute_shown - route\n"
    "    .long .Lroute_hidden - route\n"
    "    .balign 16\n"
    "route_table:\n"
    "    .long .Lroute_0 - route_table\n"
    "    .long .Lroute_part - route_table\n"
    "    .text\n");

/* Code with unwind information, so that the file names most of its text as functions when
 * it has no symbols either. */
__attribute__((noinline)) static void lines(long n) {
    for (long i = 0; i < n; i++) {
        printf("%ld: %ld %ld %ld\n", i, route(0, 0) + i, route(1, 0) * i, route(0, 0) - i);
        printf("%ld; %ld %ld %ld\n", i, route(1, 0) + i, route(0, 0) * i, route(1, 0) - i);
        printf("%ld, %ld %ld %ld\n", i, route(0, 0) ^ i, route(1, 0) | i, route(0, 0) & i);
        printf("%ld. %ld %ld %ld\n", i, route(1, 0) ^ i, route(0, 0) | i, route(1, 0) & i);
    }
}

int main(void) {
    lines(2);
    printf("%ld %ld %ld\n", route(0, 0), route(1, 0), route(1, 1));
    return 0;
}
