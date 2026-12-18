/* A jump through a table whose table is not the same on every way to it, where one of the
 * ways comes through an address that the code itself takes.
 *
 * `route(i, j)` takes the address of a table and jumps through it. With a `j` that is not
 * zero it puts the address of another table into the same register, takes the address of
 * the instructions that read the entry and jump, and goes on there by way of `by_way_of`,
 * a routine that jumps to the address it is handed. (With `-DBY_RETURN` it pushes the
 * address and returns to it. With `-DABSOLUTE` it takes the address as a number, which
 * only a file at a fixed address can.) Whoever follows the instructions back from the jump
 * finds the first table alone: no jump and no call of the file names this way in.
 *
 * The second table names a place two bytes into a basic block, which is a case of the
 * first table.
 */
#include <stdio.h>

long route(long i, long j);
void by_way_of(void);

/* A routine of its own for certain: the data of the file refers to it. */
void (*volatile handed_on)(void) = by_way_of;

#ifdef ABSOLUTE
#define TAKE "    mov  $.Ldispatch, %r8d\n"
#else
#define TAKE "    lea  .Ldispatch(%rip), %r8\n"
#endif

#ifdef BY_RETURN
#define GO_ON "    push %r8\n    ret\n"
#else
#define GO_ON "    jmp  by_way_of\n"
#endif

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
    ".Ldispatch:\n"                 /* the address of this is taken below */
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
    ".Lother:\n"
    "    lea  table_b(%rip), %rdx\n"
    TAKE
    GO_ON
    "    .cfi_endproc\n"
    "    .size route, .-route\n"
    "\n"
    "    .globl by_way_of\n"
    "    .type by_way_of, @function\n"
    "by_way_of:\n"
    "    .cfi_startproc\n"
    "    jmp  *%r8\n"
    "    .cfi_endproc\n"
    "    .size by_way_of, .-by_way_of\n"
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
    return handed_on == 0;
}
