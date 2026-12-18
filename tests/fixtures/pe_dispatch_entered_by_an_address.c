/* A jump through a table whose table is not the same on every way to it, where one of the
 * ways comes through an address that the code itself takes: `dispatch_entered_by_an_address.c`
 * for a 64-bit PE program (MinGW; GNU as).
 *
 * `route(i, j)` takes the address of a table and jumps through it. With a `j` that is not
 * zero it puts the address of another table into the same register, takes the address of
 * the instructions that read the entry and jump, and goes on there by way of `by_way_of`,
 * a routine that jumps to the address it is handed. (With `-DBY_RETURN` it pushes the
 * address and returns to it.) Whoever follows the instructions back from the jump finds
 * the first table alone: no jump and no call of the file names this way in.
 *
 * The second table names a place two bytes into a basic block, which is a case of the
 * first table. Both routines have an entry in the function table of the file (`.pdata`),
 * so each is a function of its own.
 */
#include <stdio.h>

/* (The arguments in `rdi` and `rsi`, as the routine reads them.) */
__attribute__((sysv_abi)) long long route(long long i, long long j);

#ifdef BY_RETURN
#define GO_ON "    push %r8\n    ret\n"
#else
#define GO_ON "    jmp  by_way_of\n"
#endif

/* route(i, 0), i < 2: 10, 99. route(i, 1), i < 2: 30, 99. */
__asm__(
    "    .text\n"
    "    .p2align 4\n"
    "    .globl route\n"
    "    .def route; .scl 2; .type 32; .endef\n"
    "    .seh_proc route\n"
    "route:\n"
    "    .seh_endprologue\n"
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
    "    lea  .Ldispatch(%rip), %r8\n"
    GO_ON
    "    .seh_endproc\n"
    "\n"
    "    .p2align 4\n"
    "    .globl by_way_of\n"
    "    .def by_way_of; .scl 2; .type 32; .endef\n"
    "    .seh_proc by_way_of\n"
    "by_way_of:\n"
    "    .seh_endprologue\n"
    "    jmp  *%r8\n"
    "    .seh_endproc\n"
    "\n"
    "    .section .rdata,\"dr\"\n"
    "    .balign 4\n"
    "table_a:\n"
    "    .long .La0 - table_a\n"
    "    .long .La1 - table_a\n"
    "    .balign 16\n"
    "table_b:\n"
    "    .long .Lb0 - table_b\n"
    "    .long .Lhidden - table_b\n"
    "    .text\n");

int main(void) {
    printf("%lld %lld %lld %lld\n", route(0, 0), route(1, 0), route(0, 1), route(1, 1));
    return 0;
}
