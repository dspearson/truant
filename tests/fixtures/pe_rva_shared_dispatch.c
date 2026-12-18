/* A 64-bit switch the way MSVC compiles it (a table of RVAs, the image base added), where
 * two loads from two tables share the instructions that add the base and jump.
 *
 * `rva_route(i, j)` reads an entry of the first table, or with a `j` that is not zero an
 * entry of the second, and both go on at the same `add` and `jmp`. Only the first load
 * stands in front of the jump; the second lies behind it.
 *
 * The second table names a place two bytes into a basic block, which is a case of the
 * first table.
 */
#include <stdio.h>

/* (The arguments in `rdi` and `rsi`, as the routine reads them.) */
__attribute__((sysv_abi)) long long rva_route(long long i, long long j);

/* rva_route(i, 0), i < 2: 10, 99. rva_route(i, 1), i < 2: 30, 99. */
__asm__(
    "    .text\n"
    "    .p2align 4\n"
    "    .globl rva_route\n"
    "    .def rva_route; .scl 2; .type 32; .endef\n"
    "    .seh_proc rva_route\n"
    "rva_route:\n"
    "    .seh_endprologue\n"
    "    leaq __ImageBase(%rip), %r8\n"
    "    xor  %eax, %eax\n"
    "    test %rsi, %rsi\n"
    "    jne  .Lsecond\n"
    "    movl .Ltable_a@imgrel(%r8,%rdi,4), %r9d\n"
    ".Ldispatch:\n"
    "    addq %r8, %r9\n"
    "    jmp  *%r9\n"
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
    ".Lsecond:\n"
    "    movl .Ltable_b@imgrel(%r8,%rdi,4), %r9d\n"
    "    jmp  .Ldispatch\n"
    "    .seh_endproc\n"
    "\n"
    "    .section .rdata,\"dr\"\n"
    "    .p2align 2\n"
    ".Ltable_a:\n"
    "    .rva .La0\n"
    "    .rva .La1\n"
    "    .p2align 4\n"
    ".Ltable_b:\n"
    "    .rva .Lb0\n"
    "    .rva .Lhidden\n"
    "    .text\n");

int main(void) {
    printf("%lld %lld %lld %lld\n", rva_route(0, 0), rva_route(1, 0), rva_route(0, 1),
           rva_route(1, 1));
    return 0;
}
