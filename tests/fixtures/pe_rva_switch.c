/* Two 64-bit switches the way MSVC compiles them: the jump table holds 32-bit RVAs (offsets
 * from the image base), and the code adds the image base and jumps. No pointer into the code
 * is stored anywhere, so the case labels can only be found by reading the table.
 *
 * `rva_switch` keeps its table in .rdata. `rva_switch_text` keeps it in .text behind the
 * function, as MSVC does, and goes through a byte-sized index table first: the table bytes
 * are data in the middle of the code and must not be patched.
 *
 * In both, several cases fall through into the next label, so a label sits in the middle of
 * straight-line code and a five-byte patch at the label before it would cut through it.
 * Built with MinGW (GNU as knows `.rva` and `@imgrel`); x86-64 only.
 */
#include <stdio.h>

int rva_switch(int state, int x);
int rva_switch_text(int state, int x);

__asm__(
    ".text\n"
    ".p2align 4\n"
    ".globl rva_switch\n"
    ".def rva_switch; .scl 2; .type 32; .endef\n"
    ".seh_proc rva_switch\n"
    "rva_switch:\n"
    ".seh_endprologue\n"
    "    movl %edx, %eax\n"
    "    andl $7, %eax\n"
    "    leaq __ImageBase(%rip), %r8\n"
    "    movl .Lrva_table@imgrel(%r8,%rax,4), %r9d\n"
    "    addq %r8, %r9\n"
    "    jmp *%r9\n"
    ".Lc0:\n"
    "    addl $1, %ecx\n"
    ".Lc1:\n"
    "    leal (%rcx,%rcx,2), %ecx\n"
    ".Lc2:\n"
    "    xorl $0x55, %ecx\n"
    "    movl %ecx, %eax\n"
    "    ret\n"
    ".Lc3:\n"
    "    subl $7, %ecx\n"
    ".Lc4:\n"
    "    addl %ecx, %ecx\n"
    ".Lc5:\n"
    "    leal (%rcx,%rdx,1), %eax\n"
    "    ret\n"
    ".Lc6:\n"
    "    notl %ecx\n"
    ".Lc7:\n"
    "    leal 15(%rcx), %eax\n"
    "    ret\n"
    ".seh_endproc\n"
    ".section .rdata,\"dr\"\n"
    ".p2align 2\n"
    ".Lrva_table:\n"
    "    .rva .Lc0\n"
    "    .rva .Lc1\n"
    "    .rva .Lc2\n"
    "    .rva .Lc3\n"
    "    .rva .Lc4\n"
    "    .rva .Lc5\n"
    "    .rva .Lc6\n"
    "    .rva .Lc7\n"
    "\n"
    ".text\n"
    ".p2align 4\n"
    ".globl rva_switch_text\n"
    ".def rva_switch_text; .scl 2; .type 32; .endef\n"
    ".seh_proc rva_switch_text\n"
    "rva_switch_text:\n"
    ".seh_endprologue\n"
    "    movl %edx, %eax\n"
    "    andl $15, %eax\n"
    "    leaq __ImageBase(%rip), %r8\n"
    "    movzbl .Ltext_index@imgrel(%r8,%rax,1), %eax\n"
    "    movl .Ltext_table@imgrel(%r8,%rax,4), %r9d\n"
    "    addq %r8, %r9\n"
    "    jmp *%r9\n"
    ".Ld0:\n"
    "    addl $3, %ecx\n"
    ".Ld1:\n"
    "    leal (%rcx,%rcx,4), %ecx\n"
    ".Ld2:\n"
    "    xorl $0x33, %ecx\n"
    "    movl %ecx, %eax\n"
    "    ret\n"
    ".Ld3:\n"
    "    subl $5, %ecx\n"
    ".Ld4:\n"
    "    leal (%rdx,%rcx,2), %eax\n"
    "    ret\n"
    "    .p2align 2, 0xCC\n"
    ".Ltext_table:\n"
    "    .rva .Ld0\n"
    "    .rva .Ld1\n"
    "    .rva .Ld2\n"
    "    .rva .Ld3\n"
    "    .rva .Ld4\n"
    ".Ltext_index:\n"
    "    .byte 0, 1, 2, 3, 4, 4, 3, 2, 1, 0, 0, 2, 4, 1, 3, 2\n"
    ".seh_endproc\n"
    ".p2align 4, 0xCC\n"
);

int main(int argc, char **argv) {
    (void)argv;
    int a = argc, b = argc;
    for (int i = 0; i < 4000; i++) {
        a = rva_switch(a, i * 7 + (i >> 3));
        b = rva_switch_text(b, i * 5 + (i >> 2));
    }
    printf("checksum=%d %d\n", a, b);
    return (a ^ b) & 0x7f;
}
