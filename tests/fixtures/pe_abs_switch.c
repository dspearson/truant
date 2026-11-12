/* Two 32-bit switches with their jump tables in .text, behind the function, as MSVC lays
 * them out. The tables hold absolute addresses; their bytes are data in the middle of the
 * code and must not be patched.
 *
 * `abs_switch` goes through a byte-sized index table first and jumps with
 * `jmp [index*4 + table]`: the table address is an operand of the jump.
 * `abs_switch_reg` loads the table address into a register first, so no instruction says
 * where the table is; only the base relocations of its entries tell that those words are
 * addresses and not code.
 *
 * In both, cases fall through into the next label, so a label sits in the middle of
 * straight-line code. Built with MinGW for i686 only.
 */
#include <stdio.h>

int abs_switch(int state, int x);
int abs_switch_reg(int state, int x);

__asm__(
    ".text\n"
    ".p2align 4\n"
    ".globl _abs_switch\n"
    "_abs_switch:\n"
    "    movl 4(%esp), %ecx\n"
    "    movl 8(%esp), %eax\n"
    "    andl $15, %eax\n"
    "    movzbl .Labs_index(%eax), %eax\n"
    "    jmp *.Labs_table(,%eax,4)\n"
    ".La0:\n"
    "    addl $3, %ecx\n"
    ".La1:\n"
    "    leal (%ecx,%ecx,4), %ecx\n"
    ".La2:\n"
    "    xorl $0x33, %ecx\n"
    "    movl %ecx, %eax\n"
    "    ret\n"
    ".La3:\n"
    "    subl $5, %ecx\n"
    ".La4:\n"
    "    movl 8(%esp), %eax\n"
    "    leal (%eax,%ecx,2), %eax\n"
    "    ret\n"
    "    .p2align 2, 0xCC\n"
    ".Labs_table:\n"
    "    .long .La0, .La1, .La2, .La3, .La4\n"
    ".Labs_index:\n"
    "    .byte 0, 1, 2, 3, 4, 4, 3, 2, 1, 0, 0, 2, 4, 1, 3, 2\n"
    ".p2align 4, 0xCC\n"
    "\n"
    ".globl _abs_switch_reg\n"
    "_abs_switch_reg:\n"
    "    movl 4(%esp), %ecx\n"
    "    movl 8(%esp), %eax\n"
    "    andl $3, %eax\n"
    "    movl $.Lreg_table, %edx\n"
    "    jmp *(%edx,%eax,4)\n"
    ".Lr0:\n"
    "    addl $11, %ecx\n"
    ".Lr1:\n"
    "    leal (%ecx,%ecx,2), %ecx\n"
    ".Lr2:\n"
    "    xorl $0x5A, %ecx\n"
    "    movl %ecx, %eax\n"
    "    ret\n"
    ".Lr3:\n"
    "    leal 9(%ecx,%ecx,1), %eax\n"
    "    ret\n"
    "    .p2align 2, 0xCC\n"
    ".Lreg_table:\n"
    "    .long .Lr0, .Lr1, .Lr2, .Lr3\n"
    ".p2align 4, 0xCC\n"
);

int main(int argc, char **argv) {
    (void)argv;
    int a = argc, b = argc;
    for (int i = 0; i < 4000; i++) {
        a = abs_switch(a, i * 5 + (i >> 2));
        b = abs_switch_reg(b, i * 7 + (i >> 3));
    }
    printf("checksum=%08x %08x\n", (unsigned)a, (unsigned)b);
    return (a ^ b) & 0x3f;
}
