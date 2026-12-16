/* Functions with a part in a code section of its own.
 *
 * BOLT, and a link with -z keep-text-section-prefix, lay a program out like this: the
 * parts of a function that seldom run go into another section, and they jump back into
 * the middle of the part they were split from. A jump table of such a function has the
 * entries for both kinds of part side by side.
 *
 * The functions are written by hand so that the layout is the one that goes wrong when
 * only .text is looked at: the place the cold part comes back to, and a case the table
 * names behind an entry for a cold part, lie two bytes (x86-64) or one instruction
 * (AArch64) behind the start of a basic block.
 */
#include <stdio.h>
#include <stdlib.h>

int classify(int x);
int pick(unsigned i);
int through(int x);

#if defined(__x86_64__)

/* classify(x): 42 when x is negative (the cold part), 1 otherwise.
 * pick(i), i < 4: 10, 99 (the cold part), 7, 10.
 * through(x): as classify, but its cold part comes back by way of an address it takes. */
__asm__(
    "    .text\n"
    "    .globl classify\n"
    "    .type classify, @function\n"
    "classify:\n"
    "    test %edi, %edi\n"
    "    js   .Lclassify_cold\n"
    "    xor  %eax, %eax\n"         /* a basic block starts here, two bytes long ... */
    ".Lclassify_back:\n"
    "    add  $1, %eax\n"           /* ... and the cold part comes back here */
    "    ret\n"
    "    .size classify, .-classify\n"
    "\n"
    "    .globl pick\n"
    "    .type pick, @function\n"
    "pick:\n"
    "    lea  .Lpick_table(%rip), %rdx\n"
    "    mov  %edi, %ecx\n"
    "    movslq (%rdx,%rcx,4), %rax\n"
    "    add  %rdx, %rax\n"
    "    jmp  *%rax\n"
    ".Lpick_0:\n"
    "    mov  $10, %eax\n"
    "    ret\n"
    ".Lpick_2:\n"
    "    xor  %ecx, %ecx\n"         /* a basic block starts here, two bytes long ... */
    ".Lpick_3:\n"
    "    lea  7(%rcx), %eax\n"      /* ... and the table's last entry names this */
    "    ret\n"
    "    .size pick, .-pick\n"
    "\n"
    "    .globl through\n"
    "    .type through, @function\n"
    "through:\n"
    "    test %edi, %edi\n"
    "    js   .Lthrough_cold\n"
    "    xor  %eax, %eax\n"         /* a basic block starts here, two bytes long ... */
    ".Lthrough_back:\n"
    "    add  $1, %eax\n"           /* ... and the cold part comes back here */
    "    ret\n"
    "    .size through, .-through\n"
    "\n"
    "    .section cold_parts,\"ax\",@progbits\n"
    ".Lclassify_cold:\n"
    "    mov  $41, %eax\n"
    "    jmp  .Lclassify_back\n"
    ".Lthrough_cold:\n"
    "    mov  $41, %eax\n"
    "    lea  .Lthrough_back(%rip), %rdx\n" /* no branch names the place: its address is taken */
    "    jmp  *%rdx\n"
    ".Lpick_1:\n"
    "    mov  $99, %eax\n"
    "    ret\n"
    "\n"
    "    .section .rodata\n"
    "    .balign 4\n"
    ".Lpick_table:\n"
    "    .long .Lpick_0 - .Lpick_table\n"
    "    .long .Lpick_1 - .Lpick_table\n"
    "    .long .Lpick_2 - .Lpick_table\n"
    "    .long .Lpick_3 - .Lpick_table\n"
    "    .text\n");

#elif defined(__aarch64__)

/* classify(x): 42 when x is negative (the cold part), x + 1 otherwise. */
__asm__(
    "    .text\n"
    "    .globl classify\n"
    "    .type classify, %function\n"
    "classify:\n"
    "    cmp  w0, #0\n"
    "    b.lt .Lclassify_cold\n"
    "    adrp x1, classify_one\n"   /* a basic block starts here, with an ADRP ... */
    ".Lclassify_back:\n"
    "    ldr  w1, [x1, :lo12:classify_one]\n" /* ... and the cold part comes back here */
    "    add  w0, w0, w1\n"
    "    ret\n"
    "    .size classify, .-classify\n"
    "\n"
    "    .section cold_parts,\"ax\",%progbits\n"
    ".Lclassify_cold:\n"
    "    adrp x1, classify_one\n"
    "    mov  w0, #41\n"
    "    b    .Lclassify_back\n"
    "\n"
    "    .data\n"
    "    .balign 4\n"
    "classify_one:\n"
    "    .word 1\n"
    "    .text\n");

/* A patch is one instruction long there: a table cannot name the middle of one. */
int pick(unsigned i) {
    static const int values[4] = {10, 99, 7, 10};
    return values[i & 3];
}

/* Nor can an address that is taken. */
int through(int x) {
    return x < 0 ? 42 : 1;
}

#endif

int main(int argc, char **argv) {
    int extra = argc > 1 ? atoi(argv[1]) : 0;
    printf("%d %d %d %d\n", classify(5), classify(-3), classify(0), classify(extra));
    for (unsigned i = 0; i < 4; i++)
        printf("%d ", pick(i));
    printf("\n");
    printf("%d %d %d %d\n", through(5), through(-3), through(0), through(extra));
    return 0;
}
