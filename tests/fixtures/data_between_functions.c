/* A table of constants and a string in the text, between functions, the way the
 * assembly sources of a crypto library keep them: behind a hand-written function that has
 * no unwind information, with nothing that says "this is data" once the file is stripped.
 * The program prints what it reads from both, so a patch in either shows. */
#include <stdio.h>
#include <string.h>

unsigned table_sum(void);
const char *banner(void);

#if defined(__x86_64__)
__asm__(
    ".text\n"
    ".balign 16\n"
    ".globl table_sum\n"
    ".type table_sum,@function\n"
    "table_sum:\n"
    "    lea  table(%rip), %rsi\n"
    "    xor  %eax, %eax\n"
    "    mov  $8, %ecx\n"
    "1:  add  (%rsi), %eax\n"
    "    add  $4, %rsi\n"
    "    dec  %ecx\n"
    "    jnz  1b\n"
    "    ret\n"
    ".size table_sum,.-table_sum\n"
    "table:\n"
    "    .long 0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5\n"
    "    .long 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5\n"
    "text_of_banner:\n"
    "    .asciz \"GF(2^m) Multiplication for x86_64, CRYPTOGAMS by <appro@openssl.org>\"\n"
    ".balign 16\n"
    ".globl banner\n"
    ".type banner,@function\n"
    "banner:\n"
    "    lea  text_of_banner(%rip), %rax\n"
    "    ret\n"
    ".size banner,.-banner\n");
#elif defined(__aarch64__)
/* Every word of the table is a valid instruction, and three of them are branches or a
 * return, so the word behind each looks like the start of a block. */
__asm__(
    ".text\n"
    ".balign 16\n"
    ".globl table_sum\n"
    ".type table_sum,%function\n"
    "table_sum:\n"
    "    adr  x1, table\n"
    "    mov  w0, #0\n"
    "    mov  w2, #8\n"
    "1:  ldr  w3, [x1], #4\n"
    "    add  w0, w0, w3\n"
    "    subs w2, w2, #1\n"
    "    b.ne 1b\n"
    "    ret\n"
    ".size table_sum,.-table_sum\n"
    "table:\n"
    "    .long 0xd2800020, 0x14000002, 0x8b010000, 0x54000040\n"
    "    .long 0x391c0cb3, 0xd65f03c0, 0x91000400, 0xd2800040\n"
    "text_of_banner:\n"
    "    .asciz \"SHA256 block transform for ARMv8, CRYPTOGAMS by <appro@openssl.org>\"\n"
    ".balign 16\n"
    ".globl banner\n"
    ".type banner,%function\n"
    "banner:\n"
    "    adr  x0, text_of_banner\n"
    "    ret\n"
    ".size banner,.-banner\n");
#else
#error "no version of the assembly for this machine"
#endif

/* Enough compiled code that most of the text is functions with unwind information. */
__attribute__((noinline)) static unsigned mix(unsigned x, unsigned y) {
    for (int i = 0; i < 7; i++) {
        x ^= y + 0x9e3779b9u + (x << 6) + (x >> 2);
        y = (y << 5) | (y >> 27);
        if (x & 1)
            y ^= x;
        else
            x += y;
    }
    return x ^ y;
}

__attribute__((noinline)) static unsigned classify(const char *s) {
    unsigned n = 0;
    for (; *s; s++) {
        switch (*s) {
        case ' ':
            n += 1;
            break;
        case ',':
            n += 10;
            break;
        case '(':
        case ')':
            n += 100;
            break;
        default:
            n += (unsigned)(*s >= 'A' && *s <= 'Z') * 1000;
        }
    }
    return n;
}

__attribute__((noinline)) static unsigned fold(const char *s) {
    unsigned h = 2166136261u;
    for (; *s; s++)
        h = mix(h ^ (unsigned char)*s, 16777619u);
    return h;
}

int main(void) {
    const char *b = banner();
    printf("sum=%08x\n", table_sum());
    printf("banner=%s\n", b);
    printf("len=%zu class=%u fold=%08x\n", strlen(b), classify(b), fold(b));
    return 0;
}
